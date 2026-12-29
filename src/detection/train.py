"""Run from repository root. Validation selects epoch and model, never test."""
import argparse
import copy
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torchvision

from .data import ROOT, SEED, LABELS, dump, prepare
from .model import SCALES, SIZE, Detector, anchors_for, build, loss_for, targets, decode


def cache(net, rows, root, device, flip=False):
    # The feature extractor is frozen and in eval mode. Caching does not fit on held-out images.
    buffers = []
    for j in range(0, len(rows), 24):
        batch = []
        for i, _ in rows[j:j+24]:
            with Image.open(root / "images" / f"{i}.jpg") as img:
                img = img.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                batch.append(np.asarray(img))
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(device).float() / 255
        if flip:
            x = x.flip(3)
        with torch.no_grad():
            features = net.backbone(2 * x - 1)
        buffers.append([v.cpu().half() for v in features.values()])
    return [torch.cat(level) for level in zip(*buffers)]


def mirror(objects):
    return [[c, 1-x2, y1, 1-x1, y2] for c,x1,y1,x2,y2 in objects]


@torch.no_grad()
def predict(head, features, anchors, device):
    head.eval()
    results = []
    for j in range(0, len(features[0]), 32):
        batch = [f[j:j+32].to(device).float() for f in features]
        boxes, scores = decode(head(batch), anchors.to(device))
        results.extend(zip(boxes.cpu(), scores.cpu()))
    return results


def run(args):
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    from .evaluate import evaluate, postprocess, select_threshold, save_predictions
    root, out, weights, device = args.data, args.out, args.weights, args.device
    weights.mkdir(parents=True, exist_ok=True)
    samples = prepare(root, out)
    train = samples["train"]
    net = build()
    net.backbone.to(device)
    params = dict(seed=SEED, epochs=args.epochs, batch=32, lr=.003, weight_decay=.0005,
                  size=SIZE, scales=SCALES, classes=LABELS, device=str(device), torch=torch.__version__,
                  torchvision=torchvision.__version__, backbone="ssdlite320_mobilenet_v3_large COCO_V1 frozen",
                  optimizer="AdamW cosine decay", cache="fp16", augmentation="horizontal flip once per image each epoch",
                  nms_iou=.45, max_detections=100, score_floor=.001, comparison_threshold=.20)
    dump(out / "run.json", params)
    print("Caching training and validation features on", device, flush=True)
    raw = cache(net, train, root, device)
    flipped = cache(net, train, root, device, True)
    features = [torch.cat(pair) for pair in zip(raw, flipped)]
    del raw, flipped
    val_f = cache(net, samples["val"], root, device)
    initial = copy.deepcopy(net.head.state_dict())
    winners, history = {}, []
    for name in SCALES:
        torch.manual_seed(SEED)
        anchors = anchors_for(name)
        head = net.head.to(device)
        head.load_state_dict(initial)
        # Only the two smallest anchor scales change across the paired runs.
        boxes = [obj for _, obj in train] + [mirror(obj) for _, obj in train]
        encoded = [targets(net, anchors, obj) for obj in boxes]
        labels, offsets = [torch.stack(a) for a in zip(*encoded)]
        del encoded
        optimizer = torch.optim.AdamW(head.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00015)
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            head.train()
            losses = []
            for ids in torch.randperm(len(boxes)).split(params["batch"]):
                if len(ids) == 1:  # last feature map is 1x1, BatchNorm requires at least two
                    continue
                batch = [f[ids].to(device).float() for f in features]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_for(head(batch), labels[ids].to(device), offsets[ids].to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 10.)
                optimizer.step()
                losses.append(loss.detach())
            predictions = postprocess(predict(head, val_f, anchors, device))
            metrics = evaluate(samples["val"], predictions, params["comparison_threshold"])
            stats = dict(model=name, epoch=epoch, lr=optimizer.param_groups[0]["lr"],
                         loss=torch.stack(losses).mean().item(), **metrics)
            history.append(stats)
            dump(out / "history.json", history)
            print(name, epoch, "loss %.3f AP50 %.4f mAP %.4f F1 %.4f %.1fs" %
                  (stats["loss"], stats["map50"], stats["map50_95"], stats["f1"], time.monotonic()-start),
                  flush=True)
            if name not in winners or stats["map50_95"] > winners[name]["map50_95"]:
                winners[name] = stats
                torch.save({k: v.detach().cpu() for k,v in head.state_dict().items()}, weights / (name+".pth"))
                save_predictions(out, name, "val", samples["val"], predictions)
            schedule.step()
    del features, labels, offsets
    chosen = max(winners, key=lambda k: winners[k]["map50_95"])
    net.head.load_state_dict(torch.load(weights / (chosen+".pth"), map_location=device, weights_only=True))
    val = postprocess(predict(net.head, val_f, anchors_for(chosen), device))
    threshold, sweep = select_threshold(samples["val"], val)
    dump(out / "thresholds.json", sweep)
    config = dict(model=chosen, epoch=winners[chosen]["epoch"], threshold=threshold, labels=LABELS,
                  input_size=SIZE, nms_iou=params["nms_iou"], max_detections=100)
    dump(weights / "config.json", config)
    print("Locked", config, flush=True)
    # Frozen features for both test runs are read only after all choices are locked.
    test_f = cache(net, samples["test"], root, device)
    summary = dict(val=winners, test={}, deployment=dict(config=config))
    for name in SCALES:
        net.head.load_state_dict(torch.load(weights / (name+".pth"), map_location=device, weights_only=True))
        detections = postprocess(predict(net.head, test_f, anchors_for(name), device))
        save_predictions(out, name, "test", samples["test"], detections)
        summary["test"][name] = evaluate(samples["test"], detections, params["comparison_threshold"])
        if name == chosen:
            summary["deployment"]["test"] = evaluate(samples["test"], detections, threshold)
    dump(out / "metrics.json", summary)
    print("Test", summary["test"], flush=True)
    export(weights, net.cpu(), config)


def export(weights, net, config):
    name = config["model"]
    net.head.load_state_dict(torch.load(weights / (name+".pth"), map_location="cpu", weights_only=True))
    model = Detector(net, name).eval()
    img = torch.rand(1, 3, SIZE, SIZE)
    path = weights / "gom-detector.onnx"
    torch.onnx.export(model, img, path, input_names=["images"], output_names=["boxes", "scores"],
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    actual = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"images": img.numpy()})
    with torch.no_grad():
        for output, expected in zip(actual, model(img)):
            np.testing.assert_allclose(output, expected.numpy(), atol=2e-4, rtol=2e-4)
    print("ONNX parity verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT/"reports/detection")
    p.add_argument("--weights", type=Path, default=ROOT/"models/detection")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                   ("mps" if torch.backends.mps.is_available() else "cpu"))
    run(p.parse_args())
