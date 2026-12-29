"""Export the three locked members. Verify probabilities, Grad-CAM maps and full test agreement."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import torch
import pandas as pd
from torch import nn
from torch.nn import functional as F

from locked_ensemble import BASE, LOCK, MEAN, STD, artifacts, dump, loader, manifest, require, sha


class BrowserMember(nn.Module):
    """Batch of two RGB views, one spatial map per class before the softmax."""
    def __init__(self, net):
        super().__init__()
        self.encoder = net.features
        self.linear = net.classifier[1]

    def forward(self, image):
        features = self.encoder(image)
        logits = self.linear(features.mean((2, 3)))
        # ReLU of each map gives logit Grad-CAM up to a spatially constant scale.
        maps = F.conv2d(features, self.linear.weight[:, :, None, None])
        return logits.softmax(1), maps


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def export(nets, rows, scales, app):
    members, sessions, checks = [], [], []
    for seed, net in enumerate(nets):
        file = app / f"A-seed{seed}.onnx"
        model = BrowserMember(net).eval()
        torch.onnx.export(model, torch.zeros(2,3,224,224), file, opset_version=17,
                          dynamo=False, input_names=["image"], output_names=["prob","maps"],
                          dynamic_axes={"image":{2:"height",3:"width"}, "maps":{2:"mh",3:"mw"}})
        run = session(file)
        sessions.append(run)
        members.append(dict(seed=seed,file=file.name,sha256=sha(file),size_bytes=file.stat().st_size))
        for size in scales:
            x,_ = next(iter(loader(rows.iloc[:1], size)))
            pair = torch.cat([x,x.flip(-1)])
            prob, maps = run.run(None, {"image": pair.numpy()})
            # Derive the true gradient at the final convolutional features on both views.
            feat = net.features(pair).detach().requires_grad_(True)
            logits = net.classifier(net.avgpool(feat).flatten(1))
            target = int(logits[0].argmax())
            grad, = torch.autograd.grad(logits[:,target].sum(),feat)
            cam = (grad.mean((2,3),keepdim=True)*feat).sum(1).relu().detach().numpy()
            ref = logits.detach().softmax(1).numpy()
            exported_cam = np.maximum(maps[:,target],0)/(maps.shape[2]*maps.shape[3])
            np.testing.assert_allclose(prob,ref,atol=1e-5,rtol=1e-5)
            np.testing.assert_allclose(exported_cam,cam,atol=1e-5,rtol=1e-5)
            checks.append(dict(seed=seed,size=size, max_prob_delta=float(np.max(abs(prob-ref))),
                               max_gradcam_delta=float(np.max(abs(exported_cam-cam)))))
        print("Export verified", file, flush=True)
    return members, sessions, checks


def compare(sessions, rows, scales, saved, labels):
    require(saved.path.tolist()==rows.file.tolist(), "Prediction order changed")
    outputs = []
    start = time.perf_counter()
    for size in scales:
        probs = []
        for batch,_ in loader(rows, size):
            for image in batch:
                views = torch.stack([image,image.flip(-1)]).numpy()
                votes = [s.run(["prob"], {"image": views})[0].mean(0) for s in sessions]
                probs.append(np.mean(votes,axis=0))
        outputs.append(probs)
        print("ONNX comparison",size,len(probs),flush=True)
    prob = np.mean(outputs,axis=0)
    ref = saved[["prob_"+c for c in labels]].to_numpy()
    delta = abs(prob-ref)
    agreement = int((prob.argmax(1)==ref.argmax(1)).sum())
    np.testing.assert_allclose(prob,ref,atol=1e-4,rtol=1e-4)
    require(agreement == len(rows), "ONNX top-1 disagreement")
    return dict(images=len(rows),matching_labels=agreement,max_abs_diff=float(delta.max()),
                mean_abs_diff=float(delta.mean()),elapsed_seconds=time.perf_counter()-start)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--img-root", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=BASE/"ensemble_A")
    p.add_argument("--app", type=Path, default=Path("app"))
    args = p.parse_args()
    torch.set_num_threads(4)
    spec = json.loads(LOCK.read_text())
    nets, _ = artifacts(args.artifacts, spec)
    data = manifest(spec,args.img_root)
    scales = spec["inference"]["scales"]
    members, sessions, checks = export(nets,data[data.split=="val"],scales,args.app)
    verified = json.loads((args.out/"verified.json").read_text())
    require(verified["lock_sha256"] == sha(LOCK), "Wrong validation lock")
    test = json.loads((args.out/"test_metrics.json").read_text())
    saved = args.out/"test_predictions.csv"
    require(sha(saved)==test["predictions_sha256"], "Test file changed")
    comparison = compare(sessions,data[data.split=="test"],scales,pd.read_csv(saved),spec["classes"])
    dump(args.out/"onnx_parity.json",dict(onnxruntime=ort.__version__,per_member=checks,
                                       ensemble=comparison, members=members))
    val = verified["validation"]
    # 0.55 is the pre-existing UI warning threshold. Every prediction counts in the metrics.
    meta = dict(model="EfficientNet-B0 × 3", classes=spec["classes"], train_count=3324,
                val_count=val["count"], val_macro_f1=val["macro_f1"],val_accuracy=val["accuracy"],
                test_count=test["count"], test_macro_f1=test["macro_f1"], test_accuracy=test["accuracy"],
                threshold=.55, scales=scales, flip_tta=True, mean=MEAN, std=STD, members=members,
                size_bytes=sum(x["size_bytes"] for x in members),lock_sha256=sha(LOCK))
    dump(args.app/"metadata.json",meta)
    print(comparison)


if __name__ == "__main__":
    main()
