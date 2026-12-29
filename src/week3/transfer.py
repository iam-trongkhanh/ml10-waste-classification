"""MobileNetV3 và EfficientNet-B0, freeze rồi unfreeze, early stopping, log tham số.

Giai đoạn 1: đóng băng backbone, chỉ train head (BatchNorm của backbone giữ chế độ eval).
Giai đoạn 2: mở backbone (toàn bộ hoặc N khối cuối) với learning rate nhỏ hơn, bắt đầu từ trọng số tốt nhất của giai đoạn 1.
Early stopping theo val Macro-F1 ở từng giai đoạn. Trọng số tốt nhất toàn cục được lưu vào checkpoints/.

Chạy ví dụ:
    python src/week3/transfer.py --manifest reports/realwaste/manifest.csv --domain realwaste --img-root data/raw --model mobilenetv3 --seeds 0 1 2
    python src/week3/transfer.py --manifest reports/realwaste/manifest.csv --domain realwaste --img-root data/raw --model efficientnet_b0 --seeds 0 1 2
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
from PIL import ImageOps
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from common import ImageDataset, add_data_args, load_manifest, macro_f1, set_seed
from losses import WeightedFocalLoss

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model(name, n_classes):
    if name == "mobilenetv3":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    else:
        raise ValueError(name)
    return m  # backbone = m.features, head = m.classifier


def count(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


def contrast_one(img):
    return ImageOps.autocontrast(img, cutoff=1)


def make_loaders(df, args):
    prep = [transforms.Lambda(contrast_one)] if getattr(args, 'contrast', False) else []
    train_tfm = transforms.Compose([  # augmentation CHỈ cho train
        *prep,
        transforms.RandomResizedCrop(args.img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        *([transforms.RandomRotation(args.rotation)] if getattr(args, "rotation", 0) else []),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.02),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    eval_tfm = transforms.Compose([
        *prep,
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    tr = DataLoader(ImageDataset(df[df.split == "train"], train_tfm), shuffle=True, drop_last=True, **kw)
    va = DataLoader(ImageDataset(df[df.split == "val"], eval_tfm), shuffle=False, **kw)
    return tr, va


def train_epoch(model, loader, opt, crit, scaler, device, use_amp, freeze_backbone):
    model.train()
    if freeze_backbone:
        model.features.eval()  # giữ thống kê BatchNorm của backbone
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = crit(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def evaluate(model, loader, crit, device, use_amp):
    model.eval()
    total, n, ys, ps = 0.0, 0, [], []
    t0 = time.perf_counter()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x)
            total += crit(out, y).item() * len(y)
        n += len(y)
        ys.append(y.cpu().numpy())
        ps.append(out.argmax(1).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_img = (time.perf_counter() - t0) / n * 1000
    y_true, y_pred = np.concatenate(ys), np.concatenate(ps)
    return total / n, macro_f1(y_true, y_pred), y_true, y_pred, ms_per_img


def run_phase(phase, model, opt, epochs, patience, tr, va, crit, scaler, device, use_amp, history):
    best = dict(f1=-1.0, epoch=0, state=None)
    bad = 0
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        tr_loss = train_epoch(model, tr, opt, crit, scaler, device, use_amp, freeze_backbone=(phase == 1))
        va_loss, va_f1, *_ = evaluate(model, va, crit, device, use_amp)
        history.append(dict(phase=phase, epoch=ep, train_loss=tr_loss, val_loss=va_loss, val_macro_f1=va_f1,
                            lr=opt.param_groups[-1]["lr"], epoch_s=time.perf_counter() - t0))
        print(f"  [P{phase}] ep {ep:>2}  train_loss={tr_loss:.4f}  val_loss={va_loss:.4f}  val Macro-F1={va_f1:.4f}")
        if va_f1 > best["f1"] + 1e-4:
            best.update(f1=va_f1, epoch=ep, state=copy.deepcopy(model.state_dict()))
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"  [P{phase}] early stopping (không cải thiện {patience} epoch)")
                break
    model.load_state_dict(best["state"])
    return best


def run_seed(seed, df, classes, args, device):
    set_seed(seed)
    use_amp = device.type == "cuda"
    tr, va = make_loaders(df, args)
    model = build_model(args.model, len(classes)).to(device)
    total_params = count(model)

    if args.no_class_weight:
        weight = None
    else:
        cnt = np.bincount(df[df.split == "train"].y, minlength=len(classes))
        weight = torch.tensor(cnt.sum() / (len(classes) * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
    gamma = getattr(args, 'focal_gamma', 0.0)
    if gamma and args.label_smoothing:
        raise ValueError('Đối chứng focal không kết hợp label smoothing')
    crit = (WeightedFocalLoss(weight, gamma) if gamma else
            nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, t_start = [], time.perf_counter()

    # ---- Giai đoạn 1: freeze backbone
    for p in model.features.parameters():
        p.requires_grad = False
    trainable_p1 = count(model, trainable_only=True)
    print(f"\n=== {args.model} | seed {seed} | Giai đoạn 1 (freeze) | trainable={trainable_p1:,}/{total_params:,}")
    opt1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                             lr=args.lr_head, weight_decay=args.weight_decay)
    best1 = run_phase(1, model, opt1, args.epochs_head, args.patience_head, tr, va, crit, scaler, device, use_amp, history)

    # ---- Giai đoạn 2: unfreeze
    blocks = list(model.features.children())
    to_open = blocks if args.unfreeze_last_blocks <= 0 else blocks[-args.unfreeze_last_blocks:]
    for b in to_open:
        for p in b.parameters():
            p.requires_grad = True
    trainable_p2 = count(model, trainable_only=True)
    print(f"=== {args.model} | seed {seed} | Giai đoạn 2 (unfreeze) | trainable={trainable_p2:,}/{total_params:,}")
    opened = [p for b in to_open for p in b.parameters()]
    opt2 = torch.optim.AdamW([
        {"params": opened, "lr": args.lr_backbone},
        {"params": model.classifier.parameters(), "lr": args.lr_head_ft},
    ], weight_decay=args.weight_decay)
    best2 = run_phase(2, model, opt2, args.epochs_ft, args.patience_ft, tr, va, crit, scaler, device, use_amp, history)
    # run_phase đã nạp lại trọng số tốt nhất của giai đoạn 2; nếu kém giai đoạn 1 thì quay về giai đoạn 1
    if best2["f1"] >= best1["f1"]:
        final_phase, best = 2, best2
    else:
        final_phase, best = 1, best1
        model.load_state_dict(best1["state"])
    train_time = time.perf_counter() - t_start

    _, f1, y_true, y_pred, ms_img = evaluate(model, va, crit, device, use_amp)
    per_class = f1_score(y_true, y_pred, average=None, labels=range(len(classes)), zero_division=0)

    out = Path(args.out_dir)
    (out).mkdir(parents=True, exist_ok=True)
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}_seed{seed}"
    pd.DataFrame(history).to_csv(out / f"{tag}_history.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "classes": classes, "model": args.model}, Path(args.ckpt_dir) / f"{tag}.pt")

    vdf = df[df.split == "val"].reset_index(drop=True)
    keep = [c for c in ("path", "domain", "label") if c in vdf.columns]
    pred_df = vdf[keep].copy()
    pred_df["y_true"], pred_df["y_pred"] = y_true, y_pred
    pred_df["pred_label"] = [classes[i] for i in y_pred]
    pred_df.to_csv(out / f"{tag}_val_predictions.csv", index=False)

    summary = dict(
        model=args.model, seed=seed, classes=classes,
        val_macro_f1=f1, best_phase=final_phase, best_epoch=best["epoch"],
        phase1_best_f1=best1["f1"], phase1_best_epoch=best1["epoch"],
        phase2_best_f1=best2["f1"], phase2_best_epoch=best2["epoch"],
        val_per_class_f1=dict(zip(classes, map(float, per_class))),
        total_params=total_params, trainable_params_phase1=trainable_p1, trainable_params_phase2=trainable_p2,
        train_time_s=train_time, val_infer_ms_per_img=ms_img, device=str(device),
        hparams={k: v for k, v in vars(args).items() if k not in ("seeds",)},
    )
    (out / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"==> {tag}: val Macro-F1={f1:.4f} (phase {final_phase}, epoch {best['epoch']}), {train_time:.0f}s")
    summary["_y_pred"] = y_pred  # chỉ trả về cho notebook, không nằm trong JSON
    return summary


def build_parser():
    ap = add_data_args(argparse.ArgumentParser())
    ap.add_argument("--model", required=True, choices=["mobilenetv3", "efficientnet_b0"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rotation", type=float, default=0.0, help="Góc xoay ngẫu nhiên tối đa cho ảnh train, tính bằng độ")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--epochs-head", type=int, default=10)
    ap.add_argument("--epochs-ft", type=int, default=20)
    ap.add_argument("--patience-head", type=int, default=3)
    ap.add_argument("--patience-ft", type=int, default=5)
    ap.add_argument("--lr-head", type=float, default=1e-3, help="lr của head ở giai đoạn 1")
    ap.add_argument("--lr-backbone", type=float, default=1e-4, help="lr của backbone ở giai đoạn 2")
    ap.add_argument("--lr-head-ft", type=float, default=3e-4, help="lr của head ở giai đoạn 2")
    ap.add_argument("--unfreeze-last-blocks", type=int, default=0, help="0 = mở toàn bộ backbone, N = chỉ N khối cuối")
    ap.add_argument("--focal-gamma", type=float, default=0.0, help="0: cross entropy; 2: ưu tiên mẫu khó")
    ap.add_argument("--contrast", action="store_true", help="Autocontrast 1% trên train và val")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="results/transfer")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    return ap


def main():
    args = build_parser().parse_args()
    if not np.isfinite(args.focal_gamma) or args.focal_gamma < 0:
        raise ValueError("focal-gamma phải hữu hạn và không âm")
    device = torch.device(args.device)
    df, classes = load_manifest(args)
    for s in args.seeds:
        run_seed(s, df, classes, args, device)


if __name__ == "__main__":
    main()
