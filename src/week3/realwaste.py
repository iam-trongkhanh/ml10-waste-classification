"""So sánh 9 lớp trên cùng validation. Chạy từ thư mục gốc, sau src/stratify.py."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from classical import build_parser, extract_split, run_ablation, run_embedding_lr, time_feature_ms
from common import load_manifest, set_seed

OUT = Path("reports/realwaste")


def combine():
    """Tổng hợp kết quả, đồng thời đối chiếu đúng đường dẫn và nhãn validation."""
    manifest = pd.read_csv(OUT / "manifest.csv")
    real = manifest.loc[manifest.domain == "realwaste"]
    truth = real.loc[real.split == "val", ["path", "label"]].sort_values("path")
    frames = [pd.read_csv(OUT / "predictions.csv")]
    for path, name in [(Path("reports/demo/val_predictions.csv"), "MobileNetV3-Large fine-tune"),
                       (OUT / "efficientnet_b0_seed0_val_predictions.csv", "EfficientNet-B0 fine-tune")]:
        if path.exists():
            frame = pd.read_csv(path)[["path", "label", "pred_label"]]
            frame["path"] = frame.path.str.replace("\\", "/", regex=False).str.replace(
                r"^.*?data/raw/", "", regex=True)
            frames.append(frame.assign(model=name))
    rows = []
    labels = sorted(truth.label.unique())
    for name, frame in pd.concat(frames).groupby("model"):
        frame = frame.sort_values("path")
        if frame.path.tolist() != truth.path.tolist() or frame.label.tolist() != truth.label.tolist():
            raise ValueError(f"Validation của {name} không khớp manifest")
        if not set(frame.pred_label) <= set(labels):
            raise ValueError(f"Nhãn dự đoán không hợp lệ của {name}")
        rows.append(dict(model=name, macro_f1=f1_score(frame.label, frame.pred_label, average="macro"),
                         accuracy=accuracy_score(frame.label, frame.pred_label),
                         train_count=int((real.split == "train").sum()), val_count=len(frame)))
    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    table.to_csv(OUT / "validation.csv", index=False)
    print(table.to_string(index=False))


def compare(device, workers):
    cfg = build_parser().parse_args(["--manifest", str(OUT / "manifest.csv"), "--domain", "realwaste",
                                    "--img-root", "data/raw", "--cache-dir", "reports/generated/cache",
                                    "--workers", str(workers), "--batch-size", "32"])
    set_seed(cfg.seed)
    df, labels = load_manifest(cfg)
    train, val = (df[df.split == s] for s in ("train", "val"))
    feats = {s: extract_split(df[df.split == s], cfg.cache_dir) for s in ("train", "val")}
    times = time_feature_ms(train)
    rows = []
    # Lưu toàn bộ cấu hình, bao gồm các giá trị C không được chọn.
    for c in (1, 10):
        rows += run_ablation(feats, train.y.values, val.y.values, times, [c])
    for c in (0.01, 0.1, 1, 10):
        rows += run_embedding_lr(df, cfg, torch.device(device), [c])
    trials = pd.DataFrame(rows)
    trials.drop(columns="_val_pred").rename(columns={"best_param": "param"}).to_csv(
        OUT / "trials.csv", index=False)
    frames = []
    for row in trials.loc[trials.groupby("name").val_macro_f1.idxmax()].to_dict("records"):
        name = row["name"]
        if row["group"] == "handcrafted_svm":
            name = "SVM " + name
        frame = val[["path", "label"]].copy()
        frame["path"] = [Path(p).relative_to("data/raw").as_posix() for p in frame.path]
        frame["pred_label"] = np.asarray(labels)[row["_val_pred"]]
        frames.append(frame.assign(model=name))
    pd.concat(frames).to_csv(OUT / "predictions.csv", index=False)
    combine()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--workers", default=0, type=int)
    parser.add_argument("--combine-only", action="store_true")
    args = parser.parse_args()
    if args.combine_only:
        combine()
    else:
        compare(args.device, args.workers)
