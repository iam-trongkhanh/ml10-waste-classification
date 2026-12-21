"""HSV/HOG/LBP + SVM baseline, ablation, đo thời gian, embedding + Logistic Regression.

Chạy ví dụ:
    python src/week3/classical.py --manifest reports/realwaste/manifest.csv --domain realwaste --img-root data/raw --device cuda

Kết quả: results/classical_results.csv  (val Macro-F1, thời gian fit/suy luận cho từng cấu hình)
"""
import argparse
import hashlib
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from common import ImageDataset, add_data_args, load_manifest, macro_f1, set_seed

FEATS = ("hsv", "hog", "lbp")
IMG = 128  # kích thước ảnh cho đặc trưng thủ công


# ---------------------------------------------------------------- đặc trưng thủ công
def hsv_feat(img):
    hsv = np.asarray(img.convert("HSV")).reshape(-1, 3)
    h, _ = np.histogramdd(hsv, bins=(8, 8, 8), range=((0, 256),) * 3)
    return (h / h.sum()).ravel().astype(np.float32)  # 512 chiều


def hog_feat(gray):
    return hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
               block_norm="L2-Hys").astype(np.float32)  # 1764 chiều


def lbp_feat(gray):
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")  # giá trị 0..9
    n = gray.shape[0] // 2
    parts = []
    for i in range(2):
        for j in range(2):
            patch = lbp[i * n:(i + 1) * n, j * n:(j + 1) * n]
            hist, _ = np.histogram(patch, bins=10, range=(0, 10))
            parts.append(hist / hist.sum())
    return np.concatenate(parts).astype(np.float32)  # 40 chiều


def extract_one(path):
    img = Image.open(path).convert("RGB").resize((IMG, IMG))
    gray = np.asarray(img.convert("L"))
    return hsv_feat(img), hog_feat(gray), lbp_feat(gray)


def extract_split(df, cache_dir):
    key = hashlib.md5(("\n".join(df["path"]) + str(IMG)).encode()).hexdigest()[:10]
    cache = Path(cache_dir) / f"handcrafted_{key}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in FEATS}
    out = Parallel(n_jobs=-1, batch_size=16)(delayed(extract_one)(p) for p in df["path"])
    feats = {k: np.stack([o[i] for o in out]) for i, k in enumerate(FEATS)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **feats)
    return feats


def time_feature_ms(df, n=50):
    """Đo thời gian (ms/ảnh, 1 luồng) của từng loại đặc trưng trên n ảnh train."""
    paths = df["path"].iloc[:n].tolist()
    t0 = time.perf_counter()
    imgs = [Image.open(p).convert("RGB").resize((IMG, IMG)) for p in paths]
    load_ms = (time.perf_counter() - t0) / len(paths) * 1000
    grays = [np.asarray(i.convert("L")) for i in imgs]
    res = {"load": load_ms}
    for name, fn, data in (("hsv", hsv_feat, imgs), ("hog", hog_feat, grays), ("lbp", lbp_feat, grays)):
        t0 = time.perf_counter()
        for d in data:
            fn(d)
        res[name] = (time.perf_counter() - t0) / len(data) * 1000
    return res


# ---------------------------------------------------------------- baseline + ablation
def run_ablation(F, ytr, yva, feat_ms, c_grid):
    rows = []
    combos = [c for r in (1, 2, 3) for c in combinations(FEATS, r)]
    for combo in combos:
        Xtr = np.hstack([F["train"][k] for k in combo])
        Xva = np.hstack([F["val"][k] for k in combo])
        best = None
        for C in c_grid:
            pipe = make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced"))
            t0 = time.perf_counter()
            pipe.fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = pipe.predict(Xva)
            pred_ms = (time.perf_counter() - t0) / len(Xva) * 1000
            f1 = macro_f1(yva, pred)
            print(f"  SVM {'+'.join(combo):<12} C={C:<5} val Macro-F1={f1:.4f}  fit={fit_s:.1f}s")
            if best is None or f1 > best["val_macro_f1"]:
                best = dict(val_macro_f1=f1, best_param=f"C={C}", fit_s=fit_s, predict_ms_per_img=pred_ms, _val_pred=pred)
        feature_ms = feat_ms["load"] + sum(feat_ms[k] for k in combo)
        rows.append(dict(group="handcrafted_svm", name="+".join(combo).upper(),
                         is_baseline=(len(combo) == 3), feature_ms_per_img=feature_ms,
                         total_infer_ms_per_img=feature_ms + best["predict_ms_per_img"], **best))
    return rows


# ---------------------------------------------------------------- embedding + LR
def build_embedder(name):
    if name == "mobilenetv3":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    else:
        raise ValueError(name)
    return nn.Sequential(m.features, m.avgpool, nn.Flatten()).eval()


@torch.no_grad()
def embed(df, model, device, batch_size, workers):
    tfm = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dl = DataLoader(ImageDataset(df, tfm), batch_size=batch_size, num_workers=workers)
    outs = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for x, _ in dl:
        outs.append(model(x.to(device)).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / len(df) * 1000
    return np.concatenate(outs), ms


def get_embeddings(df, backbone, args, device):
    """Trả về (E, ms): embedding train/val và ms/ảnh. Có cache trong args.cache_dir."""
    model = None
    E, ms = {}, {}
    for s in ("train", "val"):
        sub = df[df.split == s]
        key = hashlib.md5(("\n".join(sub["path"]) + backbone).encode()).hexdigest()[:10]
        cache = Path(args.cache_dir) / f"emb_{backbone}_{key}.npz"
        if cache.exists():
            z = np.load(cache)
            E[s], ms[s] = z["X"], float(z["ms"])
        else:
            if model is None:
                model = build_embedder(backbone).to(device)
            E[s], ms[s] = embed(sub, model, device, args.batch_size, args.workers)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, X=E[s], ms=ms[s])
    return E, ms


def run_embedding_lr(df, args, device, c_grid):
    rows = []
    for backbone in args.embed_backbones:
        E, ms = get_embeddings(df, backbone, args, device)
        ytr, yva = df[df.split == "train"].y.values, df[df.split == "val"].y.values
        best = None
        for C in c_grid:
            pipe = make_pipeline(StandardScaler(),
                                 LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
            t0 = time.perf_counter()
            pipe.fit(E["train"], ytr)
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = pipe.predict(E["val"])
            pred_ms = (time.perf_counter() - t0) / len(yva) * 1000
            f1 = macro_f1(yva, pred)
            print(f"  Embedding {backbone} + LR  C={C:<6} val Macro-F1={f1:.4f}")
            if best is None or f1 > best["val_macro_f1"]:
                best = dict(val_macro_f1=f1, best_param=f"C={C}", fit_s=fit_s,
                            predict_ms_per_img=pred_ms, _val_pred=pred)
        rows.append(dict(group="embedding_lr", name=f"{backbone}+LR", is_baseline=False,
                         feature_ms_per_img=ms["val"], total_infer_ms_per_img=ms["val"] + best["predict_ms_per_img"],
                         **best))
    return rows


def build_parser():
    ap = add_data_args(argparse.ArgumentParser())
    ap.add_argument("--embed-backbones", nargs="+", default=["mobilenetv3", "efficientnet_b0"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out", default="results/classical_results.csv")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main():
    args = build_parser().parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    df, classes = load_manifest(args)
    ytr, yva = df[df.split == "train"].y.values, df[df.split == "val"].y.values

    print("\n[1/3] Trích đặc trưng HSV/HOG/LBP")
    t0 = time.perf_counter()
    F = {s: extract_split(df[df.split == s], args.cache_dir) for s in ("train", "val")}
    print(f"  xong sau {time.perf_counter() - t0:.1f}s")
    feat_ms = time_feature_ms(df[df.split == "train"])
    print("  ms/ảnh (1 luồng):", {k: round(v, 2) for k, v in feat_ms.items()})

    print("\n[2/3] SVM baseline + ablation (chọn C theo val)")
    rows = run_ablation(F, ytr, yva, feat_ms, c_grid=[1, 10])

    print("\n[3/3] Embedding + Logistic Regression (chọn C theo val)")
    rows += run_embedding_lr(df, args, device, c_grid=[0.01, 0.1, 1, 10])

    res = pd.DataFrame(rows).drop(columns=["_val_pred"], errors="ignore")
    res.insert(0, "classes", len(classes))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    show = ["group", "name", "val_macro_f1", "best_param", "fit_s", "total_infer_ms_per_img"]
    print("\n", res[show].sort_values("val_macro_f1", ascending=False).to_string(index=False, float_format="%.4f"))
    print(f"\nĐã lưu {args.out}")


if __name__ == "__main__":
    main()
