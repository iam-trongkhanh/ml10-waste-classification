"""Tiện ích dùng chung cho tuần 3 (baseline cổ điển + học chuyển giao).

Manifest CSV (đã khóa ở tuần 2) tối thiểu cần 3 cột: đường dẫn ảnh, nhãn, tập (train/val/test).
Nếu tên cột của bạn khác, truyền --path-col / --label-col / --split-col.
Tuần 3 CHỈ dùng train và val. Tập test không được đụng tới.
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import Dataset

SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val",
    "test": "test", "testing": "test",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def add_data_args(parser):
    parser.add_argument("--manifest", required=True, help="CSV manifest split cố định")
    parser.add_argument("--img-root", default="", help="Thư mục gốc, nối vào cột path nếu path là đường dẫn tương đối")
    parser.add_argument("--path-col", default="path")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--split-col", default="split")
    parser.add_argument("--domain-col", default="domain")
    parser.add_argument("--domain", default=None, help="Lọc theo miền (vd: trashnet / realwaste). Bỏ trống = dùng tất cả")
    parser.add_argument("--classes", default=None, help="Danh sách lớp, phân tách bằng dấu phẩy (vd: cardboard,glass,metal,paper,plastic)")
    return parser


def load_manifest(args):
    df = pd.read_csv(args.manifest)
    df = df.rename(columns={args.path_col: "path", args.label_col: "label", args.split_col: "split"})
    for col in ("path", "label", "split"):
        if col not in df.columns:
            raise ValueError(f"Manifest thiếu cột '{col}'. Các cột hiện có: {list(df.columns)}")

    df["split"] = df["split"].astype(str).str.lower().map(SPLIT_ALIASES)
    if df["split"].isna().any():
        raise ValueError("Cột split có giá trị lạ, chỉ chấp nhận train/val/test (hoặc validation).")

    if args.domain:
        if args.domain_col not in df.columns:
            raise ValueError(f"Không có cột miền '{args.domain_col}' để lọc --domain")
        df = df[df[args.domain_col] == args.domain]

    if args.classes:
        keep = [c.strip() for c in args.classes.split(",")]
        df = df[df["label"].isin(keep)]
        classes = keep
    else:
        classes = sorted(df["label"].unique())

    df = df[df["split"].isin(["train", "val"])].copy()  # chủ động bỏ test
    if args.img_root:
        df["path"] = df["path"].apply(lambda p: str(Path(args.img_root) / p))

    cls2idx = {c: i for i, c in enumerate(classes)}
    df["y"] = df["label"].map(cls2idx)
    if df["y"].isna().any():
        raise ValueError("Có nhãn không nằm trong danh sách lớp.")
    df["y"] = df["y"].astype(int)

    missing = df.loc[~df["path"].apply(lambda p: Path(p).exists()), "path"]
    if len(missing):
        raise FileNotFoundError(f"{len(missing)} ảnh không tồn tại, ví dụ: {missing.iloc[0]}")

    val_only = set(df[df.split == "val"].y) - set(df[df.split == "train"].y)
    if val_only:
        print(f"[CẢNH BÁO] Lớp {val_only} có ở val nhưng không có ở train")

    df = df.reset_index(drop=True)
    print(f"Manifest: {len(df)} ảnh | lớp: {classes}")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    return df, classes


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


class ImageDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df["path"].tolist()
        self.y = df["y"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.y[i]
