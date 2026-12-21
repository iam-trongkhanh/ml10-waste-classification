"""Khoảng tin cậy của Macro-F1 trên validation RealWaste, giữ nguyên mô hình.

Chạy `python src/validation_ci.py` từ gốc dự án. Mỗi lần lấy mẫu lại chọn
nguyên nhóm ảnh gần trùng. Không dùng dự đoán trên tập kiểm tra cuối.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def validation_rows(manifest, predictions):
    """Chỉ ghép khi hai bảng có đúng cùng tập ảnh validation và đáp án."""
    if manifest.groupby("dup_group").split.nunique().max() != 1:
        raise ValueError("Có nhóm ảnh xuất hiện ở nhiều tập.")
    mask = (manifest.domain == "realwaste") & (manifest.split == "val")
    truth = manifest.loc[mask, ["path", "label", "dup_group"]]
    rows = truth.merge(
        predictions[["path", "label", "pred_label"]],
        on=["path", "label"], how="outer", validate="one_to_one", indicator=True,
    )
    if rows.empty or not (rows["_merge"] == "both").all() or rows.isna().any().any():
        raise ValueError("Dự đoán không khớp toàn bộ validation RealWaste.")
    if not rows.pred_label.isin(rows.label.unique()).all():
        raise ValueError("Dự đoán chứa nhãn ngoài phạm vi validation.")
    return rows


def macro_f1(matrix):
    """Hàng là nhãn thật và cột là nhãn dự đoán. Lớp vắng ở cả hai nhận F1 = 0."""
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    scores = np.divide(
        2.0 * np.diag(matrix), denominator,
        out=np.zeros(len(matrix)), where=denominator != 0,
    )
    return float(scores.mean())


def bootstrap_scores(rows, repeats=2000, seed=42):
    """Tính Macro-F1 gốc và điểm từng lần lấy mẫu theo thứ tự mã nhóm."""
    if repeats < 1 or rows.empty:
        raise ValueError("Cần có dữ liệu và ít nhất một lần lấy mẫu.")
    labels = sorted(rows.label.unique())
    truth = pd.Categorical(rows.label, categories=labels).codes
    pred = pd.Categorical(rows.pred_label, categories=labels).codes
    group, names = pd.factorize(rows.dup_group, sort=True)
    if (pred < 0).any() or (group < 0).any() or (truth < 0).any():
        raise ValueError("Thiếu nhãn, thiếu nhóm hoặc có nhãn lạ.")
    # Cộng bảng nhầm lẫn theo nhóm để mọi ảnh cùng nhóm luôn đi cùng nhau.
    matrices = np.zeros((len(names), len(labels), len(labels)), dtype=np.int64)
    np.add.at(matrices, (group, truth, pred), 1)
    rng = np.random.default_rng(seed)
    estimates = np.empty(repeats)
    for i in range(repeats):
        sampled = rng.integers(0, len(names), size=len(names))
        estimates[i] = macro_f1(matrices[sampled].sum(axis=0))
    return macro_f1(matrices.sum(axis=0)), estimates


def group_bootstrap(rows, repeats=2000, seed=42):
    """Báo cáo hai phân vị 2,5% và 97,5% của các lần lấy mẫu lại."""
    point, estimates = bootstrap_scores(rows, repeats, seed)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return point, float(low), float(high)


def paired_difference(first, second, repeats=2000, seed=42):
    """So sánh trên đúng cùng các nhóm được rút ở mỗi lượt, lấy điểm đầu trừ điểm sau."""
    cols = ["path", "label", "dup_group"]
    a = first[cols].sort_values("path").reset_index(drop=True)
    b = second[cols].sort_values("path").reset_index(drop=True)
    if not a.equals(b):
        raise ValueError("Hai mô hình phải được chấm trên cùng ảnh, nhãn và nhóm.")
    # Cùng seed, cùng số nhóm, mã nhóm được sắp thứ tự trong bootstrap_scores.
    left, scores_a = bootstrap_scores(first, repeats, seed)
    right, scores_b = bootstrap_scores(second, repeats, seed)
    low, high = np.quantile(scores_a - scores_b, [0.025, 0.975])
    return left - right, float(low), float(high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true",
                        help="So sánh thêm với EfficientNet-B0 trên cùng các mẫu lại.")
    args = parser.parse_args()
    manifest = pd.read_csv(ROOT / "reports/realwaste/manifest.csv")
    predictions = pd.read_csv(ROOT / "reports/demo/val_predictions.csv")
    rows = validation_rows(manifest, predictions)
    if rows.label.nunique() != 9:
        raise ValueError("Validation RealWaste phải có đủ 9 lớp.")
    score, low, high = group_bootstrap(rows)
    print(f"RealWaste validation: {len(rows)} ảnh, {rows.dup_group.nunique()} nhóm pHash.")
    print(f"Macro-F1 = {score:.6f}. Khoảng tin cậy 95% [{low:.6f}, {high:.6f}].")
    print("Bootstrap theo nhóm, 2.000 lần, seed 42. Giữ nguyên mô hình đã huấn luyện.")
    if args.compare:
        other = pd.read_csv(ROOT / "reports/realwaste/efficientnet_b0_seed0_val_predictions.csv")
        other["path"] = other.path.str.replace(chr(92), "/", regex=False).str.removeprefix("data/raw/")
        efficient = validation_rows(manifest, other)
        score, low, high = group_bootstrap(efficient)
        print(f"EfficientNet-B0: Macro-F1 = {score:.6f}, khoảng 95% [{low:.6f}, {high:.6f}].")
        gap, low, high = paired_difference(efficient, rows)
        print(f"EfficientNet-B0 trừ MobileNetV3: {gap:.6f}, khoảng 95% [{low:.6f}, {high:.6f}].")


if __name__ == "__main__":
    main()
