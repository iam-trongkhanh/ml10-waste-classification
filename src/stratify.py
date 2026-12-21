"""Giữ nguyên test đã khóa. Phân tầng train/val theo nguồn và nhãn, không tách nhóm."""
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/week2/split_manifest.csv"
TARGET = ROOT / "reports/realwaste/manifest.csv"


def stratum(row):
    return row["domain"], row["label"]


def repartition(rows, seed=42):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dup_group"]].append(row)
    if any(len({r["split"] for r in group}) != 1 for group in groups.values()):
        raise ValueError("Nhóm pHash đã bị tách trong dữ liệu gốc.")
    # Giữ trọn tập test từ mốc 2, kể cả các nhóm có nhiều nhãn khác nhau.
    pool = [group for group in groups.values() if group[0]["split"] != "test"]
    counts = Counter(stratum(r) for group in pool for r in group)
    # Trong 85% ảnh còn lại, validation chiếm 15/85.
    targets = {key: round(n * 15 / 85) for key, n in counts.items()}
    rng = random.Random(seed)
    rng.shuffle(pool)
    # Phân các nhóm nhiều ảnh trước, sau đó dùng các nhóm đơn để bù đúng chỉ tiêu.
    pool.sort(key=len, reverse=True)
    remaining = counts.copy()
    assigned = Counter()
    for group in pool:
        items = Counter(stratum(r) for r in group)
        fits = all(assigned[k] + n <= targets[k] for k, n in items.items())
        need = max((targets[k] - assigned[k]) / remaining[k] for k in items)
        use_val = fits and rng.random() < need
        for row in group:
            row["split"] = "val" if use_val else "train"
        if use_val:
            assigned.update(items)
        remaining.subtract(items)
    if assigned != Counter(targets):
        raise ValueError("Không đạt chỉ tiêu phân tầng. Hãy kiểm tra các nhóm nhiều nhãn.")
    return rows


def main():
    with SOURCE.open(encoding="utf-8-sig") as f:
        rows = repartition(list(csv.DictReader(f)))
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with TARGET.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(Counter((r["domain"], r["split"]) for r in rows))


if __name__ == "__main__":
    main()
