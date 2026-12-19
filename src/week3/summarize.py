"""Gộp kết quả classical + transfer thành 1 bảng val Macro-F1 (dùng cho slide).

    python src/summarize.py
Xuất results/summary_val_macro_f1.md và .csv
"""
import json
from pathlib import Path

import pandas as pd

rows = []
cl = Path("results/classical_results.csv")
if cl.exists():
    for r in pd.read_csv(cl).itertuples():
        rows.append(dict(
            nhom=r.group, mo_hinh=r.name + (" (baseline)" if r.is_baseline else ""),
            val_macro_f1=f"{r.val_macro_f1:.4f}", std="-", n_seed=1,
            thoi_gian_train_s=f"{r.fit_s:.1f}", suy_luan_ms_anh=f"{r.total_infer_ms_per_img:.2f}",
            tham_so=r.best_param, _sort=r.val_macro_f1))

tf = pd.DataFrame([json.loads(p.read_text()) for p in Path("results/transfer").glob("*_summary.json")])
for model, g in (tf.groupby("model") if len(tf) else []):
    rows.append(dict(
        nhom="transfer", mo_hinh=model, val_macro_f1=f"{g.val_macro_f1.mean():.4f}",
        std=f"{g.val_macro_f1.std(ddof=1):.4f}" if len(g) > 1 else "-", n_seed=len(g),
        thoi_gian_train_s=f"{g.train_time_s.mean():.0f}", suy_luan_ms_anh=f"{g.val_infer_ms_per_img.mean():.2f}",
        tham_so=f"trainable P1={int(g.trainable_params_phase1.iloc[0]):,} / P2={int(g.trainable_params_phase2.iloc[0]):,}",
        _sort=g.val_macro_f1.mean()))

df = pd.DataFrame(rows).sort_values("_sort", ascending=False).drop(columns="_sort")
df.to_csv("results/summary_val_macro_f1.csv", index=False)
Path("results/summary_val_macro_f1.md").write_text(df.to_markdown(index=False))
print(df.to_markdown(index=False))
