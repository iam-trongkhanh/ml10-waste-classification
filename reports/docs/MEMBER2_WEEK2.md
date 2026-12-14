– Tuần 2

## Cài đặt
Từ thư mục gốc repo:

```bash
pip install -r requirements.txt
pip install -r requirements-week2.txt
python data/download.py
python src/audit_data.py
python src/week2_member2.py
```

Sau đó mở `notebooks/01_week2_pipeline.ipynb` và chạy lần lượt các cell. Embedding dùng MobileNetV3-Small pretrained; lần đầu tải weights có thể cần Internet. Nếu máy không có GPU, notebook chạy CPU nhưng sẽ chậm.

## Đầu ra
`reports/week2/`:
- `image_eda.csv`: thông tin ảnh, độ sáng, RGB, saturation, pHash, nhóm trùng và split.
- `eda_summary.csv`: thống kê theo domain/lớp.
- `phash_pairs.csv`: cặp ảnh gần giống theo pHash (Hamming distance <= ngưỡng).
- `split_manifest.csv`: manifest cố định seed 42, nhóm near-duplicate không bị chia qua nhiều tập.
- `split_distribution.csv`: số ảnh theo split/domain/label.
- `week2_summary.json`: tóm tắt và kiểm tra rò rỉ nhóm.
- `embeddings_mobilenetv3.npy`, `embedding_manifest.csv`: sinh ở notebook.

Tỷ lệ 70/15/15 là mục tiêu gần đúng; do giữ các nhóm gần trùng nguyên vẹn, số ảnh thực tế có thể lệch. Không chỉnh tay split để đạt tỷ lệ đẹp. pHash chỉ tìm ảnh gần giống về mặt cảm nhận; mọi cặp đáng ngờ cần kiểm tra bằng mắt.

**Chú ý:** Script yêu cầu `reports/generated/manifest.csv` từ audit thật. Không dùng số liệu giả lập để báo cáo. Không commit ảnh gốc hoặc model weights lớn.
