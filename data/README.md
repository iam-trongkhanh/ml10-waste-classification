# Dữ liệu ML10

RealWaste: Single, Iranmanesh, Raad, UCI ID 908, CC BY 4.0, DOI 10.24432/C5SS4G. https://archive.ics.uci.edu/dataset/908/realwaste
TrashNet: Gary Thung và Mindy Yang, theo điều khoản của nguồn gốc, giữ ghi công tác giả. https://github.com/garythung/trashnet và https://huggingface.co/datasets/garythung/trashnet

Chạy `python data/download.py` (cần Internet và vài GB trống), rồi `python src/audit_data.py`. Nếu tải thủ công, đặt hai ZIP tại data/raw/realwaste.zip và data/raw/trashnet.zip rồi chạy lại script để giải nén. Không commit ảnh gốc. Script chỉ PASS khi số ảnh đọc được theo từng lớp khớp số tham chiếu và không có ảnh lỗi/nhãn lạ. Báo cáo JSON và manifest sinh tại reports/generated. Xem [kết quả kiểm kê](../reports/audit.json).

Đã đọc đủ 4.752 ảnh RealWaste và 2.527 ảnh TrashNet. Ba tệp trùng nội dung theo SHA-256 được kiểm tra thêm cùng các cặp gần giống theo pHash. Xem [từ điển dữ liệu](../docs/TU_DIEN_DU_LIEU.md). Không đưa dữ liệu gốc vào Git.
