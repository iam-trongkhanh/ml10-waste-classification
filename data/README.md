# Dữ liệu ML10

RealWaste: Single, Iranmanesh, Raad, UCI ID 908, CC BY 4.0, DOI 10.24432/C5SS4G. https://archive.ics.uci.edu/dataset/908/realwaste
TrashNet: Gary Thung và Mindy Yang, MIT theo đề cương; giữ ghi công và điều khoản gốc. https://github.com/garythung/trashnet và https://huggingface.co/datasets/garythung/trashnet

Chạy `python data/download.py` (cần Internet và vài GB trống), rồi `python src/audit_data.py`. Nếu tải thủ công, đặt hai ZIP tại data/raw/realwaste.zip và data/raw/trashnet.zip rồi chạy lại script để giải nén. Không commit ảnh gốc. Script chỉ PASS khi số ảnh đọc được theo từng lớp khớp số tham chiếu và không có ảnh lỗi/nhãn lạ. Báo cáo JSON và manifest sinh tại reports/generated. Ghi lại ngày tải, kích thước, SHA256, tổng số ảnh và lý do nếu có sai lệch.

Trạng thái khởi tạo: chưa tải được ZIP thật do lỗi DNS của môi trường tạo repo; số liệu trong tài liệu lấy từ đề cương và nguồn công bố. Các bài kiểm thử nhỏ dùng ảnh giả lập, không phải kết quả dataset. SHA256 chỉ phát hiện file giống hệt; tuần 2 cần perceptual hash (pHash) và kiểm tra mắt để tìm ảnh gần giống.
