# ML10 - Phân loại rác thải trong điều kiện thực tế

Đồ án Học máy, nhóm 2 người. Mục tiêu không chỉ là đoán đúng loại rác mà còn xem mô hình có dùng được khi ảnh chụp ở nơi khác với ảnh đã học hay không.

Ví dụ: học chai nhựa đặt trên nền trắng, sau đó gặp chai nhựa móp méo ở bãi rác. Nếu mô hình đoán sai nhiều, ta cần tìm hiểu lý do và cải thiện. Đó là dịch chuyển miền (domain shift).

Tuần 1: đề xuất, dữ liệu, từ điển, phân công và Git. Chưa huấn luyện mô hình hay báo cáo điểm thực nghiệm. Đọc `docs/DE_XUAT_TUAN_1.docx`, `docs/HOC_TU_NEN_TANG.md`, `docs/TU_DIEN_DU_LIEU.md` và `docs/KE_HOACH.md`.

## Chạy kiểm tra dữ liệu

Python 3.11 hoặc 3.12 khuyến nghị. Trên Mac/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python data/download.py
python src/audit_data.py
python -m unittest discover -s tests -v
```

Nếu dùng Colab, clone repo sau khi đã push, `%cd` vào repo, chạy `!pip install -r requirements.txt`, `!python data/download.py`, `!python src/audit_data.py`. Dữ liệu ở ổ tạm runtime, lưu lại audit.json trước khi ngắt kết nối. Nếu lỗi tải, xem data/README.md.

## Cấu trúc

- data/: tải dữ liệu và ghi nguồn.
- src/: hàm kiểm tra và về sau là tiền xử lý, huấn luyện, đánh giá.
- notebooks/: bài thực hành tuần 1, sau đó bổ sung EDA, features, models, error analysis.
- models/: lưu mô hình hoặc link tải sau huấn luyện.
- app/: kế hoạch MVP (chưa có mô hình thật).
- reports/: kết quả thực nghiệm, báo cáo và slide.
- tests/: kiểm tra script trên dữ liệu giả lập.

## Git và phân công

Mỗi thành viên dùng tài khoản Git của chính mình, tự chạy, sửa, giải thích và commit. Không tạo commit giả cho đồng đội. Repo khởi tạo bằng AI, nhóm cần đọc và kiểm chứng trước khi nộp. AI được dùng để giải thích kiến thức, soạn thảo và tạo script kiểm tra; nhóm ghi rõ việc dùng AI và chịu trách nhiệm về kết quả. Xem docs/KE_HOACH.md.
