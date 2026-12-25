# Đối chiếu đề cương ML10

Nguồn: [Classroom](https://classroom.google.com/c/ODk4NTgwMTczNjI4/a/ODk0MTY0NDU1OTI5/details) → [2_De_cuong_chi_tiet_16_de_tai.docx](https://drive.google.com/file/d/1FJdJJyKFN1IavMDdYuqGpEmaIUP_4uAs/view), mục ML10, phần 3–5, phụ lục. Mỗi dòng dưới đây có minh chứng hoặc ghi rõ chưa hoàn tất. Không tự chấm điểm.

| Bước | Yêu cầu của cô | Minh chứng / trạng thái |
|---|---|---|
| 1. Hiểu và khám phá dữ liệu | Số ảnh, kích thước, độ sáng, màu theo loại/nguồn; 10 ảnh mỗi lớp; ảnh gần trùng; t-SNE/UMAP | [Sổ tay mốc 2 có hình](../notebooks/01_week2_pipeline.ipynb), [kiểm kê](../reports/audit.json), [thống kê](../reports/week2/eda_summary.csv), [cặp gần trùng](../reports/week2/phash_pairs.csv). Có nhận định và quyết định. |
| 2. Tiền xử lý | Chia nhóm 70/15/15; 224 × 224; chuẩn hóa; tăng cường chỉ tập học; trọng số lớp; ảnh hỏng/ngoại lai | [Bảng chia chính](../reports/realwaste/manifest.csv), [mã](../src/week3/transfer.py), sổ tay mốc 2. Đã đối chiếu 0 nhóm nằm nhiều tập. Hàm lưu ảnh nhỏ có, chưa xác nhận bộ ảnh nhỏ đã lưu đầy đủ. |
| 3. Đặc trưng | Màu HSV, cạnh HOG, kết cấu LBP; đóng góp từng loại; biểu diễn sâu + bộ phân loại; thời gian | [Mã](../src/week3/classical.py), [22 lần thử](../reports/realwaste/trials.csv), [11 cấu hình](../reports/realwaste/validation.csv). |
| 4. Xây dựng mô hình | Mốc SVM, biểu diễn+hồi quy logistic, MobileNetV3 và EfficientNet; hai giai đoạn, dừng sớm, dò tham số | [Mã](../src/week3/transfer.py), [lần chạy MobileNet](../reports/demo/mobilenetv3_seed0_summary.json), [EfficientNet](../reports/realwaste/efficientnet_b0_seed0_summary.json), [lịch sử](../reports/demo/mobilenetv3_seed0_history.csv). Có dò C; chưa đủ bằng chứng dò có hệ thống tốc độ học, mức tăng cường, số khối mở. |
| 5. Đánh giá | F1 theo lớp, ma trận 9 lớp, tỷ lệ đúng, khoảng tin cậy/độ lệch chuẩn; bốn tổ hợp chéo miền và hai cách giảm; Grad-CAM; CPU và kích thước | [Sổ tay thực nghiệm](../notebooks/02_week3_pipeline.ipynb), [ma trận](../reports/demo/confusion.csv), [kết quả chéo miền](../reports/demo/cross_domain.csv), [khoảng tin cậy](../src/validation_ci.py), [độ trễ](../reports/demo/latency_cpu.json), [kích thước](../models/metadata.json). Tất cả điểm hiện tại là tập chọn mô hình; chưa có đánh giá cuối. |
| 6. Ứng dụng | Gradio/Streamlit, tải/chụp webcam, 3 lớp, vùng chú ý, hướng dẫn thùng, chưa chắc chắn | [Kế hoạch app](../app/README.md), [ngưỡng](../reports/demo/thresholds.csv), [thẻ mô hình](../models/README.md). Mã và trọng số lưu riêng chưa có đường dẫn tải xác minh; chưa kiểm tra chạy trên máy khác. |
| 7. Phân tích và kết luận | 30 ảnh sai; giải thích chéo miền bằng biểu diễn sâu/vùng chú ý; 45 ảnh quanh trường | [30 lỗi](../reports/demo/error_review_30.csv), [ảnh/vùng chú ý](../reports/demo/error_review_30.html), [tọa độ biểu diễn](../notebooks/eda_projection.csv). Chưa có 45 ảnh tự chụp và kết quả; chưa chứng minh nguyên nhân chéo miền chỉ do nền. |

## Tiến độ và sản phẩm

| Yêu cầu | Trạng thái |
|---|---|
| Mốc 1 — đề xuất 2–3 trang, dữ liệu, từ điển, phân công | [Đề xuất](DE_XUAT_TUAN_1.pdf), [từ điển](TU_DIEN_DU_LIEU.md), [phân công](KE_HOACH.md) |
| Mốc 2 — sổ tay khám phá dữ liệu | [Có kết quả](../notebooks/01_week2_pipeline.ipynb) |
| Mốc 3 — sổ tay thực nghiệm, 5 slide | [Có kết quả](../notebooks/02_week3_pipeline.ipynb), [5 slide](../reports/ML10_Giua_ky.pdf), [báo cáo](BAO_CAO_MOC_2_3.pdf) |
| Mốc 4 — mô hình cuối, điểm kiểm tra, lỗi, demo | Còn trọng số/app, kiểm tra cuối và ảnh tự chụp |
| Mốc 5 — 8 sản phẩm và vấn đáp | Còn báo cáo PDF cuối 15–25 trang, slide 10–15 trang, video demo 2–3 phút, xác nhận chạy trên máy khác, minh chứng đóng góp |

Tám sản phẩm cuối: (1) báo cáo PDF, (2) kho mã và commit thật từng thành viên, (3) hướng dẫn tải/giấy phép, (4) sổ tay đã chạy, (5) trọng số hoặc link tải, (6) ứng dụng và video dự phòng, (7) slide, (8) README. Sản phẩm riêng: bảng chéo miền bốn tổ hợp đã có, 45 ảnh quanh trường chưa có. Phần mở rộng INT8 tùy chọn, chưa làm.

Trọng số chấm ML10: hiểu bài 10, khám phá 10, tiền xử lý/đặc trưng 15, mô hình 20, đánh giá 20, demo 10, báo cáo/phản biện 10, tái lập/mã 5. Mốc kỳ vọng F1 trung bình ≥0,85 trên RealWaste; điểm tập chọn mô hình đã vượt nhưng không thay thế tập kiểm tra.

Phân công hai người theo đề: người 1 khám phá, chia nhóm, đặc trưng, hồi quy logistic, ảnh thực tế, lỗi; người 2 học chuyển giao, chéo miền, bản đồ vùng chú ý, ứng dụng. [Phân công nhóm](KE_HOACH.md) là kế hoạch, không tự xác nhận đóng góp chưa làm. Khai báo AI theo README.
