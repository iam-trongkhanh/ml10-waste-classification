# Đọc kết quả thực nghiệm

Hai thí nghiệm cùng dựa trên [bảng chia ảnh](../realwaste/manifest.csv). Mỗi thí nghiệm trả lời một câu hỏi khác nhau. Tất cả điểm dưới đây được tính trên validation.

## 1. Ứng dụng nhận ra chín loại rác ở bãi rác tốt đến đâu?

Mạng MobileNetV3-Large được tinh chỉnh trên ảnh RealWaste. [Thẻ mô hình](../../models/README.md) giải thích cách huấn luyện, chọn ngưỡng và đọc bản đồ Grad-CAM.

| Tệp | Đọc như thế nào? |
|---|---|
| [Quá trình huấn luyện](mobilenetv3_seed0_history.csv) | Mỗi dòng là một lượt huấn luyện. So sánh Macro-F1 trên validation giữa các lượt và giữa hai giai đoạn. |
| [Cấu hình đã chạy](mobilenetv3_seed0_summary.json) | Xem tham số, số lượt thực tế và thời gian huấn luyện. |
| [Dự đoán từng ảnh](val_predictions.csv) | So nhãn gốc `label` với `pred_label`. `score` là điểm cao nhất, `uncertain` đánh dấu trường hợp dưới ngưỡng. Chín cột bắt đầu bằng `p_` chứa các điểm softmax. Đường dẫn ảnh tính từ `data/raw/`. |
| [Ma trận nhầm lẫn](confusion.csv) | Chọn hàng theo nhãn thật, chọn cột theo dự đoán. Đường chéo là số đoán đúng. Ô ngoài đường chéo có số lớn cho biết một hướng nhầm cần kiểm tra. |
| [Kết quả từng lớp](per_class.csv) | Precision trả lời trong các ảnh bị gọi là nhựa có bao nhiêu ảnh thật sự là nhựa. Recall trả lời trong tất cả ảnh nhựa mô hình tìm ra bao nhiêu. F1 cân bằng hai tỷ lệ đó bằng trung bình điều hòa. `support` là số ảnh thật của lớp. |
| [Cách chọn ngưỡng](thresholds.csv) | `coverage` là phần ảnh có điểm đạt ngưỡng. `accuracy_accepted` chỉ tính trong số ảnh ấy. |
| [Độ trễ trên CPU](latency_cpu.json) | Đơn vị mili giây. Phép đo gồm cả tạo bản đồ Grad-CAM. |

## 2. Mô hình học từ ảnh nền trắng có dùng tốt ở bãi rác không?

Chỉ giữ năm nhãn xuất hiện ở cả hai nguồn gồm bìa các-tông, thủy tinh, kim loại, giấy và nhựa. Dùng một MobileNetV3-Large đã học trên ImageNet và **giữ nguyên toàn bộ trọng số**. Mỗi ảnh được chuyển thành một dãy 960 số. Mô hình hồi quy logistic học từ các dãy số này để chọn một trong năm nhãn. Bước chuẩn hóa đặc trưng và huấn luyện bộ phân loại chỉ dùng các ảnh train của từng cấu hình. Tham số C cố định ở 0,1. Nếu đem mô hình chín lớp đã học trên RealWaste vào hướng TrashNet → RealWaste, thí nghiệm sẽ không còn đo được mô hình chưa từng học ảnh bãi rác.

| Nguồn dùng để học | Nguồn validation | Số ảnh validation | Macro-F1 | Accuracy |
|---|---|---:|---:|---:|
| TrashNet | TrashNet | 360 | 0,9202 | 92,22% |
| TrashNet | RealWaste | 462 | 0,5455 | 56,71% |
| RealWaste | RealWaste | 462 | 0,8824 | 88,31% |
| RealWaste | TrashNet | 360 | 0,5368 | 53,33% |

Khi giữ nguyên bộ phân loại học từ TrashNet và đổi nguồn ảnh đánh giá sang RealWaste, Macro-F1 giảm khoảng 37,47 điểm phần trăm. Theo chiều ngược lại, mức giảm khoảng 34,56 điểm phần trăm. Kết quả cho thấy mô hình nhạy với việc đổi bộ ảnh. Ta chưa thể quy toàn bộ mức giảm cho nền ảnh vì ánh sáng, độ bẩn, cách đặt vật và tỷ lệ các lớp cũng khác nhau.

### Hai cách thử để giảm mức sụt giảm

| Chiều chuyển | Chỉ học nguồn | Thêm một bản biến đổi mạnh cho mỗi ảnh nguồn | Thêm khoảng 10% ảnh train có nhãn ở đích |
|---|---:|---:|---:|
| TrashNet → RealWaste | 0,5455 | 0,4947 | 0,7665 |
| RealWaste → TrashNet | 0,5368 | 0,5564 | 0,7666 |

Các ô là Macro-F1. Phép biến đổi mạnh cắt ảnh ngẫu nhiên, có thể lật, xoay tối đa 25°, thay đổi màu hoặc chuyển về tông xám. Cách này có lợi nhẹ ở một hướng nhưng làm giảm điểm ở hướng còn lại. Thêm 215 ảnh từ tập train RealWaste hoặc 168 ảnh từ tập train TrashNet giúp tăng điểm ở cả hai hướng. Cách thứ hai cần thu thập và gắn nhãn ảnh ở nơi sử dụng nên có thêm chi phí. Không ảnh validation nào được thêm vào huấn luyện.

Dữ liệu đầy đủ có trong [bảng tám cấu hình](cross_domain.csv) và [danh sách ảnh đích được lấy mẫu](target_10pct.csv). Thử nghiệm chéo miền dùng seed 42 để lấy mẫu theo tỷ lệ từng nhãn. Các kết quả là một lần chạy cho mỗi cấu hình và chưa đo mức dao động qua nhiều seed.

## 3. Vì sao mô hình có thể nhầm?

Mở [30 cặp ảnh gốc và Grad-CAM](error_review_30.html) trong trình duyệt hoặc đọc [bảng phân tích](error_review_30.csv). Trong 80 ảnh bị nhầm, chọn tối đa ba ảnh sai có điểm cao nhất mỗi nhãn thật, sau đó bổ sung các lỗi có điểm cao nhất còn lại cho đủ 30. Vì ưu tiên lỗi điểm cao, 29/30 ảnh vẫn vượt ngưỡng 0,55. Tỷ lệ này không đại diện cho toàn bộ ảnh sai. Các giả thuyết có AI hỗ trợ đọc ảnh và cần được kiểm tra thêm. Để tạo lại trang từ đúng trọng số và chú thích đi kèm, chạy `python src/demo_model_review.py` ở thư mục gốc sau khi tải dữ liệu.
