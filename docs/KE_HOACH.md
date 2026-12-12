# Kế hoạch nhóm hai người

Tên thành viên 1: Lê Trọng Khánh. Thành viên 2: bổ sung họ tên, MSSV, GitHub sau khi thống nhất. Phân công dưới đây là đề xuất theo mục G của ML10, chưa phải xác nhận đóng góp.

| Tuần | Khánh | Thành viên 2 | Cả hai / tiêu chí nghiệm thu |
|---|---|---|---|
| 1 | Phát biểu bài toán, từ điển, tải RealWaste | Tải TrashNet, kiểm tra nhãn, thiết lập Git, nghiên cứu MVP | 2–3 trang, link Git, hai ZIP kiểm tra PASS, mỗi người commit thực |
| 2 | EDA 10 ảnh/lớp, độ sáng/màu, pHash, chia nhóm 70/15/15 | Pipeline resize/normalize, train-only augmentation, embedding và t-SNE/UMAP | Manifest split cố định, không nhóm trùng qua tập; notebook EDA có nhận xét |
| 3 | HSV/HOG/LBP + SVM baseline, embedding + LR, ablation và thời gian | MobileNetV3 và EfficientNet-B0, freeze rồi unfreeze, early stopping; log tham số | Baseline + 3 mô hình, validation Macro-F1, 5 slide |
| 4 | Phân tích 30 ảnh sai, thu 45 ảnh thật, đo lỗi từng lớp | 4 chiều cross-domain, 2 phương pháp giảm shift, Grad-CAM, Gradio, độ trễ CPU | Khóa ngưỡng trước Test, bảng kết quả, demo chạy và video dự phòng |
| Tuần thi | Hoàn thiện báo cáo/ảnh tự chụp | Đóng gói model/README/demo | Báo cáo 15–25 trang, 10–15 slide, tự vấn đáp cả hai phần |

Tuần 1 chia 5 việc: (1) thống nhất phạm vi, (2) chạy tải hai dataset, (3) chạy kiểm kê và ghi bằng chứng, (4) đọc 9/6 nhãn và giải thích domain shift, (5) tạo GitHub repo, thêm đồng đội, mỗi người sửa phần mình và tự commit. Không nghiệm thu nếu chưa có bằng chứng dữ liệu. Mỗi người dành một buổi học chung để hỏi đáp.

Các rủi ro: dataset lớn → tải vào ổ tạm Colab; GPU hết quota → trích embedding CPU làm phương án tạm nhưng vẫn cần hai model chuyển giao theo đề; ảnh gần trùng → group trước split; test đích không được dùng để huấn luyện khi thêm 10% ảnh đích; ảnh tự chụp chỉ dùng đánh giá riêng. Chụp ảnh an toàn, không nhặt rác sắc nhọn, không chụp người hoặc dữ liệu cá nhân.

Đánh giá chéo miền: 5 lớp chung, cùng nhãn và cách tính Macro-F1. Bốn thí nghiệm train TrashNet/test TrashNet; train TrashNet/test RealWaste; train RealWaste/test RealWaste; train RealWaste/test TrashNet. Dùng tập train/val của miền nguồn, giữ test từng miền cố định. Thêm 10% ảnh miền đích chỉ lấy từ phần train đích, không lấy test; báo rõ số lượng và baseline tương ứng. Thử augmentation mạnh trên train nguồn. Chọn cấu hình bằng validation, không chọn lại theo test. Báo cáo độ lệch chuẩn qua seed hoặc khoảng tin cậy có mô tả phương pháp.

Git: repo private ban đầu, thêm đồng đội và cấp cô quyền xem khi nộp. Không push dataset, thông tin cá nhân, token hoặc model lớn. Mỗi người mở branch, commit, pull request và review chéo. Không giả danh commit của người khác.
