# Hoàn tất mốc 4 và 5 — công việc còn thiếu

Không mở tập kiểm tra để dò mô hình. Bản hiện có là báo cáo giữa kỳ. Khóa quyết định dựa trên tập chọn mô hình, lưu mã băm bảng chia, trọng số, cấu hình và ngưỡng. MobileNetV3-Large đang dùng cho demo: cấu hình và ngưỡng 0,55 đã lưu. Nếu chọn EfficientNet làm mô hình cuối thay vì MobileNet, quyết định trước khi chấm; không đổi vì điểm test.

1. Lấy trọng số thật và mã ứng dụng Gom từ nơi nhóm lưu. Kiểm tra SHA-256 theo [metadata](../models/metadata.json), hoặc huấn luyện lại đúng lệnh README rồi ghi kết quả mới, không gán điểm cũ cho trọng số mới.
2. Chấm đúng 715 ảnh RealWaste thuộc tập test một lần sau khi khóa. Xuất dự đoán từng ảnh, ma trận nhầm lẫn, F1 từng lớp và trung bình, tỷ lệ đúng, khoảng tin cậy lấy mẫu theo nhóm. Tách báo cáo kết quả của mô hình cuối khỏi điểm chọn mô hình đã có.
3. Tự chụp tối thiểu 45 ảnh quanh trường, cố gắng 5 ảnh mỗi loại, một vật chính/ảnh, không mặt người hay thông tin cá nhân. Gắn nhãn thủ công trước khi dự đoán, ghi ngày và môi trường. Giữ độc lập; không dùng để sửa mô hình rồi chấm lại chính ảnh đó. [Mẫu bảng](ANH_TU_CHUP_MAU.csv) chỉ là tiêu đề, không chứa ảnh hay kết quả giả.
4. Hoàn thiện ứng dụng Gradio/Streamlit, thử tải và webcam, định dạng lỗi, ảnh mờ, ngoài lớp, nhiều vật, cảnh báo điểm thấp, 3 loại dự đoán, vùng chú ý, gợi ý thùng. Không cam kết phân loại đúng mọi vật; ghi rõ giới hạn. Chạy CPU trên máy khác; quay video 2–3 phút.
5. Hoàn thiện báo cáo cuối 15–25 trang, 10–15 slide/12 phút; chèn số liệu đã kiểm chứng, ghi nguồn, phân công và AI. Kiểm tra từng con số truy ngược được tới bảng/sổ tay. Hai thành viên tự commit và tự vấn đáp.

Chưa thực hiện các phép chấm và thu ảnh trên trong lần biên tập tài liệu này.
