# MVP tuần 4 (kế hoạch, chưa triển khai)

Dùng Gradio, chạy trên laptop CPU hoặc Colab. Người dùng tải ảnh/chụp webcam → kiểm tra ảnh RGB, resize 224×224, chuẩn hóa giống lúc train → model → softmax → 3 lớp có điểm cao nhất → nếu điểm cao nhất thấp hơn ngưỡng chọn trên validation thì ghi "chưa chắc chắn" → Grad-CAM hiển thị vùng ảnh góp phần vào dự đoán → hướng dẫn nhóm thùng hữu cơ/tái chế/khác, tùy quy định phân loại địa phương và độ sạch vật liệu.

Ví dụ chai nhựa sạch có thể tái chế; chai dính chất nguy hại không tự động coi là tái chế. Không đưa ra hướng dẫn chắc chắn đối với vật không thuộc lớp đã học. Softmax không mặc định là xác suất đúng đã hiệu chỉnh.

Nghiệm thu: ảnh thường, ảnh sai định dạng, ảnh mờ, ảnh ngoài lớp, ảnh có nhiều vật (cảnh báo giới hạn), ngưỡng thấp, top 3 tổng hợp, Grad-CAM, chạy CPU trên máy khác theo README; đo độ trễ và dung lượng model. Không lưu ảnh người dùng mặc định. Video dự phòng 2–3 phút. Chưa báo cáo kết quả giả.
