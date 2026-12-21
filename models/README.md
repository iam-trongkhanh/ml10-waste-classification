# Mô hình phân loại chín loại rác

Ảnh đi qua MobileNetV3-Large, một mạng học cách biểu diễn màu, cạnh, kết cấu và hình dạng. Đầu ra có chín điểm cho chín loại rác của RealWaste. Thông số của lần chạy nằm trong [metadata.json](metadata.json). Trọng số được lưu riêng trong gói ứng dụng.

## Mô hình đã học như thế nào?

Hãy hình dung một người biết nhận ra vật thể trong ảnh nhưng chưa quen cách phân loại rác. Đầu tiên ta dạy người ấy ghép những dấu hiệu đã biết với các nhãn mới. Sau đó ta cho phép điều chỉnh cả cách nhận ra dấu hiệu, chẳng hạn nhận ra bìa các-tông đã vò hoặc bị ướt.

1. **Bắt đầu từ mạng đã học trên ImageNet.** Phần trích đặc trưng biến ảnh thành nhiều bản đồ số. Một vùng có giá trị cao có thể phản ánh sự xuất hiện của một kiểu cạnh hay kết cấu. Phần phân loại gom các dấu hiệu để cho điểm từng nhãn.
2. **Đóng băng phần trích đặc trưng.** Giữ nguyên các tham số và thống kê của phần này, chỉ học lại phần phân loại trong tối đa ba lượt. Một lượt qua dữ liệu huấn luyện gọi là *epoch*. Mỗi lần cập nhật dùng một nhóm 32 ảnh. Do mã bỏ nhóm cuối không đủ 32 ảnh, mỗi lượt dùng 3.296 trong 3.324 ảnh đã xáo trộn.
3. **Tinh chỉnh sáu khối cuối.** Mở lại một phần bộ trích đặc trưng để học dấu hiệu của rác thực tế. Tốc độ cập nhật của phần này là 0,0001, thấp hơn phần phân loại 0,0003 để hạn chế làm mất kiến thức sẵn có. Chạy tối đa sáu lượt. Trong mỗi giai đoạn, nếu Macro-F1 trên validation không cải thiện đủ trong hai lượt liền thì dừng sớm. Giữ bộ trọng số tốt hơn giữa hai giai đoạn.
4. **Xử lý chênh lệch số ảnh.** Hàm mất mát đo giá phải trả khi đưa điểm thấp cho nhãn đúng. Trọng số cho mỗi lớp bằng tổng số ảnh train chia cho tích của 9 với số ảnh train thuộc lớp đó. Một ảnh vải, thuộc nhóm ít ảnh, có trọng số cao hơn một ảnh nhựa. Ở train, mạng gặp những phiên bản cắt ngẫu nhiên, lật ngang, xoay tối đa 12° và thay đổi màu. Ở validation và khi dự đoán, ảnh RGB được đưa về 224 × 224 rồi chuẩn hóa cùng cách với ImageNet, không dùng các biến đổi ngẫu nhiên.

## Cách đọc kết quả trong ứng dụng

- **Ba nhãn đầu** được chọn sau khi dùng softmax để chuyển chín điểm thô thành chín trọng số dương có tổng bằng 1. Ba số lớn nhất có thể cộng lại dưới 100% vì sáu nhãn còn lại vẫn có điểm. Điểm 90% cho nhựa không bảo đảm cứ 100 ảnh như vậy sẽ có đúng 90 ảnh nhựa.
- **Chưa chắc chắn** xuất hiện nếu điểm cao nhất dưới 55%. Ngưỡng này được chọn trên validation. Bảng [thresholds.csv](../reports/demo/thresholds.csv) thử các ngưỡng từ 0,50 đến 0,95, cách nhau 0,05. Ưu tiên ngưỡng thấp nhất đạt ít nhất 90% đúng trên những ảnh được trả lời và còn giữ ít nhất 10% số ảnh. Đây là quy tắc thực hành cho bản demo. Nó có thể bỏ sót dự đoán sai nhưng có điểm cao, đặc biệt với ảnh ngoài chín lớp.
- **Bản đồ Grad-CAM** cho biết vùng nào trên ảnh đóng góp dương vào điểm thô của lớp đứng đầu. Mã tính độ nhạy của điểm này khi thay đổi từng bản đồ đặc trưng cuối, lấy trung bình độ nhạy trên mỗi bản đồ rồi dùng các trung bình ấy làm trọng số khi cộng các bản đồ lại. Giữ phần dương và phóng từ lưới 7 × 7 lên kích thước ảnh. Vùng đỏ cho thấy đóng góp lớn tương đối trong ảnh đó. Màu đỏ trên nền là một dấu hiệu cần kiểm tra thêm. Bản đồ không vẽ ranh giới vật thể và không chứng minh nguyên nhân dự đoán.
- **Giới hạn sử dụng.** Mô hình giả định ảnh có một vật chính. Ảnh phong cảnh, nhiều vật, vật hiếm gặp hoặc ảnh từ nơi khác có thể cho điểm cao sai lệch. Hướng dẫn bỏ thùng cần kết hợp quan sát thực tế và quy định tại địa phương.

## Kết quả trên tập validation

Tập train gồm 3.324 ảnh RealWaste. Tập validation gồm 713 ảnh. Mô hình dự đoán đúng 633/713 ảnh, đạt Accuracy 88,78% và Macro-F1 0,8937. Phép tính này dùng đủ chín lớp và tất cả ảnh validation, kể cả ảnh bị cảnh báo. Đây là số đo trên tập đã dùng để chọn mô hình và ngưỡng, chưa phải kết quả kiểm tra cuối cùng.

Ở ngưỡng 55%, ứng dụng trả lời trực tiếp 686 ảnh và cảnh báo 27 ảnh. Trong các ảnh được trả lời trực tiếp, 90,67% có nhãn đứng đầu đúng. Hai con số cần đọc cùng nhau vì tăng ngưỡng có thể làm tỷ lệ đúng tăng nhưng số ảnh được trả lời giảm.

Trọng số chiếm 16,27 MiB. Đo 30 ảnh validation trên CPU Apple M2 Pro, bốn luồng, sau hai lần làm nóng, thời gian trung vị 12,2 ms/ảnh. 95% số lần đo hoàn thành trong khoảng 20,3 ms trở xuống. Thời gian tính từ khi có ảnh RGB đã đọc trong bộ nhớ đến khi nhận được điểm và ảnh Grad-CAM mã hóa JPEG. Thời gian tải ảnh và vẽ giao diện phụ thuộc từng máy.


## Đối chiếu kết quả

Xem [hướng dẫn thí nghiệm](../README.md#chạy-lại-thí-nghiệm) và [bảng dự đoán](../reports/demo/val_predictions.csv).
