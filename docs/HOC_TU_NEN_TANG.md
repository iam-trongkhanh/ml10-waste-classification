# Học ML10 từ đầu – tài liệu nội bộ nhóm

## 1. Mình thực sự làm gì?

Bạn đưa lên một ảnh lon nước, hệ thống trả về kim loại. Nhưng điều quan trọng hơn là: nếu lon đó bị móp, dính bùn, nằm trên một đống rác thì hệ thống còn đoán đúng không? Đó là lý do đề có hai bộ ảnh. Mục tiêu không phải xây robot nhặt rác hay nhận diện tất cả vật thể trong một ảnh. Mỗi ảnh giả định có một vật chính. Classification trả về loại của ảnh, khác Object Detection (tìm vị trí và loại từng vật).

## 2. Ảnh được máy tính đọc như nào?

Một file JPG chứa byte đã nén. Pillow giải mã nó thành lưới pixel. Mỗi pixel RGB có 3 giá trị đỏ, lục, lam. Ví dụ (255,0,0) là đỏ; (0,0,0) đen; (255,255,255) trắng. Ảnh 224×224×3 có 150.528 số. PyTorch thường dùng C×H×W, thêm chiều batch thành N×3×224×224. Resize đưa các ảnh về cùng kích thước; chuyển tensor và chuẩn hóa đúng thông số của model tiền huấn luyện. CPU có thể đọc và giải mã ảnh, GPU thực hiện nhiều phép nhân tensor song song; không phải GPU tự hiểu ảnh.

X là pixel hoặc đặc trưng trích từ pixel, y là tên lớp thật trong thư mục. Ví dụ file trong Plastic có nhãn plastic. Không đưa đường dẫn hoặc tên thư mục vào X, nếu không model có thể nhìn đáp án thay vì nhìn vật thể. Ảnh mới không có nhãn, model trả điểm cho từng lớp.

## 3. Tại sao hai dataset?

RealWaste: rác chụp tại bãi rác, nền phức tạp. TrashNet: vật đặt trên nền trắng. Cùng chai nhựa nhưng bối cảnh khác nhau. Domain là môi trường/phân phối dữ liệu; domain shift là sự thay đổi đó. Một model học nền trắng có thể dùng nền như đường tắt, không thực sự phân biệt chất liệu. Giống như học xe máy trong phòng sáng rồi thi với ảnh xe ban đêm. Hai bộ có 5 lớp chung; so sánh trên đúng 5 lớp chứ không gộp 9 lớp với 6 lớp. Xem từ điển để biết số lượng từng lớp.

## 4. Tuần 1 tự đọc và kiểm tra

Chạy script tải, sau đó audit. Nếu thiếu file, số ảnh không khớp hoặc lỗi giải mã, phải ghi lại và xử lý chứ không sửa con số kỳ vọng cho đẹp. SHA256 giống nhau nghĩa là nội dung byte giống nhau (bỏ qua khả năng va chạm cực nhỏ); ảnh đã đổi kích thước hay nén lại có SHA khác. Tuần 2 dùng pHash để tìm ảnh có vẻ gần giống, kiểm tra trực quan và nhóm chúng. Ví dụ một lon được chụp 3 lần, 2 ảnh ở train và 1 ảnh ở test thì model có thể ghi nhớ lon đó. Cần nhóm cả 3 và đặt cùng một tập. Không tự nhận đã xử lý near duplicate chỉ vì đã kiểm tra SHA256.

## 5. EDA và tiền xử lý (tuần 2)

EDA là nhìn dữ liệu trước khi quyết định cách học: đếm lớp, xem 10 ảnh/lớp, độ sáng, kích thước, màu, ảnh lỗi, gần trùng, xem embedding t-SNE hoặc UMAP. Mỗi biểu đồ trả lời câu hỏi gì và dẫn tới quyết định gì? Ví dụ Plastic có 921 ảnh, Textile chỉ 318: nếu model thiên về lớp lớn, accuracy có thể che giấu lớp yếu. Dùng loss có trọng số, tính trọng số từ train. Split 70/15/15 theo nhóm gần trùng, cố giữ tỷ lệ lớp; tỷ lệ có thể lệch nhẹ vì không tách nhóm. Train để học, validation chọn tham số/ngưỡng, test để đánh giá cuối. Augmentation tạo biến thể lật, xoay, crop, màu chỉ trên train. Không tăng cường trước khi split, vì ảnh gốc và ảnh biến đổi có thể nằm hai tập.

## 6. Đặc trưng thủ công và mô hình (tuần 3)

HSV histogram: đếm phân bố màu theo hue (sắc màu), saturation (độ bão hòa), value (độ sáng). Ví dụ ảnh 10 pixel có 6 đỏ, 4 xanh → histogram đơn giản [0.6, 0.4]. Không biết màu nằm ở đâu. HOG: chia vùng và đếm hướng biến thiên độ sáng, giúp mô tả cạnh/hình dạng. LBP: so sánh pixel hàng xóm với pixel trung tâm để mô tả hoa văn/kết cấu. Ví dụ 8 hàng xóm lớn hơn hoặc bằng tâm thì ghi 1, nhỏ hơn ghi 0; tạo mã nhị phân và histogram. Mỗi loại có điểm mạnh yếu, cần đo ablation: HSV riêng, HOG riêng, LBP riêng và kết hợp trên validation, giữ cùng split. SVM học ranh giới trên vector đặc trưng; scaler fit train nếu dùng. Đây là baseline bắt buộc.

CNN: kernel trượt trên ảnh, nhân từng giá trị rồi cộng để tạo feature map. Ví dụ [10,10,80] nhân [-1,0,1] cho 70, phản ứng mạnh khi sáng thay đổi. Nhiều kernel và nhiều tầng học dần cạnh, hoa văn, hình dạng. Trọng số không tự có ý nghĩa nếu chưa học. Trong training: ảnh → dự đoán → loss so với y → backprop tính gradient → optimizer chỉnh trọng số. Inference: ảnh → dự đoán, không cập nhật trọng số.

Embedding: vector đặc trưng sâu của ảnh. Ví dụ vector [0.2, 0.9, -0.1] chỉ minh họa, thực tế nhiều chiều. Trích embedding từ backbone tiền huấn luyện, fit Logistic Regression trên train, đánh giá validation. Không dùng ảnh test để fit scaler hay giảm chiều phục vụ model. t-SNE/UMAP là trực quan hóa, không chứng minh mô hình phân lớp tốt chỉ vì nhìn thấy cụm.

Transfer Learning: dùng mạng đã học ảnh tổng quát (ImageNet), thay classifier thành 9 lớp. MobileNetV3 nhẹ, EfficientNet-B0 là kiến trúc thứ hai. Giai đoạn 1 freeze backbone, chỉ train head; giai đoạn 2 mở một phần backbone, learning rate nhỏ. Freeze nghĩa là không cập nhật trọng số; cần quản lý cả chế độ BatchNorm khi freeze. Loss cross-entropy so sánh logits và nhãn; dùng class weight nếu cần. Early stopping theo validation, lưu checkpoint tốt nhất. Ghi seed, model, lr, augmentation, lớp mở, epochs, score và thời gian. Không có GPU thì embedding + LR là phương án học tạm, không thay thế đủ hai model chuyển giao bắt buộc.

## 7. Đánh giá (tuần 3–4)

Accuracy = số ảnh đoán đúng/tổng. Precision lớp nhựa = trong số ảnh đoán nhựa có bao nhiêu nhựa thật. Recall lớp nhựa = trong tất cả ảnh nhựa thật tìm được bao nhiêu. F1 = 2PR/(P+R). Macro-F1 = trung bình F1 của từng lớp, cho các lớp trọng số ngang nhau. Ví dụ 3 lớp có F1 0.9, 0.8, 0.4 thì macro = 0.7. Confusion matrix chỉ ra nhựa hay bị nhầm thành thủy tinh không. Mốc 0.85 trên RealWaste là kỳ vọng của cô, chưa phải kết quả nhóm.

Đánh giá chéo miền gồm 4 trường hợp: T→T, T→R, R→R, R→T; dùng 5 lớp chung. Ví dụ minh họa T→T 0.8 nhưng T→R 0.3, giảm 0.5 điểm Macro-F1: dấu hiệu model không tổng quát tốt. Không coi con số minh họa là kết quả. Thử augmentation mạnh và bổ sung 10% ảnh train miền đích, giữ nguyên tập test đích. Đo hiệu quả bằng cùng metric, cùng split. Không dò ngưỡng theo test. Grad-CAM dùng gradient và feature map của lớp convolution để tạo heatmap vùng ảnh góp phần vào quyết định, không phải xác định nguyên nhân chắc chắn. Ví dụ model đoán nhựa nhưng vùng nóng nằm ở nền, cần điều tra shortcut. Phân tích 30 ảnh sai thật, gắn nhóm nguyên nhân, tự chụp tối thiểu 45 ảnh quanh trường, không có mặt người hay thông tin cá nhân.

## 8. MVP (tuần 4)

MVP = sản phẩm nhỏ nhất có thể sử dụng được. Gradio cho upload/webcam, kiểm tra ảnh, gọi model đã huấn luyện, hiện top 3 lớp, điểm tin cậy, Grad-CAM và gợi ý thùng hữu cơ/tái chế/khác. Ngưỡng thấp thì nói chưa chắc chắn. Ví dụ 0.36, 0.33, 0.31 thì model không phân biệt rõ; ngưỡng thật chọn trên validation, không bịa số. Gợi ý thùng tùy quy định địa phương và độ sạch; không khẳng định vật nguy hại có thể tái chế. Chạy CPU trên máy khác, đo latency, size model. Không cần Kubernetes hay cloud phức tạp để lấy điểm MVP.

## 9. Tự vấn đáp (tuần 1)

1. Vì sao chọn ML10? Phân loại ảnh rác trong thực tế; kiểm tra khác môi trường, không chỉ accuracy đẹp.
2. X và y là gì? Pixel/đặc trưng từ ảnh và nhãn vật liệu từ thư mục.
3. Vì sao 2 dataset? Đo domain shift giữa nền trắng và bãi rác.
4. Vì sao 9 lớp nhưng cross-domain 5? Chỉ 5 nhãn tương đương trong cả hai bộ.
5. Ảnh giống nhau trong train/test gây gì? Điểm đánh giá có thể cao giả vì model đã thấy vật/ảnh đó.
6. SHA256 và pHash khác gì? Byte giống hệt và hình ảnh gần giống; pHash cần xác minh trực quan.
7. Vì sao không chia sau augmentation? Dễ để ảnh gốc và biến thể ở hai tập, leakage.
8. Vì sao không lấy accuracy làm mục tiêu duy nhất? Lớp ít mẫu có thể bị bỏ qua; macro-F1 tính ngang nhau.
9. MVP nhận gì, trả gì? Một ảnh chính; top 3 loại, điểm, Grad-CAM, gợi ý thùng, có trạng thái chưa chắc chắn.
10. Hiện có kết quả chưa? Chưa. Tuần 1 mới chuẩn bị; phải tải và audit dataset thật, tuần sau mới EDA và train.

Cả hai tự trả lời bằng ví dụ của mình, rồi đổi vai hỏi. Nếu không trả lời được, đọc lại đúng đoạn liên quan, không học thuộc.
