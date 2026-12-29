# 14. Ôn vấn đáp cuối môn — ML10 (Gom)

**Đọc file này trước buổi vấn đáp.** Bản cập nhật 29/12/2026, theo yêu cầu mới của cô. Số liệu bên dưới là kết quả đã lưu trên GitHub, không phải số liệu dự kiến. Các phần mở rộng đã có code nhưng chưa có kết quả huấn luyện mới. Không nói đã đạt F1 >95%.

## 1. Giới thiệu bài toán trong 30 giây

Nhóm em xây dựng hệ thống nhận diện rác từ ảnh và hướng dẫn phân loại rác. Vấn đề chính là máy có thể nhận diện tốt ảnh sạch trên nền trắng nhưng kém khi gặp rác thật ngoài môi trường. Vì vậy nhóm so sánh nhiều cách học, kiểm tra khả năng đổi môi trường, rồi đề xuất cải tiến cách tính lỗi để ưu tiên ảnh khó. Yêu cầu mới là nhận diện nhiều loại rác trong một ảnh, thử học ít nhãn, học bán giám sát và phát hiện vị trí từng vật.

## 2. Dữ liệu và tiền xử lý

**Cô hỏi: Dữ liệu lấy ở đâu, có bao nhiêu ảnh?**

RealWaste: 4.752 ảnh rác thực tế, 9 lớp, công bố năm 2023. TrashNet: 2.527 ảnh, 6 lớp, chủ yếu nền trắng, công bố năm 2016. Tổng 7.279 ảnh. Hai bộ có 5 loại chung: bìa các-tông, thủy tinh, kim loại, giấy, nhựa. Dùng RealWaste cho bài chính 9 lớp, dùng 5 lớp chung để thử chuyển miền.

**Cô hỏi: Dữ liệu chia như thế nào?**

| Tập | RealWaste | TrashNet |
|---|---:|---:|
| Huấn luyện | 3.324 | 1.773 |
| Chọn mô hình (validation) | 713 | 381 |
| Kiểm tra cuối (test) | 715 | 373 |

Giữ nguyên nhóm ảnh trùng/gần trùng khi chia để máy không học thuộc ảnh rồi gặp lại trong tập chấm. Chọn tham số trên validation; chỉ chấm test sau khi khóa mô hình.

**Cô hỏi: Có nhiễu không? Xử lý thế nào?**

Có nhiễu nền, bóng đổ, vật bẩn/móp và nhãn mâu thuẫn. 7.279 ảnh đọc được, 0 ảnh hỏng, 3 tệp dư trùng hoàn toàn, 127 cặp nghi gần trùng. Giữ chung nhóm; chưa sửa nhãn mâu thuẫn. 85 ảnh có độ sáng bất thường trong 4.211 ảnh khảo sát vẫn được giữ vì phản ánh điều kiện thực tế. Không dùng bộ lọc Gaussian hay trung vị trong quy trình phân loại gốc. Tăng cường ảnh giúp mô hình thích nghi, không phải khử nhiễu trực tiếp.

**Cô hỏi: Tiền xử lý cụ thể?**

Chuyển RGB, đổi kích thước 224×224 cho mạng sâu (128×128 cho đặc trưng thủ công), chia giá trị màu cho 255, chuẩn hóa theo ImageNet. Tập học có cắt ngẫu nhiên, lật ngang, xoay tối đa 12°, đổi màu/độ sáng. Tập validation/test không tăng cường ngẫu nhiên. Trọng số hàm lỗi giúp lớp ít ảnh không bị lép vế. Tăng tương phản tự động 1% là thí nghiệm mới, không phải kết quả cải thiện đã chứng minh.

## 3. Mô hình và kết quả cũ

| Phương pháp | Máy học gì? | Macro-F1 | Tỷ lệ đúng |
|---|---|---:|---:|
| SVM + đặc trưng thủ công | Ranh giới phân loại từ 2.316 số | 73,32% | 73,49% |
| MobileNetV3 + logistic | Mạng đóng băng trích 960 số, học bộ phân loại | 85,96% | 85,69% |
| MobileNetV3-Large tinh chỉnh | Học thêm các khối cuối mạng | 89,37% | 88,78% |
| EfficientNet-B0 tinh chỉnh | Học thêm các khối cuối của kiến trúc khác | 90,36% | 90,04% |

Đều dùng 3.324 ảnh học và 713 ảnh validation. Đây là điểm lưu thật, chưa phải điểm test. [Bảng kết quả](../reports/realwaste/validation.csv).

**Đặc trưng thủ công là gì?** Con người thiết kế công thức đo màu (HSV: 512 số), đường cạnh (HOG: 1.764 số), kết cấu (LBP: 40 số). Tổng 2.316 số/ảnh. Không nhập bằng tay từng ảnh. Mạng sâu tự học cách trích xuất dấu hiệu từ ảnh.

**Tinh chỉnh là gì?** Mạng đã học ảnh ImageNet. Đổi đầu phân loại thành 9 lớp, giữ phần trích đặc trưng để học đầu mới, rồi mở một phần hoặc toàn bộ mạng để học thêm với tốc độ học nhỏ hơn.

**Vì sao Gom chọn MobileNet dù EfficientNet cao hơn?** MobileNet đã có hồ sơ ngưỡng và độ trễ CPU; EfficientNet hơn khoảng 0,99 điểm F1 trên validation. Chưa đủ bằng chứng so tốc độ, dung lượng và chất lượng thực tế để kết luận lựa chọn tối ưu. Repo hiện chưa chứa mã ứng dụng chạy được/trọng số thật; cần lấy bản nhóm lưu để demo. Không nhận đã tích hợp bản cải tiến.

## 4. Chấm điểm và đổi môi trường

**Precision, Recall, F1 khác nhau thế nào?** Ví dụ MobileNet: 140 ảnh nhựa thật, máy gọi 134 ảnh là nhựa, đúng 119. Precision = 119/134 = 88,81%; Recall = 119/140 = 85%; F1 = 2×119/(134+140) = 86,86%. Macro-F1 là trung bình F1 của 9 lớp; mỗi lớp quan trọng ngang nhau. Accuracy là tổng ảnh đoán đúng/tổng ảnh (633/713 = 88,78%). Dùng Macro-F1 làm chính vì số ảnh giữa các lớp không đều.

**Cô hỏi: Đổi môi trường ảnh hưởng thế nào?**

| Học → chấm (5 lớp chung) | Macro-F1 |
|---|---:|
| TrashNet → TrashNet | 92,02% |
| TrashNet → RealWaste | 54,55% |
| RealWaste → RealWaste | 88,24% |
| RealWaste → TrashNet | 53,68% |

Cùng cách trích đặc trưng MobileNet đóng băng và logistic. Tăng cường mạnh TrashNet→RealWaste giảm xuống 49,47%; thêm 215 ảnh RealWaste có nhãn nâng lên 76,65%. Chiều ngược lại tăng cường mạnh lên 55,64%, thêm 168 ảnh đích có nhãn lên 76,66%. Kết quả cho thấy môi trường ảnh hưởng rõ; chưa chứng minh riêng nền là nguyên nhân duy nhất. [Bảng gốc](../reports/demo/cross_domain.csv).

## 5. Yêu cầu mới của cô — trả lời đúng bản chất

**Đa nhãn là gì? Xử lý thế nào?** Ảnh có chai nhựa và lon kim loại → cả hai nhãn bằng 1, các nhãn khác bằng 0 nếu đã gắn đủ nhãn. Đầu ra sigmoid cho 9 điểm độc lập, giữ nhãn từ 0,5; không dùng softmax ép một lớp. Hai bộ dữ liệu chỉ gắn một nhãn chính nên tạo 3.324 ảnh ghép train, 713 ảnh ghép validation, mỗi ảnh ghép từ hai lớp trong cùng tập. Học cả ảnh đơn và ghép. So logistic độc lập, EfficientNet-B0 + hàm lỗi nhị phân (BCE) và binary focal. Chấm Macro-F1, Micro-F1, tỷ lệ đúng toàn bộ nhãn, tỷ lệ nhãn sai. Ảnh ghép không thay thế ảnh thật đã gắn đủ nhãn. Chưa có điểm mới. [Code](../src/week4_multilabel.py).

**Học ít mẫu (few-shot) là gì?** Chỉ học bộ phân loại trên 1, 5, 10, 20 ảnh có nhãn mỗi lớp, tương ứng 9, 45, 90, 180 ảnh. Mạng MobileNet đã học trước được giữ nguyên. Dùng cùng 713 ảnh validation và 3 lần lấy mẫu để so F1. Không phải huấn luyện mạng từ đầu; chưa có điểm mới.

**Học bán giám sát (semi-supervised) là gì?** Cho máy biết nhãn 90 ảnh (10 ảnh/lớp), che nhãn 3.234 ảnh train còn lại. Học từ 90 ảnh, tự dự đoán nhãn cho ảnh chưa có nhãn; nhận điểm từ 0,90, tối đa 50 ảnh dự đoán mỗi lớp. Học lại với nhãn thật + nhãn giả. So với chỉ dùng 90 ảnh, cùng seed và validation. Nhãn giả sai có thể làm F1 giảm. Việc thêm 10% ảnh đích *có nhãn thật* ở thử nghiệm cũ không phải bán giám sát. [Code học ít mẫu/bán giám sát](../src/week4_extensions.py).

**Phát hiện vật thể (object detection) khác gì đa nhãn?** Đơn nhãn trả một loại; đa nhãn trả các loại có mặt; phát hiện vật thể trả loại, khung bao và số lượng từng vật. Cần ảnh có nhãn vị trí thật, không thể suy ra khung từ một nhãn RealWaste. Đánh giá bằng độ giao nhau khung dự đoán/khung thật (IoU), Precision, Recall, F1 và mAP (độ chính xác trung bình theo lớp và ngưỡng IoU). Không so trực tiếp F1 phát hiện vật thể với Macro-F1 phân loại. Xem [bài 12](PHAT_HIEN_VAT_THE_12.md). Trên 159 ảnh TACO kiểm tra, Gom đạt F1 phát hiện 14,89% ở ngưỡng 27%. Tỷ lệ tìm được vật nhỏ tăng khi thu khung tham chiếu nhưng chất lượng chung giảm.

## 6. Câu quan trọng nhất: Em đóng góp gì? F1 tăng do đâu?

Nhóm đề xuất đổi cách tính lỗi khi học. Giữ nguyên EfficientNet-B0 và trọng số lớp, thay Cross Entropy bằng Focal Loss có trọng số. Nhân lỗi với (1−p)^2, p là điểm mạng gán cho nhãn đúng. Ví dụ p=0,9 thì hệ số 0,01; p=0,3 thì 0,49. Giảm ảnh hưởng tương đối của mẫu dễ để chú ý mẫu khó. Có thể làm nhãn sai ảnh hưởng mạnh hơn, nên phải thực nghiệm. Focal Loss đã có trong nghiên cứu; đóng góp của nhóm là áp dụng và đối chứng trên rác, không phải phát minh thuật toán.

| | Xử lý cơ bản | Thêm tăng tương phản |
|---|---|---|
| Cross Entropy | A | B |
| Focal Loss | C | D |

Giữ nguyên dữ liệu, kiến trúc, lịch học, trọng số lớp và seed. C−A, D−B đo tác động hàm lỗi; B−A, D−C đo tác động tiền xử lý. Chạy 3 seed ghép cặp. Không lấy điểm 90,36% cũ trừ điểm C mới để quy hết cho Focal vì lịch học đã thay đổi.

Ngoài ra notebook 7 có bảng 2×2 riêng: MobileNet/EfficientNet đóng băng × có/không tăng tương phản, cùng bộ phân loại logistic. Đó là phép tách ảnh hưởng **đổi kiến trúc** khỏi tiền xử lý; không nhầm với phép đối chứng hàm lỗi ở trên. Dữ liệu cũ cùng logistic C=0,1: MobileNet 85,96%, EfficientNet 85,88%; cùng SVM C=10, bỏ đặc trưng đường cạnh tăng 73,32→76,47%. Các kết quả mới của cả hai bảng chưa có.

**Cô hỏi: F1 đã trên 95% chưa?** Chưa xác nhận. Hiện cao nhất 90,36% trên 713 ảnh validation. Mục tiêu là Macro-F1 >95% trên bài 9 lớp; cần chạy notebook 9, chọn theo trung bình validation của 3 seed, khóa trọng số rồi đánh giá 715 ảnh test. Không xóa ảnh khó, không lấy điểm accuracy của những ảnh được chấp nhận thay cho Macro-F1 toàn tập. Ví dụ ngưỡng 0,85 cho accuracy 95,35% trên 602/713 ảnh được nhận, bỏ 111 ảnh; đó **không phải** F1 >95%.

**Cô hỏi: Sau khi đạt F1 >95%, quăng dữ liệu thô vào thì kết quả thế nào?**

Chưa biết cho đến khi đo. F1 trên tập test không bảo đảm ảnh mới ngoài đời cũng đạt 95%. Nhóm sẽ giữ nguyên mô hình đã khóa, tự chụp ít nhất 45 ảnh chưa qua chỉnh sửa (cố gắng 5 ảnh mỗi lớp), gắn nhãn thật trước khi chạy, tránh ảnh trùng và gần trùng dữ liệu cũ. Cùng một tập ảnh được chạy hai cách: (1) chỉ đổi RGB, resize 224×224, chuẩn hóa bắt buộc; (2) thêm tăng tương phản 1%. Đánh dấu cách nào là quy trình đã chốt khi huấn luyện. So Macro-F1, Accuracy, F1 từng lớp và ma trận nhầm lẫn. Ảnh đầu vào đều là ảnh thô; ứng dụng tự làm tiền xử lý. Không bỏ resize/normalize vì mạng cần đầu vào đúng định dạng. Nếu kết quả giảm, phân tích ánh sáng, nền, góc chụp, vật biến dạng hoặc nhãn; không tự khẳng định nguyên nhân. Không chọn lại mô hình theo ảnh ngoài. Phép thử này dành cho ảnh một vật chính; đa nhãn và phát hiện vật thể cần nhãn và chỉ số riêng.

| Tập đánh giá | Macro-F1 |
|---|---:|
| Validation cũ (EfficientNet-B0) | 90,36% |
| Test cuối 715 ảnh sau chốt | Chưa đo |
| Ảnh thô ngoài thực tế — xử lý cơ bản | Chưa đo |
| Cùng ảnh thô — thêm tăng tương phản | Chưa đo |

[Mẫu ghi nhãn ảnh thật](ANH_TU_CHUP_MAU.csv) · [Code kiểm tra ảnh thô](../src/week3/raw_external_test.py) · [Colab 9](https://colab.research.google.com/github/iam-trongkhanh/ml10-waste-classification/blob/ml10-rebuild/notebooks/TINH_CHINH_DONG_GOP_9.ipynb) (ô cuối). Chưa có ảnh thật và checkpoint mới nên chưa có số liệu để trả lời bằng phần trăm.

## 7. Trước buổi vấn đáp — mở đúng file

| Việc | Mở ở đâu |
|---|---|
| Xem dữ liệu và hình thật | [Notebook EDA](../notebooks/01_week2_pipeline.ipynb) |
| Đối chiếu kết quả cũ | [Notebook mô hình gốc](../notebooks/02_week3_pipeline.ipynb) |
| Học ít mẫu, bán giám sát, đa nhãn cơ sở, đổi mạng × tiền xử lý | [Colab 7](https://colab.research.google.com/github/iam-trongkhanh/ml10-waste-classification/blob/ml10-rebuild/notebooks/THUC_NGHIEM_BO_SUNG_7.ipynb) |
| Đóng góp hàm lỗi × tiền xử lý, chấm cuối | [Colab 9](https://colab.research.google.com/github/iam-trongkhanh/ml10-waste-classification/blob/ml10-rebuild/notebooks/TINH_CHINH_DONG_GOP_9.ipynb) |
| Đa nhãn tinh chỉnh | [Colab 11](https://colab.research.google.com/github/iam-trongkhanh/ml10-waste-classification/blob/ml10-rebuild/notebooks/DA_NHAN_TINH_CHINH_11.ipynb) |

**Demo:** mở ứng dụng thật nếu nhóm có bản chạy; thử ảnh một vật, ảnh nhiều vật, ảnh khó; nói rõ chế độ nào đã triển khai. Mở bảng dự đoán và F1, giải thích một ảnh sai. Không diễn giải Grad-CAM (vùng ảnh ảnh hưởng đến dự đoán) là khung phát hiện vật thể.

**Còn thiếu trước nghiệm thu:** kết quả mới 7/9/11, test cuối 715 ảnh, ảnh đa nhãn thật, 45 ảnh quanh trường theo đề cương, cải thiện độ chính xác phát hiện, kiểm tra Gom ngoài thực địa, báo cáo/slide cuối và phân công cá nhân đúng sự thật. Khi có kết quả mới, cập nhật tài liệu này từ CSV/JSON và dự đoán thật, không tự điền số. Đọc [file 1](HOC_TU_NEN_TANG_1.md) nếu cần học công thức chi tiết.
