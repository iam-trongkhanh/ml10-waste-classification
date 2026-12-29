# 6. Yêu cầu bổ sung của cô — ML10

## 1. Phân loại đa nhãn (multi-label)
Trước đây, một ảnh → một loại rác (ví dụ nhựa). Giờ một ảnh có chai nhựa và lon kim loại → hai nhãn cùng lúc. Không dùng softmax để ép chọn một loại. Ta dùng 9 bộ phân loại nhị phân độc lập (hồi quy logistic một-chống-còn-lại); mỗi nhãn có điểm 0–1, giữ nhãn đạt 0,5.

RealWaste/TrashNet chỉ có một nhãn gốc trên mỗi ảnh. Thí nghiệm tạo ảnh ghép hai loại từ đúng tập train hoặc val, giữ cả hai nhãn; học cả ảnh đơn và ghép. Đây là nhãn kế thừa, không bảo đảm mọi vật có trong ảnh nguồn được gắn đủ nhãn; không thay thế ảnh thật. Muốn chứng minh ngoài đời, gắn đủ nhãn cho ảnh nhiều rác thật, để riêng và điền [mẫu CSV](ANH_DA_NHAN_MAU.csv). Code có tùy chọn đánh giá tập đó.

Chấm: F1 trung bình 9 lớp (Macro-F1), F1 gộp (Micro-F1), tỷ lệ đúng toàn bộ tập nhãn (exact match), tỷ lệ nhãn sai (Hamming loss). Ví dụ thật có {nhựa, kim loại}, máy chỉ trả nhựa: đúng 1, bỏ sót 1, F1 của ví dụ = 2/3, exact match = 0. Không so trực tiếp F1 đa nhãn với F1 đơn nhãn cũ vì bài toán khác.

Đọc tiếp [10 — Tinh chỉnh mạng đa nhãn](DA_NHAN_TINH_CHINH_10.md) để so BCE với binary focal trên cùng EfficientNet-B0.

## 2. Học ít mẫu (few-shot learning)
Cô viết “Few short learning”; hiểu là few-shot. Giữ MobileNetV3 đã học ImageNet, đóng băng mạng, chỉ học bộ phân loại bằng 1, 5, 10 hoặc 20 ảnh có nhãn mỗi loại (9, 45, 90, 180 ảnh). Chạy 3 lần lấy mẫu, cùng 713 ảnh validation. Mỗi lần dùng tập nhỏ lồng nhau. Đây là học chuyển giao với ít nhãn, không phải huấn luyện mạng từ đầu hay phương pháp meta-learning.

## 3. Học bán giám sát (semi-supervised learning)
Chỉ cho máy biết nhãn 10 ảnh mỗi loại (90 ảnh). 3.234 ảnh train còn lại được che nhãn. Bước 1: học từ 90 ảnh; bước 2: dự đoán ảnh không nhãn; lấy nhãn giả nếu điểm >=0,90 (tối đa 50 ảnh mỗi lớp); bước 3: học lại bằng ảnh có nhãn thật + nhãn giả. So với mô hình chỉ học 90 ảnh, cùng seed và validation. Nếu nhãn giả sai, kết quả có thể giảm. Không dùng validation hoặc test để tạo nhãn giả. Không gọi việc thêm 10% ảnh đích **có nhãn thật** trước đây là bán giám sát.

## 4. F1 tăng do tiền xử lý hay mô hình?
Chạy bảng 2 × 2 với cùng 3.324 ảnh train, 713 ảnh validation, cùng bộ phân loại, C=0,1 và hai mạng đóng băng. “Cơ bản”: resize 224×224 + chuẩn hóa ImageNet. “Tăng tương phản”: thêm autocontrast 1% trước bước cơ bản (áp dụng cả train và val; không học từ nhãn).

| | Cơ bản | Tăng tương phản |
|---|---|---|
| MobileNetV3 | A | B |
| EfficientNet-B0 | C | D |

B−A và D−C đo ảnh hưởng tiền xử lý trong từng mạng; C−A và D−B đo ảnh hưởng việc đổi mạng trong cùng cách xử lý. Nếu khác nhau, hiệu quả phụ thuộc tổ hợp. Không tuyên bố mô hình nào chắc chắn tốt hơn từ một lần chạy. Đây là thí nghiệm mới, không giải thích toàn bộ chênh lệch của hai mô hình tinh chỉnh cũ.

**Bằng chứng cũ đã có, cùng C=0,1:** MobileNetV3 đóng băng + logistic 85,96%, EfficientNet-B0 đóng băng + logistic 85,88%, chênh −0,08 điểm phần trăm khi đổi sang EfficientNet. Cùng SVM C=10, bỏ đặc trưng đường cạnh: màu + kết cấu 76,47% so với cả ba đặc trưng 73,32% (+3,14 điểm). Đây là ảnh hưởng nhóm đặc trưng, không phải toàn bộ tiền xử lý ảnh. Cùng bộ phân loại chuyển miền TrashNet→RealWaste: nguồn đơn 54,55%, tăng cường mạnh 49,47% (−5,09 điểm), thêm ảnh đích có nhãn 76,65% (+22,09 điểm). Chiều ngược lại tăng cường 53,68→55,64%. [Bảng thử gốc](../reports/realwaste/trials.csv) · [Bảng chuyển miền](../reports/demo/cross_domain.csv). Chưa có kết quả mới cho bảng 2×2.

## 5. Đóng góp của nhóm là gì?
Đóng góp kiểm chứng được từ bài cũ: kiểm tra dữ liệu/ảnh trùng, so sánh đặc trưng thủ công với đặc trưng học sâu, đánh giá chuyển miền, thử bổ sung ảnh đích có nhãn. Phần mở rộng mới: xây dựng quy trình đa nhãn, thử học ít nhãn/bán giám sát và tách hai yếu tố bằng đối chứng. Chỉ nói kết quả và đóng góp thực nghiệm mới sau khi chạy ra bảng; không tự nhận phát minh mạng, không gán đóng góp cá nhân khi chưa xác nhận.

**Cải tiến phương pháp cụ thể:** [file số 8](DONG_GOP_TINH_CHINH_8.md) — thay hàm lỗi để ưu tiên mẫu khó, có đối chứng với hàm lỗi gốc. Mục tiêu Macro-F1 >95%, chưa đo đạt.

## 6. Chạy code và đọc bảng
[Mở Colab](https://colab.research.google.com/github/iam-trongkhanh/ml10-waste-classification/blob/ml10-rebuild/notebooks/THUC_NGHIEM_BO_SUNG_7.ipynb). Script [src/week4_extensions.py](../src/week4_extensions.py) tạo few_shot.csv, semi_supervised.csv, multilabel.csv, ablation.csv, synthetic_pairs.csv và protocol.json. Không đụng 715 ảnh test cuối. 3 seed chỉ áp dụng few-shot/bán giám sát. Đa nhãn ảnh ghép và 2×2 là một lần chạy. Chưa có ảnh thật đa nhãn đã gắn nhãn; chưa chạy huấn luyện mới tại môi trường hiện tại. Không điền F1 giả. Tùy chọn --real-labels dành cho đánh giá ngoài riêng, cần ảnh chưa từng dùng, kiểm tra gần trùng thủ công và đủ nhãn.
