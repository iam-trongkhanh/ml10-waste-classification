# 12 · Gom tìm và đếm từng vật rác

[Mở notebook 13 trên Colab](https://colab.research.google.com/github/iam-trongkhanh/ml10-waste-classification/blob/ml10-rebuild/notebooks/PHAT_HIEN_VAT_THE_13.ipynb) · [Chạy Gom](../app/README.md) · [Kết quả gốc](../reports/detection/metrics.json)

Ảnh có hai chai nhựa và một lon. Phân loại đơn chọn một nhãn chính. Đa nhãn cho biết có nhựa và kim loại. **Phát hiện vật thể** (*object detection*) cần chỉ được từng chai, từng lon ở đâu. Mỗi dự đoán có hai góc của khung chữ nhật, loại rác và điểm tin cậy. Đếm các khung còn lại theo loại cho ta số lượng **ước tính**. Có thể đếm sai khi một vật sinh hai khung hoặc vật nhỏ bị bỏ qua.

## 1. Vì sao cần bộ ảnh khác?

Nhãn “nhựa” của cả ảnh RealWaste hoặc TrashNet không cho biết tọa độ chai. Vùng tô sáng Grad-CAM cho biết phần ảnh ảnh hưởng tới quyết định phân loại, cũng không phải nhãn vị trí. Nhóm dùng riêng [TACO, Trash Annotations in Context](https://arxiv.org/abs/2003.06975) của Proença và Simões, với rác trên đường, bãi biển và nhiều bối cảnh khác. [Tệp nhãn đã cố định phiên bản](https://github.com/pedropro/TACO/blob/70479ad9adc3da971a8ae75ac97eb1026910eec7/data/annotations.json) có **1.500 ảnh, 4.784 vật, 60 lớp nguồn**.

**Quyền sử dụng.** [Giấy phép MIT của kho TACO](https://github.com/pedropro/TACO/blob/70479ad9adc3da971a8ae75ac97eb1026910eec7/LICENSE) áp dụng cho phần mềm. Trường `license` của ảnh ghi 466 ảnh từ OpenLitterMap có thông báo Open Database License, 319 ghi CC (Creative Commons, không rõ biến thể), 715 để trống. Không suy ra quyền tái phân phối ảnh từ giấy phép phần mềm. Kho này không đóng gói ảnh TACO. Trước khi công bố lại ảnh cần kiểm tra quyền từng ảnh. Mẫu RealWaste có sẵn của Gom dùng riêng cho phân loại.

Mỗi chú thích nối với ảnh qua `image_id`. `category_id` chỉ lớp, `bbox` gồm vị trí trái, trên và chiều rộng, cao tính bằng điểm ảnh gốc. Chẳng hạn, **ví dụ minh họa** khung (100, 50, 200, 100) trong ảnh 1.000 × 500 có góc phải dưới (300, 150). Chia tọa độ ngang cho 1.000 và dọc cho 500 được (0,1 · 0,1 · 0,3 · 0,3). Tỷ lệ này giúp đặt khung đúng trên ảnh hiển thị ở kích thước khác. Máy nhận ba kênh màu đỏ, lục, lam, co ảnh về 320 × 320. Đánh đổi là vật rất nhỏ chỉ còn vài điểm ảnh.

### Ánh xạ và kiểm tra dữ liệu

Chỉ dùng 1.034 ảnh có liên kết bản thu nhỏ 640 điểm ảnh, tương ứng 3.328 vật. 466 ảnh còn lại thiếu bản thu nhỏ nên nằm ngoài thử nghiệm này. Điều đó làm thay đổi nguồn ảnh đại diện. [Bảng đầy đủ 60 tên lớp](../reports/detection/audit.json) và [quy tắc theo mã](../src/detection/data.py) cho phép kiểm tra từng quyết định.

| Nhóm của Gom | Ví dụ từ TACO | Học | Kiểm định | Kiểm tra |
|---|---|---:|---:|---:|
| Bìa các tông | Lõi giấy, hộp carton, hộp pizza | 147 | 19 | 36 |
| Thức ăn thừa | Food waste | 6 | 1 | 1 |
| Thủy tinh | Chai, lọ, cốc, mảnh kính | 125 | 39 | 23 |
| Kim loại | Lon, lá nhôm, nắp kim loại | 315 | 42 | 65 |
| Rác hỗn hợp | Vật chưa rõ loại, đầu lọc thuốc lá, bao bì hỗn hợp, pin | 686 | 132 | 158 |
| Giấy | Giấy báo, khăn giấy, cốc giấy | 120 | 29 | 24 |
| Nhựa | Chai nhựa, màng, túi, xốp, ống hút nhựa | 938 | 197 | 223 |
| Vải và quần áo | Không có nhãn tương ứng chắc chắn | 0 | 0 | 0 |
| Cành lá | Không có nhãn tương ứng | 0 | 0 | 0 |

Đây là quy ước gom nhãn cho bài toán thị giác. Hộp đồ uống nhiều lớp được xếp theo dạng hộp. Giày có nhiều vật liệu nên đưa vào hỗn hợp. Không dùng bảng này để quyết định cách thải bỏ pin. Mô hình chỉ học **7 nhóm**. Hai vị trí còn lại luôn có điểm 0 để giữ đúng thứ tự của Gom. Nhựa có 938 vật học trong khi thức ăn chỉ có 6, nên một dự đoán đúng hay sai ở lớp hiếm có thể làm điểm trung bình theo lớp thay đổi nhiều.

- Cả 1.034 ảnh tải được, giải mã được và qua kiểm tra tỷ lệ. Loại ảnh 1305 trùng điểm ảnh với 1173. Cắt ba khung vượt mép về biên ảnh. Không có khung rỗng, trùng cùng nhãn hay xung đột cùng tọa độ bị loại thêm. Kiểm tra tự động này chưa xác nhận mọi nhãn vật liệu đúng bằng mắt.
- So dấu vân tay thị giác 63 bit từ các thành phần tần số thấp mô tả sáng tối, kể cả ảnh lật ngang. Nếu khác tối đa 8 bit, nối thành nhóm. A gần B và B gần C thì cả ba đi cùng nhau. Có 3 cặp gần trùng, tổng cộng 1.030 nhóm. Cách này vẫn có thể bỏ sót ảnh đổi góc hoặc cắt rất mạnh.
- [Danh sách chia theo ảnh](../reports/detection/split.csv) dùng hạt giống 42, thử 1.200 cách phân nhóm gần tỷ lệ 70/15/15 và ưu tiên cân đối số ảnh, số vật mỗi lớp. Không dùng điểm mô hình để chia. Không có nhóm hay ảnh trùng đã nhận diện nào xuất hiện ở hai tập.

| Sau lọc | Ảnh | Ảnh có nhiều vật | Vật | Vật nhỏ |
|---|---:|---:|---:|---:|
| Học, điều chỉnh trọng số | 722 | 453 | 2.337 | 1.702 |
| Kiểm định, chọn phiên bản và ngưỡng | 152 | 92 | 459 | 323 |
| Kiểm tra cuối | 159 | 106 | 530 | 368 |
| Tổng | 1.033 | 651 | 3.326 | 2.393 |

## 2. Máy tìm khung như thế nào?

Nhóm chọn [SSDLite với MobileNetV3-Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html). SSD (*Single Shot MultiBox Detector*) dự đoán nhiều khung trong một lượt xem ảnh. Bản Lite dùng phép tích chập gọn hơn, phù hợp chạy trên trình duyệt. Mô hình xuất ra khoảng 8,8 MiB, tức khoảng 9,2 triệu byte. Trọng số ban đầu học từ COCO (*Common Objects in Context*), bộ ảnh vật thể đời thường.

1. MobileNetV3 trích xuất dấu hiệu hình ảnh ở sáu mức chi tiết. Nhóm cố định phần này, lưu tạm kết quả cho ảnh và bản lật ngang để giảm công tính trên bộ xử lý đồ họa Apple qua Metal. Phần cố định có thể bỏ qua dấu hiệu riêng của rác.
2. Mỗi vị trí thử sáu hình chữ nhật có dáng khác nhau. Tổng cộng 6 × (20² + 10² + 5² + 3² + 2² + 1²) = **3.234 khung tham chiếu**. Hai phần được huấn luyện sẽ điều chỉnh tâm, chiều rộng, chiều cao và chấm điểm loại rác hoặc nền.
3. Khi học, ghép khung tham chiếu với vật thật theo mức chồng lấp. Mô hình bị phạt khi chọn sai loại và khi cạnh khung lệch. Với mỗi khung dương, ưu tiên tối đa ba khung nền dễ bị nhầm nhất để nền trống không lấn át bài học. Cả hai cấu hình học 12 vòng, mỗi lượt cập nhật dùng tối đa 32 ảnh, cùng khởi tạo, thứ tự, phép lật, thuật toán cập nhật AdamW và tốc độ học ban đầu 0,003.
4. Khi dự đoán, lấy loại rác có điểm cao nhất mỗi khung, bỏ điểm dưới 0,001 và khung không có diện tích. Xét từ điểm cao xuống, bỏ khung cùng loại có phần giao chia phần hợp trên 0,45 với khung đã giữ. Đó là *non-maximum suppression*, lọc dự đoán trùng. Giữ tối đa 100 khung, sau đó áp ngưỡng hiển thị. Khung khác loại vẫn có thể chồng nhau. Điểm 80% chưa bảo đảm đúng 8 lần trên 10.

**Thử nghiệm có kiểm soát.** Nhóm quy ước nhỏ khi diện tích khung dưới 1% ảnh, tương đương dưới 1.024 điểm ảnh vuông ở 320 × 320. Trên tập học có 1.702/2.337 ≈ 72,83% vật như vậy. Khung vuông cơ sở nhỏ nhất rộng 64 điểm ảnh, dễ quá lớn so với chúng. Chỉ thay hai tỷ lệ đầu từ 0,20 và 0,35 xuống 0,06 và 0,20. Khung vuông nhỏ nhất còn khoảng 19 điểm ảnh. Các tỷ lệ sau và mọi thiết lập học giữ nguyên. Đây là giả thuyết cần đo, vì đổi thang có thể gây thiệt cho vật lớn.

## 3. Khi nào một khung được tính đúng?

**IoU** (*Intersection over Union*) là diện tích giao chia diện tích hợp. Hai khung cùng diện tích 100, giao 70 thì hợp là 100 + 100 − 70 = 130, điểm 70/130 ≈ 0,538. Đủ mốc 0,50 và chưa đủ 0,75. Mốc 0,45 lọc trùng ở trên so hai **dự đoán**. Mốc 0,50 chấm đúng sai so dự đoán với **nhãn thật**.

Để chấm ở một ngưỡng điểm, xét khung từ điểm cao xuống trong từng ảnh. Chỉ ghép với một vật thật chưa được ghép, đúng loại, có IoU cao nhất và đạt ít nhất 0,50. Khung ghép được là đúng, khung dư là báo nhầm, vật chưa ghép là bỏ sót.

- **Precision** hỏi trong những khung máy báo, bao nhiêu đúng. Lấy số đúng chia tổng khung báo.
- **Recall** hỏi trong những vật thật, máy tìm được bao nhiêu. Lấy số đúng chia tổng vật.
- **F1** là trung bình điều hòa của hai tỷ lệ. Ở đây gộp số đếm của mọi ảnh và lớp rồi tính 2 × đúng / (2 × đúng + dư + sót). Macro-F1 phân loại lại tính F1 từng lớp ảnh rồi lấy trung bình, nên không so trực tiếp hai con số.
- **AP** (*Average Precision*) tóm tắt quan hệ giữa Precision và Recall khi lần lượt nhận thêm dự đoán theo thứ tự điểm. **mAP** (*mean Average Precision*) lấy trung bình theo các lớp có nhãn thật. [Cách chấm COCO](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) lấy 101 mốc Recall. mAP@50 yêu cầu IoU từ 0,50. mAP@50:95 lấy trung bình thêm qua 10 mốc 0,50 đến 0,95, bước 0,05. Dùng danh sách trước ngưỡng hiển thị, nên đổi thanh ngưỡng không làm mAP trong bảng đổi.

## 4. Kết quả thật và quyết định dùng mô hình

Chọn vòng có mAP@50:95 cao nhất trên **kiểm định** cho từng cấu hình. Bản gốc vòng 7 đạt 3,26%, bản khung nhỏ vòng 5 đạt 1,60%. Khóa bản gốc. Quét ngưỡng 0,01 đến 0,95 trên kiểm định của bản này, F1 cao nhất ở 0,27. Sau đó mới chấm **159 ảnh kiểm tra**. Hai dòng đầu so công bằng ở cùng ngưỡng 0,20. Dòng cuối là thiết lập mặc định của ứng dụng.

| Cấu hình | Precision | Recall | F1 | mAP@50 | mAP@50:95 | Recall vật nhỏ |
|---|---:|---:|---:|---:|---:|---:|
| Gốc, 0,20 | 16,01% | 13,77% | 14,81% | 5,52% | 2,82% | 2,72% |
| Thu khung, 0,20 | 16,19% | 12,83% | 14,32% | 4,18% | 1,95% | 5,98% |
| Gom mặc định, 0,27 | 25,23% | 10,57% | **14,89%** | 5,52% | 2,82% | 0,82% |

**Thu khung giúp đúng chỗ nào?** Ở cùng ngưỡng 0,20, số vật nhỏ được tìm đúng tăng từ 10 lên 22 trên 368. Nhưng số vật còn lại tìm đúng giảm từ 63 xuống 46. Tổng đúng giảm từ 73 xuống 68. Vì vậy chưa có cơ sở dùng phương án này thay cấu hình gốc. Một lần chạy mỗi cấu hình chưa cho biết độ dao động qua các hạt giống.

**Tự kiểm tra kết quả Gom.** 56 đúng, 166 dư, 474 sót. Precision = 56/222, Recall = 56/530, F1 = 112/(112 + 166 + 474) = 14,89%. **Chưa đạt 95%**. Chỉ nên dùng để minh họa và kiểm tra lại bằng mắt. Số trên được chấm từ dự đoán thực nghiệm. Trình duyệt có thể cho điểm hơi khác do nội suy khi thu ảnh và độ chính xác số.

**Một ca để vấn đáp.** Ảnh kiểm định 839 trong notebook có hai lọ thủy tinh và ba nắp kim loại. Lần chạy Python mặc định trả sáu khung, nhưng chỉ ba khớp, ba dư và hai vật bị bỏ sót. Nếu chỉ so tổng 6 với 5, ta bỏ qua cả lỗi vị trí lẫn nhãn sai. Đây là ảnh được chọn để minh họa, không đại diện cho tập kiểm tra.

## 5. Mở đúng bằng chứng và chạy lại

- [Cấu hình](../reports/detection/run.json), [24 dòng lịch sử](../reports/detection/history.json), [quét ngưỡng](../reports/detection/thresholds.json) và [bảng điểm](../reports/detection/metrics.json). Tệp `.pth` trong [thư mục mô hình](../models/detection/) lưu hai phần đầu ra được học của từng cấu hình. Phần trích đặc trưng giữ nguyên từ Torchvision. `gom-detector.onnx` chứa cả mạng cho trình duyệt, theo định dạng trao đổi mô hình Open Neural Network Exchange.
- Tệp dự đoán nén theo [gốc kiểm định](../reports/detection/baseline_val.jsonl.gz), [gốc kiểm tra](../reports/detection/baseline_test.jsonl.gz), [thu khung kiểm định](../reports/detection/small_val.jsonl.gz), [thu khung kiểm tra](../reports/detection/small_test.jsonl.gz). Mỗi dòng là một ảnh. Mỗi phần tử `detections` ghi chỉ số lớp từ 0, điểm, trái, trên, phải, dưới theo tỷ lệ 0–1.
- [Chuẩn bị dữ liệu](../src/detection/data.py) → [mạng và cách tính lỗi](../src/detection/model.py) → [huấn luyện](../src/detection/train.py) → [chấm điểm](../src/detection/evaluate.py) → [dùng ảnh mới](../src/detection/infer.py). Kiểm tra tệp `split.csv` và mã kiểm tra nội dung ảnh trước khi đối chiếu lần chạy mới.

Từ thư mục gốc, [Gom](../app/README.md) chạy sẵn bằng trình duyệt. Với Python, dùng môi trường của dự án rồi cài thêm các gói phát hiện. Các lệnh dưới ghi lần chạy mới vào thư mục dữ liệu cục bộ riêng.

```sh
python -m pip install -r requirements.txt -r src/detection/requirements.txt
python -m src.detection.infer app/gom-assets/samples/bottle.jpg --output gom-result.png
python -m unittest discover -s tests
python -m src.detection.download data/raw/taco
python -m src.detection.train --data data/raw/taco --out data/processed/gom-run --weights data/processed/gom-model
```

Môi trường đã đo dùng Python 3.13, PyTorch 2.16.0, Torchvision 0.29.2, pycocotools 2.0.11, ONNX 1.24.0 và ONNX Runtime 1.32.0. Tệp dữ liệu tải lại có thể thay đổi hoặc mất liên kết. Luôn đối chiếu số ảnh và nhóm trước khi so kết quả.
