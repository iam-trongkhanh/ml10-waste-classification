# ML10 — Hiểu bài toán, dữ liệu và kết quả trước khi học thuật toán

**Sắp vấn đáp cuối môn?** Đọc [file ôn vấn đáp số 14](ON_VAN_DAP_CUOI_MON_14.md) trước. File này vẫn là tài liệu nền tảng; yêu cầu mới của cô nằm ở file 6–11.


## 1. Đề tài làm gì? Dùng để làm gì?

**Phân loại rác từ ảnh chụp, kể cả khi môi trường chụp thay đổi.**

Ví dụ bạn chụp một chiếc chai nhựa trong khuôn viên trường. Ứng dụng cần nhận diện nó là nhựa, đưa ra ba loại có điểm cao nhất, gợi ý thùng tái chế nếu phù hợp và tô vùng ảnh ảnh hưởng đến dự đoán. Nếu điểm thấp, ứng dụng báo chưa chắc chắn. Người dùng vẫn cần kiểm tra độ sạch, chất nguy hại và quy định phân loại địa phương.

Có hai câu hỏi của đồ án:

1. Máy nhận diện được 9 loại rác trong ảnh bãi rác thật tốt đến đâu?
2. Nếu máy học từ ảnh vật sạch trên nền trắng, đem ra ảnh bãi rác thật thì còn nhận đúng không? Làm gì để giảm mức suy giảm?

Đây là học có giám sát (supervised learning): mỗi ảnh học đã có đáp án là loại rác. Không phải phân cụm, không phát hiện nhiều vật hay xác định vật có nguy hại. Không chỉ dựa vào màu hoặc kích thước: lon kim loại và chai nhựa có thể cùng màu nhưng khác vật liệu.

```mermaid
flowchart LR
 A["Ảnh có một vật rác chính"] --> B["Đổi kích thước, chuẩn hóa"]
 B --> C["Mô hình đã học"]
 C --> D["Loại rác, điểm dự đoán"]
 D --> E["Gợi ý thùng hoặc chưa chắc chắn"]
 C --> F["Bản đồ vùng ảnh ảnh hưởng"]
```

**Kết quả hiện có:** trên 713 ảnh chọn mô hình, mạng EfficientNet-B0 đạt điểm F1 trung bình 90,36%; mạng MobileNetV3-Large dùng cho ứng dụng đạt 89,37%. Khi đổi từ ảnh nền trắng sang ảnh bãi rác, một mô hình khác dùng cùng 5 nhãn giảm từ 92,02% xuống 54,55%. Đây là điểm trên tập chọn mô hình, chưa phải điểm kiểm tra cuối. Phần ứng dụng thực tế, 715 ảnh kiểm tra và 45 ảnh tự chụp cần hoàn tất riêng.

## 2. Dữ liệu gồm gì?

| | Bộ RealWaste | Bộ TrashNet |
|---|---|---|
| Dùng để | Bài chính 9 loại; so sánh môi trường | So sánh môi trường với 5 loại chung |
| Nguồn | [UCI, bộ 908](https://archive.ics.uci.edu/dataset/908/realwaste), Single, Iranmanesh, Raad | [Gary Thung, Mindy Yang](https://github.com/garythung/trashnet), dự án Stanford |
| Thời điểm công bố | 2023 | Dự án 2016 |
| Nơi chụp | Rác thực tế tại Wollongong, Úc | Vật đặt trên nền trắng, ánh sáng tự nhiên hoặc trong phòng |
| Số ảnh | 4.752 | 2.527 |
| Kích thước thực tế đã kiểm kê | 524 × 524 | 512 × 384 |
| Tệp tải | Bản UCI khoảng 689 MB | [dataset-resized.zip](https://huggingface.co/datasets/garythung/trashnet) khoảng 43 MB |
| Giấy phép | CC BY 4.0, ghi nguồn | Đề cương ghi MIT; giữ ghi công và kiểm tra điều khoản nguồn |
 
Năm trên là năm công bố/dự án, không phải ngày chụp từng ảnh. Bảng dữ liệu của nhóm không có ngày chụp, không thể xác định khoảng ngày thu thập chính xác. Đây không phải bài toán chuỗi thời gian. [Hướng dẫn tải](../data/README.md).

### 2.1. Nhãn là đáp án của ảnh

| Loại rác | RealWaste | TrashNet |
|---|---:|---:|
| Bìa các-tông (cardboard) | 461 | 403 |
| Thức ăn thừa (food organics) | 411 | — |
| Thủy tinh (glass) | 420 | 501 |
| Kim loại (metal) | 790 | 410 |
| Rác hỗn hợp (miscellaneous trash) | 495 | — |
| Giấy (paper) | 500 | 594 |
| Nhựa (plastic) | 921 | 482 |
| Vải (textile trash) | 318 | — |
| Lá cây, cỏ (vegetation) | 436 | — |
| Rác khác (trash) | — | 137 |
| **Tổng** | **4.752** | **2.527** |

Tổng 7.279 ảnh. Nhãn lấy từ tên thư mục chứa ảnh. Bài chính chỉ học 9 loại của RealWaste. So sánh hai môi trường chỉ dùng bìa, thủy tinh, kim loại, giấy, nhựa: 3.092 + 2.390 = 5.482 ảnh. Không gộp hai nhãn rác khác/rác hỗn hợp vì chưa biết tiêu chí gán nhãn có giống nhau không.

### 2.2. Máy thật sự nhìn thấy gì?

Máy không nhìn thấy chữ "chai nhựa" khi dự đoán. Nó nhận các số màu của ảnh.

Một điểm ảnh (pixel) màu đỏ có thể là (255,0,0); một điểm trắng là (255,255,255). Ba số lần lượt là mức đỏ, lục, lam (RGB). Mỗi kênh màu 8 bit có giá trị từ 0–255. Ảnh 224 × 224 có 224 × 224 × 3 = **150.528 số màu**. Mạng nhận mảng 3 × 224 × 224 sau chuẩn hóa. Nhãn đúng của ảnh là một trong 9 loại; tên thư mục chỉ dùng để lấy đáp án, không đưa tên vào mô hình.

Bảng quản lý ảnh (manifest) là mục lục, không phải bảng đặc trưng đưa cho mô hình. Ví dụ một dòng thật: `Cardboard_1.jpg`, nguồn RealWaste, nhãn bìa các-tông, 524 × 524, màu RGB, nhóm G000001, tập huấn luyện. [Bảng gốc](../reports/realwaste/manifest.csv).

| Cột tiếng Việt | Tên trong bảng | Công dụng |
|---|---|---|
| Nguồn ảnh | domain | Biết ảnh từ bộ nào |
| Đường dẫn | path | Mở đúng ảnh |
| Loại rác đúng | label | Đáp án dùng để học/chấm |
| Chiều rộng, chiều cao | width, height | Kiểm tra kích thước |
| Chế độ màu | mode | Kiểm tra kênh ảnh |
| Mã băm nội dung | sha256 | Tìm tệp giống hệt |
| Mã tóm tắt hình ảnh | phash | Tìm ảnh gần giống |
| Nhóm ảnh gần trùng | dup_group | Không tách nhóm sang nhiều tập |
| Tập dữ liệu | split | Biết ảnh dùng học, chọn mô hình hay kiểm tra |

Không dùng mã băm, đường dẫn, kích thước hoặc nguồn ảnh làm đầu vào dự đoán. [Từ điển đầy đủ](TU_DIEN_DU_LIEU.md).

## 3. Khám phá dữ liệu (EDA): phát hiện vấn đề trước khi học

Xem trực tiếp hình và kết quả đã chạy ở [sổ tay khám phá dữ liệu](../notebooks/01_week2_pipeline.ipynb).

| Kiểm tra | Kết quả thật | Quyết định |
|---|---|---|
| Ảnh đọc được, nhãn lạ | 7.279 ảnh đọc được; 0 ảnh lỗi, 0 nhãn lạ | Không cần loại ảnh hỏng hoặc điền số màu thiếu |
| Số ảnh mỗi loại | Nhựa 921, vải 318 (chênh 2,90 lần) | Tăng trọng số lỗi lớp ít ảnh; chấm F1 trung bình theo lớp |
| Kích thước | Hai nguồn khác kích thước | Đưa về cùng kích thước; không dùng kích thước để đoán nhãn |
| Xem ảnh mẫu | 10 ảnh mỗi loại ở mỗi nguồn: tổng 150 ảnh | Nhận ra ảnh bãi rác có nhiều nền, vật nhàu, lẫn tạp chất; kiểm tra khả năng đổi môi trường |
| Độ sáng | Trung bình RealWaste 0,614; TrashNet 0,646 | Cân nhắc tăng cường màu/ánh sáng; độ sáng không đủ để tách loại |
| Ảnh sáng tối bất thường | 38 RealWaste, 47 TrashNet trong 4.211 ảnh khảo sát | Giữ vì vẫn đọc được, có thể là điều kiện thật |
| Trùng tệp | 3 tệp dư giống hệt, có nhãn mâu thuẫn trong TrashNet | Giữ cùng nhóm, không tự sửa nhãn |
| Ảnh gần giống | 127 cặp nghi gần trùng, 7.162 nhóm trên 7.279 ảnh | Chia theo nhóm, không để ảnh gần giống ở cả tập học và tập chấm |
| Đặc trưng sâu | 800 ảnh khảo sát, 89,30% lượt láng giềng cùng nguồn, 65,68% cùng nhãn | Có dấu hiệu thông tin môi trường; đo chéo miền để kiểm chứng |

Độ sáng và màu được đo từ ảnh nhỏ 64 × 64, chia 255 thành 0–1. Độ sáng trung bình là mức sáng chung; độ bão hòa là mức đậm màu. Tương quan Pearson mô tả hai số cùng biến thiên; âm nghĩa có xu hướng ngược chiều, không chứng minh nguyên nhân. Ảnh cực sáng/tối đánh dấu bằng khoảng tứ phân vị: lấy Q3 − Q1, mở rộng hai phía 1,5 lần; không tự coi đó là ảnh sai.

Mã băm nội dung (SHA-256) giống nhau khi tệp giống từng byte. Mã tóm tắt hình ảnh (pHash) mô tả bố cục sáng tối 64 bit; so số bit khác nhau, ngưỡng ≤6 để tìm cặp nghi gần giống. Nó không chứng minh hai ảnh là cùng một vật. Nếu ảnh A gần B, B gần C thì gom cùng nhóm để tránh rò rỉ thông tin.

Biểu diễn sâu dùng MobileNetV3-Small đã học trước để tạo 576 số mỗi ảnh; giảm xuống hai tọa độ bằng t-SNE và UMAP để vẽ. Lấy 80 ảnh mỗi tổ hợp 2 nguồn × 5 loại trên phần giao hai tập học. Hai trục không phải màu/độ sáng; hình chỉ gợi ý, không chứng minh nguyên nhân. Tỷ lệ hàng xóm cùng nguồn có mốc ngẫu nhiên khác cùng nhãn (50% so với 20%), không lấy hiệu hai số để kết luận.

Nguồn: [kiểm kê](../reports/audit.json), [thống kê màu](../reports/week2/eda_summary.csv), [nhóm gần trùng](../reports/week2/week2_summary.json), [tọa độ biểu diễn](../notebooks/eda_projection.csv).

## 4. Tiền xử lý: ảnh đi từ tệp đến đầu vào của máy thế nào?

### 4.1. Chia tập trước

| Tập | RealWaste | TrashNet | Tổng |
|---|---:|---:|---:|
| Huấn luyện (train): cho máy học | 3.324 | 1.773 | 5.097 |
| Chọn mô hình (validation/val): chọn cách học, ngưỡng | 713 | 381 | 1.094 |
| Kiểm tra cuối (test): chỉ chấm sau khi chốt | 715 | 373 | 1.088 |

Tỷ lệ xấp xỉ 70/15/15. Chia giữ tỷ lệ nguồn/loại và giữ nguyên nhóm gần trùng. Bản mốc 2 có 5.104/1.087/1.088; bản chính giữ nguyên tập kiểm tra, cân đối lại phần còn lại. Đã kiểm tra trực tiếp bảng bản chính: 7.279 dòng, 0 nhóm nằm nhiều tập. Không dùng điểm ở tập kiểm tra để chọn mô hình.

### 4.2. Làm gì với từng ảnh?

| Bước | Tại sao? |
|---|---|
| Đọc ảnh và chuyển về ba kênh màu | Thống nhất dạng dữ liệu |
| Đổi kích thước | Mạng dùng 224 × 224; đặc trưng thủ công dùng 128 × 128 |
| Đưa màu từ 0–255 về 0–1 | Chia từng số cho 255 |
| Chuẩn hóa màu theo ImageNet | Dùng trung bình (0,485; 0,456; 0,406), độ lệch chuẩn (0,229; 0,224; 0,225) từ mạng học trước. Ví dụ kênh đỏ 128 → (128/255 − 0,485)/0,229 ≈ 0,074 |
| Tăng cường dữ liệu (augmentation) | Chỉ với ảnh học: cắt ngẫu nhiên (70–100% diện tích), lật ngang, xoay tối đa 12°, đổi màu/độ sáng. Giúp học vật ở nhiều tình huống |
| Trọng số hàm mất mát | Tăng mức phạt khi sai lớp ít ảnh. Công thức 3.324/(9 × số ảnh lớp). Nhựa 652 ảnh → 0,566; vải 224 ảnh → 1,649 |

Không tăng cường trước khi chia: ảnh gốc có thể vào tập học, bản xoay của nó vào tập chấm, khiến máy học thuộc và điểm cao giả. Khi chọn mô hình và kiểm tra chỉ đổi kích thước, chuẩn hóa, không biến đổi ngẫu nhiên. Có hàm lưu ảnh nhỏ trong sổ tay mốc 2; chưa khẳng định tất cả ảnh nhỏ đã được lưu vào kho. [Mã biến đổi](../src/week3/transfer.py).

## 5. Đặc trưng (features): máy dựa vào dấu hiệu nào để phân biệt rác?

Có hai cách. Cách thủ công: ta tự quyết định nên đo màu, cạnh, kết cấu. Cách học sâu: mạng tự học các dấu hiệu hữu ích. Ví dụ chai trong suốt và lon có thể cùng phản sáng; một dấu hiệu đơn lẻ không đủ.

| Đặc trưng | Bản chất | Số giá trị trên mỗi ảnh |
|---|---|---:|
| Phân bố màu (HSV histogram) | Đếm tỷ lệ điểm ảnh theo nhóm màu sắc, độ đậm, độ sáng; 8 × 8 × 8 ô. Ví dụ ảnh có nhiều điểm xanh sẽ có các ô xanh lớn | 512 |
| Hướng đường cạnh (HOG) | Đo hướng thay đổi sáng tối của điểm ảnh. Chia vùng 16 × 16, 9 hướng cạnh; ghép khối 2 × 2. Giúp mô tả viền, hình dáng | 1.764 |
| Kết cấu cục bộ (LBP) | So điểm giữa với 8 điểm quanh nó; mô tả bề mặt trơn, nhăn, thô. Chia ảnh thành 4 phần, mỗi phần đếm 10 kiểu | 40 |
| Cả ba | Nối các dãy số trên | 2.316 |
| Biểu diễn sâu (embedding) MobileNetV3-Large | Mạng đã học trên ImageNet tự trích các dấu hiệu; lấy đầu ra trước phần phân loại | 960 |
| Biểu diễn sâu EfficientNet-B0 | Tương tự, kiến trúc khác | 1.280 |

Ảnh thủ công thu về 128 × 128 trước khi tính. Hướng cạnh: ảnh có biên trắng–đen rõ tạo độ thay đổi lớn; kết cấu: điểm xung quanh sáng/tối so với điểm giữa tạo mẫu. Histogram là bảng đếm theo nhóm. Mạng sâu dùng ảnh 224 × 224. Không phải 10 cột tài chính như đồ án Khai phá dữ liệu. [Mã trích đặc trưng](../src/week3/classical.py).

Thử bỏ/thêm từng loại đặc trưng (ablation) để xem đóng góp trên cùng tập chọn mô hình:

| Đặc trưng dùng với SVM | F1 trung bình theo lớp |
|---|---:|
| Chỉ màu | 70,21% |
| Chỉ hướng cạnh | 54,32% |
| Chỉ kết cấu | 51,06% |
| Màu + kết cấu | 76,47% |
| Màu + cạnh + kết cấu (mốc so sánh) | 73,32% |

Thêm nhiều đặc trưng không chắc tốt hơn. Màu+kết cấu đạt cao hơn cả ba trong lần thử này. Thời gian trích theo bảng lần chạy: cả ba 9,29 ms/ảnh; biểu diễn MobileNetV3 5,94 ms/ảnh; EfficientNet 6,88 ms/ảnh. Khác cách thực thi/phần cứng nên không coi đây là tốc độ cố định. [Các lần thử](../reports/realwaste/trials.csv).

## 6. Mô hình học như thế nào?

**Mốc so sánh (baseline): máy véc-tơ hỗ trợ (SVM).** Mỗi ảnh thành 2.316 số. Máy tìm ranh giới phân loại sao cho khoảng cách tới các điểm sát ranh giới lớn; dùng hàm nhân RBF để có ranh giới cong, không chỉ một đường thẳng. Tham số C cân bằng phạt sai và độ rộng ranh giới. Chuẩn hóa đặc trưng học trên tập huấn luyện, thử C=1,10.

**Mô hình thứ nhất: biểu diễn sâu + hồi quy logistic.** Mạng đã học trước giữ nguyên, biến ảnh thành 960 hoặc 1.280 số. Bộ phân loại học trọng số của từng dấu hiệu cho mỗi loại, chuyển điểm thành xác suất tương đối. Tên là hồi quy nhưng dùng để phân loại. Thử C=0,01; 0,1; 1; 10.

**Mô hình thứ hai và ba: tinh chỉnh MobileNetV3-Large và EfficientNet-B0.** Mạng tích chập (CNN) dùng bộ lọc nhỏ trượt qua ảnh để phát hiện cạnh/kết cấu; qua nhiều tầng ghép thành dấu hiệu phức tạp. Học chuyển giao nghĩa là tận dụng kiến thức đã học trên ImageNet thay vì học từ đầu với 3.324 ảnh rác.

- Giai đoạn 1: giữ nguyên phần trích đặc trưng (backbone), học phần phân loại 9 loại tối đa 3 lượt qua dữ liệu. Lý do: đầu ra mới chưa biết gì, thay đổi cả mạng ngay có thể phá kiến thức cũ.
- Giai đoạn 2: mở 6 khối cuối MobileNet hoặc 3 khối EfficientNet, học tối đa 6 hoặc 5 lượt. Tốc độ học phần trích đặc trưng 0,0001, phần phân loại 0,0003; giai đoạn 1 là 0,001. Mỗi nhóm cập nhật 32 ảnh. Dừng sớm nếu điểm tập chọn mô hình không tăng đủ trong 2 lượt, giữ trọng số tốt nhất.
- Hàm mất mát (loss) phạt điểm thấp cho nhãn đúng, có trọng số lớp. Lan truyền ngược tính hướng thay đổi tham số; bộ tối ưu AdamW cập nhật tham số. Ví dụ máy cho ảnh nhựa điểm 0,1, ảnh kim loại 0,8, trong lúc học đáp án là nhựa thì mức phạt lớn, máy điều chỉnh để tăng điểm nhựa. Không biết đáp án lúc dự đoán.

Nguồn: [cấu hình MobileNet](../reports/demo/mobilenetv3_seed0_summary.json), [EfficientNet](../reports/realwaste/efficientnet_b0_seed0_summary.json), [mã huấn luyện](../src/week3/transfer.py). Các lần thử SVM/hồi quy có 22 cấu hình đã ghi; hai lần tinh chỉnh chính dùng cấu hình khác nhau, chưa đủ chứng minh đã dò có hệ thống mọi tốc độ học, mức tăng cường và số khối mở.

## 7. Chấm điểm và kết quả thật

Ví dụ trong 140 ảnh nhựa thật, MobileNet nhận đúng 119. Máy gọi tổng cộng 134 ảnh là nhựa.

| Chỉ số | Cách tính | Trả lời câu hỏi |
|---|---|---|
| Tỷ lệ đúng trong số máy gọi là nhựa (precision) | 119/134 = 88,81% | Máy gọi nhựa thì đúng bao nhiêu? |
| Tỷ lệ tìm được ảnh nhựa thật (recall) | 119/140 = 85% | Có bỏ sót nhựa không? |
| F1 của nhựa | 2 × 119/(134+140) = 86,86% | Cân bằng hai tỷ lệ trên |
| F1 trung bình theo lớp (Macro-F1) | Cộng F1 của 9 lớp rồi chia 9 | Mỗi loại có tầm quan trọng ngang nhau |
| Tỷ lệ đúng toàn bộ (accuracy) | 633/713 = 88,78% | Trong tất cả ảnh có bao nhiêu ảnh đúng? |

Vì lớp vải ít hơn nhựa, chỉ dùng tỷ lệ đúng toàn bộ có thể che việc đoán sai lớp hiếm. Ma trận nhầm lẫn là bảng hàng = loại thật, cột = loại dự đoán; đường chéo là đúng, ngoài đường chéo là nhầm.

| Cách học trên cùng 713 ảnh chọn mô hình | F1 trung bình | Tỷ lệ đúng |
|---|---:|---:|
| SVM cả ba đặc trưng | 73,32% | 73,49% |
| MobileNetV3 + hồi quy logistic | 85,96% | 85,69% |
| MobileNetV3-Large tinh chỉnh | 89,37% | 88,78% |
| EfficientNet-B0 tinh chỉnh | 90,36% | 90,04% |

EfficientNet cao nhất lần chạy này (642/713 đúng). Khoảng tin cậy 95% bằng lấy mẫu lại theo nhóm ảnh, 2.000 lần: EfficientNet [88,08%;92,38%], MobileNet [87,05%;91,58%]; khoảng chênh lệch cặp có chứa 0. Không kết luận EfficientNet chắc chắn tốt hơn. Ứng dụng chọn MobileNet vì có số đo CPU, bản đồ vùng chú ý, ngưỡng và phân tích lỗi. Hai mô hình đều đạt mức kỳ vọng 85% trên tập chọn mô hình, chưa chứng minh đạt trên tập kiểm tra. [11 cấu hình](../reports/realwaste/validation.csv).

## 8. Đổi môi trường chụp thì sao? Đây là câu hỏi quan trọng nhất

Giữ 5 loại chung, dùng cùng bộ trích 960 đặc trưng MobileNetV3-Large đóng băng và hồi quy logistic (C=0,1). Chỉ thay nguồn ảnh học; không lấy mạng 9 lớp đã học RealWaste để giả vờ chưa gặp RealWaste.

| Học ở | Chấm ở | Số ảnh chấm | F1 trung bình |
|---|---|---:|---:|
| TrashNet | TrashNet | 360 | 92,02% |
| TrashNet | RealWaste | 462 | 54,55% |
| RealWaste | RealWaste | 462 | 88,24% |
| RealWaste | TrashNet | 360 | 53,68% |

Giảm 37,47 và 34,56 điểm phần trăm khi đổi nguồn. **Dịch chuyển miền (domain shift)** nghĩa là môi trường sinh ra ảnh thay đổi dù loại vật cần nhận diện vẫn giống nhau. Ví dụ học chai sạch trên nền trắng rồi gặp chai móp, bẩn, nằm trên nền rác. Máy có thể học cả dấu hiệu của nền. Chưa chứng minh toàn bộ mức giảm do nền; còn độ bẩn, góc chụp, tỷ lệ lớp.

| Cách giảm sụt giảm | Nền trắng → bãi rác | Bãi rác → nền trắng |
|---|---:|---:|
| Chỉ học nguồn | 54,55% | 53,68% |
| Thêm ảnh nguồn biến đổi mạnh | 49,47% | 55,64% |
| Thêm khoảng 10% ảnh học có nhãn ở nơi đích | 76,65% (215 ảnh) | 76,66% (168 ảnh) |

Thêm ảnh thật từ nơi sử dụng cải thiện cả hai chiều; tăng cường mạnh không luôn tốt. Không dùng ảnh chọn mô hình làm ảnh học. [Bảng đủ 8 cấu hình](../reports/demo/cross_domain.csv).

## 9. Ứng dụng, lỗi và kết luận

Điểm đầu ra chuyển qua softmax (chuẩn hóa thành 9 số dương tổng bằng 1). Ba loại điểm cao nhất được hiển thị. Điểm 90% không mặc nhiên là xác suất đúng 90% ngoài thực tế. Ngưỡng 55% chọn trên tập chọn mô hình: 686/713 ảnh được trả lời, 622 trong đó đúng (90,67%); 27 ảnh cảnh báo. Tỷ lệ đúng toàn bộ vẫn 88,78%, không thay bằng 90,67%.

Bản đồ vùng ảnh ảnh hưởng (Grad-CAM) lấy độ nhạy điểm của lớp theo các bản đồ đặc trưng cuối, cộng có trọng số, giữ phần dương rồi phóng to. Vùng đỏ cho biết nơi góp phần vào dự đoán, không phải ranh giới vật thể hoặc bằng chứng nguyên nhân. Ví dụ ảnh bìa bị gọi là kim loại, vùng nóng ở vành cốc hoặc mã vạch; có thể hình trụ/bề mặt in làm máy nhầm.

[30 ảnh sai và vùng chú ý](../reports/demo/error_review_30.html) (mở bằng trình duyệt), [bảng ghi nhận](../reports/demo/error_review_30.csv): 6 hình dạng giống, 6 bao bì che chất liệu, 5 nhiều vật, 4 nhãn khó phân biệt, 4 trong suốt/phản sáng, 5 bẩn/biến dạng. Đây là 30 lỗi được chọn ưu tiên điểm cao trong 80 lỗi, không phải mẫu ngẫu nhiên.

Trọng số MobileNet ghi nhận 16,27 MiB. Trên CPU Apple M2 Pro, 30 ảnh, 4 luồng: trung vị 12,2 ms, 95% số lần khoảng 20,3 ms trở xuống, gồm tạo bản đồ và mã hóa ảnh, không tính tải ảnh/giao diện. [Thẻ mô hình](../models/README.md).

**Chưa hoàn thành:** kho này chưa có trọng số và mã ứng dụng chạy được (ghi là lưu riêng); chưa chấm 715 ảnh kiểm tra RealWaste; chưa có 45 ảnh tự chụp quanh trường. Không tự tạo điểm kiểm tra hoặc ảnh tự chụp giả. Báo cáo giữa kỳ và 5 slide hiện có không phải báo cáo cuối 15–25 trang và 10–15 slide. Xem [đối chiếu đề cương](DOI_CHIEU_DE_CUONG_4.md) và [kế hoạch hoàn tất](HOAN_TAT_CONG_VIEC_5.md).

## 10. Ba câu cô có thể hỏi ngay

**Vì sao đóng băng phần trích đặc trưng trước?** Vì nó đã học dấu hiệu ảnh; phần phân loại mới cần học 9 nhãn trước khi mở một phần mạng để thích nghi với rác thật.

**Tăng cường trước khi chia có sao không?** Có. Ảnh gốc và bản xoay có thể sang hai tập khác nhau; máy đã thấy nội dung tương tự khi học, điểm chấm bị thổi phồng.

**Bản đồ vùng chú ý của ảnh sai nói gì?** Chỉ ra vùng góp phần làm điểm lớp dự đoán cao. Ví dụ máy chú ý vành sáng của cốc giấy và gọi kim loại; đó là giả thuyết về dấu hiệu gây nhầm, không khẳng định máy hiểu vật liệu.

**Nhớ một câu:** Dùng ảnh rác đã gắn nhãn để học phân loại; dùng ảnh từ môi trường khác để kiểm tra máy có học đúng dấu hiệu vật liệu hay chỉ nhớ điều kiện chụp.
