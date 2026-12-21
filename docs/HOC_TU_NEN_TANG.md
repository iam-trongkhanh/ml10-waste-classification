# Học ML10 từ nền tảng — giáo trình tự học của nhóm

Tài liệu dành cho người chưa học lập trình xử lý ảnh, chưa biết tensor, PyTorch hay mạng nơ-ron. Các ví dụ số tự đặt trong tài liệu chỉ để hiểu cơ chế, không phải kết quả thực nghiệm. Xem [kế hoạch](KE_HOACH.md) và [từ điển dữ liệu](TU_DIEN_DU_LIEU.md) để đối chiếu yêu cầu.

**Cách học:** Với mỗi thuật ngữ, hãy tự trả lời: Nó là gì? Vì sao cần nó? Nó nhận gì, làm gì và trả về gì? Trong ML10 nó được dùng ở đâu? Thử ví dụ nhỏ trước khi chạy mô hình thật.

## 1. Tuần 1 — Hiểu mình thực sự đang làm gì

### 1.1. Bài toán bắt đầu từ một bức ảnh

Giả sử có một lon nước. Con người nhìn vào hình dạng, bề mặt, màu sắc và kinh nghiệm trước đó để nhận ra đó là lon kim loại. Máy tính không có sẵn kinh nghiệm như vậy. Nó nhận một tập hợp các con số mô tả ảnh. Ta cần xây dựng một chương trình có khả năng học từ nhiều ảnh đã biết đáp án và dự đoán loại vật liệu của ảnh chưa biết đáp án.

Ví dụ: đưa ảnh chai nhựa vào chương trình, nhận dự đoán plastic (nhựa). Nếu đưa ảnh lon bị móp, dính bùn, nền đầy rác, chương trình có còn đoán đúng không? Đây chính là câu hỏi nghiên cứu quan trọng của ML10.

- **Classification (phân loại):** đầu vào là một ảnh, đầu ra là loại của ảnh. ML10 giả định ảnh có một vật chính.
- **Object detection (phát hiện vật thể):** tìm nhiều vật trong ảnh, đồng thời chỉ ra vị trí và loại của từng vật. Ví dụ vẽ khung quanh 3 chai và 2 lon. Đây không phải nhiệm vụ chính của ML10.
- **Class (lớp):** một loại cần phân biệt, ví dụ plastic, metal, glass. Không phải lớp học trên trường.
- **Sample (mẫu):** một đơn vị dữ liệu, ở đây thường là một file ảnh.
- **Label (nhãn):** đáp án đã được cung cấp cho mẫu, ví dụ plastic.
- **Prediction (dự đoán):** đáp án máy đưa ra, có thể đúng hoặc sai.

### 1.2. Machine Learning (học máy) khác lập trình thông thường như thế nào?

Với chương trình viết luật thủ công, ta có thể quy định: nếu hình có màu bạc thì đoán kim loại. Nhưng giấy bạc, nhựa sơn bạc cũng có màu này; lon kim loại có thể màu đỏ. Viết đủ mọi luật rất khó.

Học máy (Machine Learning, ML) là cách xây dựng mô hình bằng dữ liệu: lập trình viên thiết kế cách học, đưa ví dụ có nhãn vào, thuật toán điều chỉnh các tham số để giảm sai số. Không phải máy tự có ý thức hoặc hiểu rác giống con người.

**Model (mô hình)** là một hệ thống tính toán nhận đầu vào và tạo đầu ra. Hãy hình dung một công thức có nhiều núm điều chỉnh. Ban đầu các núm chưa phù hợp. Quá trình học điều chỉnh chúng để công thức cho kết quả tốt hơn. Các núm ấy chính là các tham số có thể học của mô hình.

- Training (huấn luyện): dùng ảnh và nhãn để học các tham số.
- Inference (suy luận): dùng mô hình đã học để dự đoán ảnh mới, không cập nhật tham số.
- Supervised learning (học có giám sát): học từ ví dụ có đáp án, như ảnh kèm loại rác. ML10 thuộc nhóm này.
- Deep learning (học sâu): một nhóm phương pháp học máy dùng mạng nơ-ron nhiều tầng. CNN và các mô hình chuyển giao ở tuần 3 thuộc nhóm này; SVM và Logistic Regression là những mô hình học máy khác.

Ví dụ một bài học nhận diện 100 chai nhựa và 100 lon kim loại: 200 ảnh là dữ liệu học có nhãn. Sau khi học, đưa một ảnh mới chưa có đáp án cho chương trình. Chỉ khi kiểm tra với đáp án thật ta mới biết nó dự đoán đúng hay sai.

## 2. Tuần 1 — Từ một file JPG đến dữ liệu mà mô hình hiểu được

### 2.1. Máy tính lưu ảnh dưới dạng gì? Bit, byte, file và giải mã

Mở một file JPG trên điện thoại, ta thấy bức ảnh. Nhưng thiết bị thực chất lưu dữ liệu số.

- **Bit:** đơn vị thông tin có hai giá trị 0 hoặc 1.
- **Byte:** một nhóm 8 bit; một byte có thể biểu diễn 256 giá trị nguyên từ 0 đến 255.
- **File:** một chuỗi byte được lưu trữ theo một định dạng nhất định.
- **JPG/JPEG:** định dạng lưu ảnh có nén; các byte trong file không đơn giản là danh sách màu từng điểm ảnh. JPEG thông thường nén mất mát, tức có thể bỏ bớt thông tin để giảm dung lượng.

Giải mã (decode) là quá trình đọc cấu trúc file JPG và khôi phục lưới điểm ảnh. Đừng nhầm giải mã với nhận diện vật thể. Giải mã giúp máy lấy được màu các điểm ảnh; chưa cho biết bức ảnh chứa nhựa hay kim loại.

### 2.2. Pixel là gì?

Hãy tưởng tượng ảnh là bức tranh ghép từ rất nhiều ô vuông nhỏ. Mỗi ô là một **pixel (picture element, điểm ảnh)**. Ghép các ô đúng vị trí, mắt ta nhìn thấy hình.

Ảnh rộng 4 pixel, cao 3 pixel có 12 pixel:

```text
[ ô 1 ] [ ô 2 ] [ ô 3 ] [ ô 4 ]
[ ô 5 ] [ ô 6 ] [ ô 7 ] [ ô 8 ]
[ ô 9 ] [ ô10 ] [ ô11 ] [ ô12 ]
```

Ảnh xám có thể biểu diễn mỗi pixel bằng một số độ sáng từ 0 đến 255: 0 là đen, 255 là trắng, 128 là xám trung bình. Ảnh màu thường cần nhiều số cho mỗi pixel.

### 2.3. RGB và channel (kênh màu) là gì?

Màn hình có thể tạo ra nhiều màu bằng cách phối hợp ánh sáng đỏ (Red), xanh lá (Green) và xanh dương (Blue). RGB là cách biểu diễn màu bằng ba thành phần đó. Với ảnh RGB 8-bit thông thường, mỗi thành phần nằm trong khoảng 0–255.

| RGB | Màu |
|---|---|
| (255, 0, 0) | Đỏ |
| (0, 255, 0) | Xanh lá |
| (0, 0, 255) | Xanh dương |
| (0, 0, 0) | Đen |
| (255, 255, 255) | Trắng |
| (128, 128, 128) | Xám |
| (255, 255, 0) | Vàng |

**Channel (kênh)** là tập hợp giá trị của một thành phần trên toàn ảnh. Có thể tưởng tượng ảnh RGB được tạo từ ba tấm lưới: tấm thứ nhất chỉ chứa các số Red, tấm thứ hai Green, tấm thứ ba Blue. Mỗi vị trí trên ba tấm tương ứng với cùng một pixel.

Ảnh có kích thước 224×224 chứa 50.176 pixel. Mỗi pixel có 3 số, nên toàn ảnh có 150.528 giá trị màu. Đây là số phần tử, không phải dung lượng file JPG. File nén thường nhỏ hơn lưới ảnh chưa nén.

### 2.4. Python, thư viện và Pillow là gì?

**Python** là ngôn ngữ để viết chỉ dẫn cho máy. Nếu tự lập trình từ đầu cách đọc JPEG thì phải hiểu cấu trúc file, nén, giải mã màu... rất tốn công.

**Library (thư viện)** là tập hợp mã đã được viết để người khác tái sử dụng. Giống như mượn một bộ dụng cụ đã chế tạo sẵn thay vì tự làm từng dụng cụ.

**Pillow** là thư viện Python để mở, giải mã và xử lý ảnh. Nó có thể đọc JPG/PNG, xem kích thước, chuyển chế độ màu, thay đổi kích thước và lưu ảnh. Pillow được cài bằng tên gói `Pillow`, nhưng trong Python thường nhập qua `PIL` do lịch sử của thư viện.

```python
from PIL import Image
img = Image.open("chai.jpg")
img = img.convert("RGB")
print(img.size)
print(img.getpixel((0, 0)))
```

Giải thích từng dòng: dòng 1 lấy công cụ Image từ thư viện; dòng 2 mở file (Pillow có thể trì hoãn việc đọc toàn bộ pixel cho tới lúc cần); dòng 3 chuyển về ba kênh RGB; dòng 4 in kích thước theo thứ tự chiều rộng, chiều cao; dòng 5 lấy ba giá trị màu của pixel tại cột 0, hàng 0 (góc trên trái). Pillow không phải mô hình AI, không tự đoán loại rác.

### 2.5. Array, vector, matrix và tensor — học từ một số duy nhất

Máy cần sắp xếp nhiều con số để tính toán có quy tắc. Hãy tưởng tượng các dạng sau:

| Tên | Ví dụ | Shape (hình dạng) |
|---|---|---|
| Scalar (vô hướng) | 7 | () |
| Vector (dãy số một chiều) | [10, 20, 30] | (3,) |
| Matrix (ma trận hai chiều) | [[1, 2, 3], [4, 5, 6]] | (2, 3) |
| Tensor ảnh màu (ba chiều) | 3 ma trận màu, mỗi ma trận 2 hàng × 3 cột | (3, 2, 3) |
| Tensor lô ảnh (bốn chiều) | 4 ảnh như trên | (4, 3, 2, 3) |

Trong ngữ cảnh học máy, có thể hiểu **tensor** là một cấu trúc chứa các số theo một hoặc nhiều trục, có hỗ trợ các phép tính cần thiết để học máy. Một số đơn lẻ cũng có thể được xem là tensor 0 chiều. Vector là tensor 1 chiều, ma trận là tensor 2 chiều. **Array (mảng)** là cách gọi tổng quát cho cấu trúc lưu nhiều phần tử; NumPy array và PyTorch tensor là hai kiểu dữ liệu cụ thể, có khả năng và cách quản lý khác nhau.

**Dimension (chiều/trục)** ở đây là số hướng lập chỉ mục, không phải số chiều không gian thực. **Shape** cho biết mỗi trục có bao nhiêu phần tử. Ví dụ ma trận có 2 hàng và 3 cột thì shape (2,3), có 6 phần tử.

Ví dụ một ảnh 2×2 màu:

```text
Vị trí ảnh:        Kênh R:       Kênh G:       Kênh B:
Đỏ     Xanh lá     255   0       0   255       0     0
Xanh   Trắng         0 255       0   255     255   255
```

Ba ma trận, mỗi ma trận 2×2, ghép thành tensor shape (3,2,2) với 12 số. Đây chính là ảnh được biểu diễn bằng tensor, không có phép màu nào biến ảnh thành tri thức.

**Dtype (kiểu dữ liệu):** mô tả cách lưu mỗi phần tử, ví dụ uint8 lưu số nguyên không âm 0–255; float32 lưu số thực xấp xỉ, phù hợp các phép tính của mạng. Một tensor ảnh trong PyTorch thường dùng float32 sau tiền xử lý, vì mô hình cần nhân, cộng, tính đạo hàm với các giá trị thập phân.

### 2.6. NumPy, PyTorch và torchvision đóng vai trò gì?

- **NumPy:** thư viện Python để làm việc với mảng số và phép toán trên mảng.
- **PyTorch:** thư viện tính toán tensor và xây dựng/huấn luyện mô hình học máy; có khả năng tự tính đạo hàm (autograd) để cập nhật tham số mô hình.
- **torchvision:** bộ công cụ thị giác máy tính trong hệ sinh thái PyTorch, có phép biến đổi ảnh và các kiến trúc/mô hình ảnh.
- **Pillow:** chuyên đọc và xử lý file ảnh, như đã giải thích.

Phân công dễ nhớ: Pillow đọc ảnh; tensor biểu diễn ảnh bằng số; torchvision chuẩn bị dữ liệu; PyTorch thực hiện phép tính và huấn luyện. Không phải tất cả các công cụ đều bắt buộc trong mọi hệ thống, nhưng đây là cách hiểu phù hợp pipeline ML10.

### 2.7. Tại sao có H×W×C và C×H×W? Batch là gì?

H = height (số hàng pixel), W = width (số cột pixel), C = channels (số kênh). Khi dùng NumPy với ảnh RGB, ta thường có thứ tự H×W×C. PyTorch với mô hình CNN thường dùng C×H×W cho một ảnh.

Ví dụ cùng một ảnh cao 2, rộng 3, ba kênh: cách lưu HWC có shape (2,3,3), cách lưu CHW có shape (3,2,3). Chỉ đổi cách sắp xếp và truy cập số, không đổi nội dung ảnh.

**Batch (lô)** là nhóm ảnh được đưa vào mô hình cùng lúc. N hoặc B là số ảnh trong lô. Nếu mỗi ảnh có shape (3,224,224), một lô 16 ảnh có shape (16,3,224,224) và chứa 16×3×224×224 = 2.408.448 giá trị đầu vào. Nhờ xử lý theo lô, phần cứng có thể tính toán hiệu quả hơn. Batch quá lớn có thể hết bộ nhớ; batch size không phải số ảnh toàn dataset.

### 2.8. Tiền xử lý: resize, chuyển tensor, scale và normalize

Ảnh gốc có nhiều kích thước, định dạng khác nhau. **Preprocessing (tiền xử lý)** là biến đổi dữ liệu sang dạng phù hợp trước khi đưa vào mô hình.

1. Decode và convert RGB: đọc file, thống nhất 3 kênh.
2. Resize: đổi kích thước ảnh. Ví dụ 524×524 xuống 224×224. Mô hình thường cần ảnh có kích thước tương thích để ghép batch; thay đổi kích thước có thể mất chi tiết hoặc làm méo nếu không giữ tỷ lệ. Chọn quy trình resize/crop phù hợp.
3. To tensor: chuyển ảnh thành kiểu tensor và trật tự trục phù hợp. Với ảnh Pillow RGB 8-bit, ToTensor thường chuyển HWC thành CHW, đồng thời đổi số nguyên 0–255 thành số thực 0–1.
4. Normalize (chuẩn hóa): biến đổi từng giá trị theo trung bình (mean) và độ lệch chuẩn (std). Đây là bước khác với chia 255.

Ví dụ pixel 128: chia 255 được khoảng 0,502. Nếu kênh có mean 0,5 và std 0,25, normalize cho (0,502 − 0,5)/0,25 ≈ 0,008. Số âm sau normalize không có nghĩa là ảnh bị lỗi: nó biểu thị mức thấp hơn trung bình tham chiếu.

Với model tiền huấn luyện, cần dùng thông số và quy trình tương thích bộ trọng số, không tự chọn số tùy ý. Nếu tính thống kê từ dataset của nhóm, chỉ dùng train. Khi dự đoán ảnh mới, áp dụng tiền xử lý tương thích lúc đánh giá/huấn luyện; không áp dụng biến đổi ngẫu nhiên dành riêng cho train.

### 2.9. Bài thực hành: tự tạo ảnh 2×2, không cần tải dữ liệu

Chạy trong môi trường Python/Colab có Pillow, NumPy, PyTorch. torchvision chưa cần cho bài này.

```python
from PIL import Image
import numpy as np
import torch

img = Image.new("RGB", (2, 2))
img.putdata([(255, 0, 0), (0, 255, 0),
             (0, 0, 255), (255, 255, 255)])

a = np.array(img)
print("HWC:", a.shape)
print(a)

t = torch.from_numpy(a).permute(2, 0, 1).float() / 255
print("CHW:", t.shape)
print(t)

batch = t.unsqueeze(0)
print("Batch:", batch.shape)
```

- Image.new tạo ảnh RGB có kích thước 2×2 (mặc định màu đen); putdata đặt màu cho 4 pixel theo thứ tự từng hàng.
- np.array(img) biến ảnh thành mảng số shape (2,2,3).
- torch.from_numpy(a) tạo tensor từ mảng; permute(2,0,1) đổi thứ tự trục thành C,H,W.
- float() chuyển sang float32 thông thường; chia 255 đưa giá trị về 0–1. Chưa thực hiện normalize theo mean/std.
- unsqueeze(0) thêm trục batch ở đầu. Kết quả có shape (1,3,2,2). Số phần tử vẫn là 12, vì batch chỉ có một ảnh.

Tự kiểm tra: lấy kênh đỏ bằng t[0], giá trị phải là [[1,0],[0,1]]. Thử thay một pixel thành (128,128,128), xem giá trị thay đổi như thế nào. Đây là kết quả kỳ vọng suy ra từ ví dụ, không phải log thực thi của nhóm.

### 2.10. CPU, GPU, RAM và Google Colab

CPU là bộ xử lý đa dụng, phù hợp nhiều công việc như đọc file, điều phối chương trình, giải mã ảnh. GPU là bộ xử lý có khả năng thực hiện nhiều phép tính song song, hữu ích với phép nhân ma trận/tensor của mạng nơ-ron. RAM lưu dữ liệu đang làm việc; GPU thường có vùng bộ nhớ riêng (VRAM). Trên Apple Silicon có kiến trúc bộ nhớ hợp nhất, còn nhiều GPU rời dùng VRAM riêng. Tính toán trên GPU không tự làm mô hình chính xác hơn; chủ yếu giúp tăng tốc khi bài toán và phần mềm phù hợp.

Google Colab cung cấp môi trường chạy notebook Python trên máy từ xa. Notebook là tài liệu gồm ô văn bản và ô code có thể chạy để xem kết quả. Dataset tải vào môi trường tạm có thể biến mất khi phiên kết thúc; cần lưu các artifact nhỏ và kết quả cần thiết. GPU có thể không được cấp mọi lúc.

### 2.11. X, y và đầu ra mô hình

Trong ký hiệu học máy, X là dữ liệu đưa vào để học, y là đáp án. Một mẫu có thể gọi là x_i, y_i. Với CNN của ML10, x_i là tensor ảnh sau tiền xử lý, y_i là nhãn vật liệu tương ứng. Với SVM, x_i là vector đặc trưng được trích từ ảnh.

Nếu ảnh nằm trong thư mục Plastic, ta có thể lấy tên thư mục để tạo y = plastic, rồi mã hóa thành một số lớp nhất quán. Ví dụ metal = 0, plastic = 1, glass = 2 chỉ là bảng mã minh họa, không phải mapping chính thức. Không đưa tên thư mục, đường dẫn, hash, tên dataset vào X làm đặc trưng dự đoán. Nếu model nhìn được chữ Plastic trong đường dẫn thì chẳng khác nào đọc đáp án.

Model có thể trả một dãy điểm cho các lớp. Ví dụ điểm xác suất minh họa: metal 0,15; plastic 0,80; glass 0,05. Chọn lớp có điểm cao nhất là plastic. Điểm cao không bảo đảm dự đoán đúng.

## 3. Tuần 1 — Vì sao ML10 cần hai dataset?

### 3.1. Dataset, domain và domain shift

Dataset (bộ dữ liệu) là tập hợp nhiều mẫu được tổ chức để sử dụng cho một nhiệm vụ. RealWaste có ảnh trong bối cảnh bãi rác thực tế, nền phức tạp; TrashNet có ảnh vật thể được chụp trên nền trắng. Nhãn không nhất thiết giống nhau hoàn toàn.

Theo từ điển dữ liệu của repo: RealWaste công bố 4.752 ảnh thuộc 9 lớp; TrashNet 2.527 ảnh thuộc 6 lớp. Khi đọc và kiểm tra toàn bộ 7.279 ảnh, nhóm đếm được đúng số ảnh này.

Domain (miền dữ liệu) không chỉ là tên dataset. Nó là bối cảnh và đặc điểm phân phối dữ liệu, như ánh sáng, nền, góc chụp, tình trạng vật liệu, tỷ lệ các lớp. Distribution (phân phối) mô tả cách các loại giá trị/đặc điểm xuất hiện với tần suất khác nhau.

Domain shift là sự khác biệt giữa phân phối dữ liệu học và dữ liệu gặp khi đánh giá/sử dụng. Ví dụ ôn bài nhận dạng chai nhựa trên bàn trắng, sau đó thi bằng ảnh chai bẹp giữa đống lá và đất. Mô hình có thể thất bại vì đã học tín hiệu phụ như nền trắng thay vì dấu hiệu chất liệu. Việc dựa vào tín hiệu phụ không bền vững gọi là shortcut learning (học đường tắt).

Generalization (khả năng tổng quát) là khả năng dự đoán tốt trên những dữ liệu chưa từng học, trong phạm vi điều kiện quan tâm. Điểm cao trên ảnh tương tự dữ liệu học chưa đủ chứng minh rằng hệ thống hoạt động ngoài bãi rác.

### 3.2. Tại sao 9 lớp, 6 lớp mà chỉ dùng 5 lớp khi so sánh chéo?

Năm nhãn tương đương giữa hai bộ là cardboard (bìa carton), glass (thủy tinh), metal (kim loại), paper (giấy), plastic (nhựa). Hai lớp trash và miscellaneous trash có định nghĩa khác nhau nên không tự gộp. Các lớp thức ăn, vải, lá cây ở RealWaste không có lớp tương đương trong TrashNet.

Nhiệm vụ chính trên RealWaste dùng 9 lớp. Thí nghiệm so sánh hai miền dùng cùng không gian 5 nhãn để không bắt mô hình đoán một nhãn mà miền nguồn không dạy nó. Số ảnh công bố của 5 lớp chung: RealWaste 3.092, TrashNet 2.390. Kiểm tra thực tế bằng audit trước khi chốt. Xem [từ điển dữ liệu](TU_DIEN_DU_LIEU.md) để biết từng lớp.

## 4. Tuần 1 — Tải, kiểm kê và hiểu dữ liệu trước khi huấn luyện

### 4.1. Script, ZIP, audit và manifest

Script là file chứa các lệnh cho máy thực hiện lần lượt, ví dụ tự tải bộ ảnh và kiểm tra ảnh. ZIP là file gói/nén nhiều file; giải nén ZIP lấy được các file JPG và thư mục bên trong. Giải nén ZIP khác giải mã JPEG.

Audit (kiểm kê) là kiểm tra có hệ thống: có bao nhiêu ảnh thực tế, nhãn gì, đọc được không, kích thước/mode ra sao, số lượng có khớp kỳ vọng không. Nếu phát hiện lỗi, ghi nhận và tìm nguyên nhân; không sửa con số kỳ vọng để làm đẹp kết quả.

Manifest là bảng danh sách mỗi ảnh một dòng, gồm đường dẫn, domain, nhãn, kích thước, hash và sau này có group_id, split. Nó giống sổ quản lý kho ảnh. Ảnh vẫn nằm trong file riêng; manifest giúp tái lập việc chọn ảnh và chia tập.

### 4.2. Hash, SHA256 và pHash

Hash là kết quả của hàm biến dữ liệu thành một chuỗi ngắn có độ dài cố định. SHA256 tạo mã 256 bit, thường hiển thị bằng 64 ký tự hệ 16. Hai file cùng byte sẽ cùng SHA256; cùng SHA256 là dấu hiệu cực mạnh rằng byte giống nhau, dù về lý thuyết có thể va chạm.

Ví dụ copy chai.jpg thành copy.jpg: nội dung byte không đổi nên SHA256 giống nhau. Nếu mở ảnh rồi lưu lại với mức nén JPEG khác, SHA256 có thể đổi dù mắt người thấy gần như giống hệt.

pHash (perceptual hash, băm cảm nhận) tạo dấu vân tay từ đặc điểm hình ảnh thay vì toàn bộ byte. Một cách phổ biến là thu nhỏ ảnh xám, phân tích các thành phần tần số thấp và mã hóa chúng thành dãy bit. Hai mã gần nhau có thể gợi ý hai ảnh gần giống. Hamming distance đếm số vị trí bit khác nhau: 1010 và 1000 khác 1 vị trí. pHash không chứng minh ảnh là cùng vật; phải xem ảnh và chọn ngưỡng phù hợp.

Tuần 1 kiểm tra file trùng byte. Tuần 2 kiểm tra gần trùng bằng pHash và xem trực quan, tạo group_id. Không báo đã xử lý gần trùng khi mới có SHA256.

### 4.3. Leakage (rò rỉ dữ liệu) là gì?

Hãy tưởng tượng đề thi có câu y hệt bài mẫu đã được xem đáp án. Điểm thi cao nhưng không đo đúng khả năng giải bài mới.

Nếu một lon được chụp 3 lần gần giống nhau, 2 ảnh đưa vào tập học và 1 ảnh đưa vào tập thi, mô hình có thể nhận ra đặc điểm riêng của lon đã gặp thay vì học quy luật tổng quát. Đây là một dạng leakage. Cần nhóm các ảnh gần trùng trước khi chia tập, giữ nhóm trong cùng một tập. Nếu có thông tin cùng vật/cùng phiên chụp, cũng dùng nó để quản lý nhóm phù hợp; pHash không phát hiện được mọi ảnh cùng vật.

## 5. Tuần 2 — EDA, chia dữ liệu và tiền xử lý

### 5.1. EDA không phải vẽ biểu đồ cho đẹp

EDA (Exploratory Data Analysis, phân tích khám phá dữ liệu) là quan sát và đặt câu hỏi trước khi quyết định cách học. Đếm số ảnh mỗi lớp, xem ít nhất 10 ảnh mỗi lớp theo kế hoạch, kiểm tra độ sáng, kích thước, màu sắc, ảnh lỗi, ảnh gần trùng. Với mỗi biểu đồ, ghi: nó cho biết gì, có vấn đề gì, nhóm sẽ quyết định gì.

Ví dụ histogram là bảng đếm số giá trị thuộc mỗi khoảng. Nếu 5 pixel có độ sáng [0,0,10,100,100], histogram đếm 0 xuất hiện 2 lần, 10 xuất hiện 1 lần, 100 xuất hiện 2 lần. Phân tích histogram độ sáng có thể gợi ý khác biệt điều kiện chụp; không tự chứng minh ảnh có nhãn đúng.

Class imbalance (mất cân bằng lớp): một số lớp có nhiều ảnh hơn lớp khác. Theo số công bố, Plastic 921 ảnh còn Textile 318. Mô hình có thể ưu tiên lớp phổ biến. Một giải pháp là class weight (trọng số lớp) làm lỗi ở lớp ít mẫu có ảnh hưởng lớn hơn trong hàm loss. Tính trọng số chỉ từ train; sau đó đánh giá tác dụng bằng validation, không mặc định cứ dùng trọng số sẽ tốt hơn.

### 5.2. Train, validation, test là gì?

| Tập | Vai trò | Ví dụ tương tự |
|---|---|---|
| Train | Dùng để học tham số | Bài tập có đáp án |
| Validation (val) | Chọn mô hình, cấu hình, ngưỡng; theo dõi quá khớp | Thi thử |
| Test | Đánh giá cuối sau khi khóa cấu hình | Thi thật |

Kế hoạch nhóm chia xấp xỉ 70/15/15 theo nhóm gần trùng. Ví dụ 1.000 ảnh có thể chia khoảng 700/150/150; thực tế số lượng lệch nhẹ vì không tách các nhóm. Stratification (chia giữ tỷ lệ lớp) là cố giữ phân bố lớp giữa các tập. Seed (hạt giống ngẫu nhiên) giúp tái tạo các lựa chọn ngẫu nhiên, nhưng không luôn bảo đảm mọi phép toán GPU giống tuyệt đối. Lưu manifest split cố định để so sánh mô hình công bằng.

Nếu liên tục xem test rồi sửa model, test biến thành tập thi thử. Kết quả cuối không còn là phép đo độc lập.

### 5.3. Augmentation (tăng cường dữ liệu) và overfitting

Augmentation là tạo các biến thể từ ảnh học, ví dụ lật ngang, xoay nhẹ, crop (cắt một vùng), đổi sáng/màu. Mục đích giúp mô hình ít phụ thuộc góc nhìn hoặc điều kiện ánh sáng. Không phải biến đổi nào cũng phù hợp; crop quá mạnh có thể cắt mất vật chính, thay đổi màu quá mạnh có thể làm mất dấu hiệu chất liệu. Chỉ thực hiện augmentation ngẫu nhiên trên train, sau khi split. Validation/test dùng tiền xử lý xác định trước.

Overfitting (quá khớp): model học quá sát đặc điểm của train, điểm train cao nhưng val thấp. Underfitting (chưa học đủ): model chưa nắm được quy luật, cả train và val đều kém. Augmentation, chọn độ phức tạp phù hợp, early stopping có thể giúp giảm quá khớp nhưng phải đo.

### 5.4. Embedding, t-SNE và UMAP ở bước khám phá

Embedding là vector số tóm tắt đặc trưng ảnh, do mạng trích ra. Ví dụ mỗi ảnh được biểu diễn bằng một dãy 128 số (chỉ minh họa). Không dễ vẽ 128 chiều trên giấy nên có các phương pháp giảm chiều.

t-SNE và UMAP biến các vector nhiều chiều thành tọa độ ít chiều (thường 2) để quan sát điểm gần/xa tương đối. Mỗi chấm có thể là một ảnh, ký hiệu theo lớp hoặc domain. Nếu ảnh nhựa nền trắng tụ một cụm khác ảnh nhựa bãi rác, đó là gợi ý cần kiểm tra domain shift. Khoảng cách và hình dạng cụm trên hình 2D có thể bị biến dạng; không dùng hình này làm bằng chứng chắc chắn model phân lớp tốt. Không dùng ảnh test để fit bước giảm chiều hoặc scaler phục vụ mô hình. Nếu trực quan hóa dữ liệu test sau khi khóa thí nghiệm, ghi rõ là phân tích hậu nghiệm, không dùng để chọn cấu hình.

## 6. Tuần 3 — Mô hình học từ ảnh bằng cách nào?

### 6.1. Feature (đặc trưng) và baseline

Đặc trưng là thông tin số dùng để mô tả một mẫu. Thay vì dùng toàn bộ 150.528 số màu, có thể tóm tắt màu, cạnh, hoa văn hoặc dùng đặc trưng được mạng học. Ví dụ màu bạc, cạnh cong, bề mặt phản sáng là những dấu hiệu hữu ích cho lon; một dấu hiệu riêng lẻ không đủ kết luận.

Baseline (mô hình mốc so sánh) là cách làm tham chiếu trước khi thử phương pháp phức tạp. ML10 yêu cầu đặc trưng thủ công HSV/HOG/LBP kết hợp SVM. Nếu mạng sâu tốt hơn, cần chứng minh bằng cùng điều kiện đánh giá chứ không chỉ vì tên model nghe hiện đại.

### 6.2. HSV histogram — ảnh có những màu gì?

RGB biểu diễn màu bằng ba thành phần ánh sáng. HSV tổ chức màu theo Hue (sắc màu, ví dụ đỏ/vàng), Saturation (độ bão hòa, mức rực hay nhạt của màu) và Value (độ sáng theo định nghĩa HSV). Histogram HSV chia các giá trị thành khoảng rồi đếm số pixel thuộc mỗi khoảng; có thể ghép nhiều histogram thành vector. Ví dụ 10 pixel có 6 đỏ, 4 xanh, vector tỷ lệ màu đơn giản [0,6; 0,4]. Hai ảnh có cùng phân bố màu nhưng bố trí khác nhau có thể có histogram giống nhau. Thế nên histogram không mô tả vị trí chính xác của vật.

### 6.3. HOG — ảnh có những cạnh và hướng nào?

Gradient ảnh là mức độ giá trị sáng thay đổi giữa các vị trí lân cận. Nếu dãy độ sáng là [10,10,80], hiệu giữa đầu/cuối là 70, cho thấy thay đổi mạnh gần đó. Cạnh thường có gradient lớn.

HOG (Histogram of Oriented Gradients) tính gradient theo hướng, chia ảnh thành các vùng nhỏ, đếm hướng gradient trong từng vùng rồi chuẩn hóa các nhóm vùng và ghép thành vector. Hãy tưởng tượng bộ đếm cạnh ngang, cạnh dọc, cạnh chéo của từng khu vực ảnh. HOG có thể giúp phân biệt hình dáng nhưng khó với vật bị biến dạng, nền nhiều cạnh hoặc góc chụp lạ.

### 6.4. LBP — bề mặt có hoa văn như thế nào?

LBP (Local Binary Pattern) mô tả texture (kết cấu, ví dụ sần, nhám, vân) bằng cách so điểm trung tâm với hàng xóm. Với tâm 50, hàng xóm 60 thì ghi 1; hàng xóm 40 ghi 0. Theo quy ước phổ biến, bằng tâm cũng ghi 1. Đi quanh 8 hàng xóm tạo chuỗi 8 bit rồi chuyển thành mã số; histogram đếm mã xuất hiện. Ví dụ 10110001 là 177 nếu đọc theo thứ tự bit đã quy định. Bề mặt khác nhau có thể tạo phân bố mã khác nhau. LBP không tự biết bề mặt là nhựa hay kim loại.

### 6.5. SVM, scaler và ablation

SVM (Support Vector Machine) học một ranh giới phân chia các điểm đặc trưng, hướng tới khoảng cách an toàn lớn giữa ranh giới và các điểm quan trọng (support vectors). Ví dụ một mặt phẳng biểu diễn 2 đặc trưng, mỗi ảnh là một chấm, mỗi loại rác là một nhóm; SVM tìm đường phân chia phù hợp. Trong nhiều chiều hoặc dữ liệu không phân chia tuyến tính, có thể dùng kernel phù hợp; bài toán nhiều lớp thường được xây từ nhiều bộ phân loại. Kernel của SVM là cách tính độ tương đồng phục vụ ranh giới, khác kernel tích chập CNN.

Scaler là công cụ đổi thang các đặc trưng, tránh đặc trưng có số lớn lấn át đặc trưng số nhỏ chỉ vì đơn vị. Fit là học tham số từ dữ liệu, transform là áp dụng tham số đã học. Nếu dùng StandardScaler, fit mean/std từ train rồi transform train, val, test bằng cùng thông số.

Ablation là thí nghiệm tháo/bổ sung từng thành phần để biết đóng góp của nó. Thử HSV riêng, HOG riêng, LBP riêng, kết hợp; giữ split và quy trình so sánh nhất quán, chọn trên validation. Không báo kết hợp chắc chắn tốt hơn nếu chưa đo.

### 6.6. Neural network, weight, bias, activation

Mạng nơ-ron (neural network) là tập hợp nhiều lớp phép toán nối nhau. Một đơn vị đơn giản có thể tính z = w1*x1 + w2*x2 + b. w là weight (trọng số), b là bias (độ lệch cộng thêm). Đó là các tham số có thể học. Giả sử x1=2, x2=3, w1=0,5, w2=1, b=0, kết quả z=4. Thay w1 thành 1, kết quả thành 5. Học mạng thực chất là điều chỉnh nhiều tham số như vậy theo dữ liệu.

Activation (hàm kích hoạt) là phép biến đổi đầu ra, thường phi tuyến để mạng biểu diễn quan hệ phức tạp. Ví dụ ReLU giữ số dương và đổi số âm thành 0. Nhiều lớp tuyến tính liên tiếp nếu không có phi tuyến vẫn chỉ tương đương một phép biến đổi tuyến tính/affine. Mạng sâu nhờ nhiều lớp và phép phi tuyến có thể học các đặc trưng phức tạp hơn.

### 6.7. CNN, convolution, kernel và feature map

CNN (Convolutional Neural Network, mạng nơ-ron tích chập) là kiến trúc đặc biệt hữu ích cho ảnh. Nó dùng bộ lọc nhỏ quét qua nhiều vị trí để tìm tín hiệu cục bộ. **Kernel/filter** là lưới trọng số nhỏ. Tại mỗi vị trí, nhân từng số trong vùng ảnh với trọng số tương ứng rồi cộng lại, thường có thêm bias. Lặp qua ảnh để tạo **feature map** (bản đồ giá trị phản ứng với bộ lọc).

Ví dụ dễ tính với dãy 1 chiều:

```text
Vùng ảnh:    [10, 10, 80]
Kernel:      [-1,  0,  1]
Nhân từng cặp: -10, 0, 80
Cộng: 70

Vùng đều sáng [10, 10, 10] với cùng kernel cho 0.
```

Bộ lọc minh họa phản ứng với thay đổi độ sáng. Trong PyTorch, phép Conv2d thường thực hiện phép tương quan chéo (không lật kernel), dù thường gọi là convolution. Mạng CNN học các trọng số của nhiều kernel từ dữ liệu, không phải mọi kernel đều là bộ phát hiện cạnh do con người đặt sẵn.

Stride là bước trượt của bộ lọc; padding là phần giá trị thêm quanh biên ảnh; pooling là tóm tắt vùng, ví dụ lấy số lớn nhất trong ô 2×2. Các tầng có thể học từ dấu hiệu đơn giản đến cấu trúc phức tạp, nhưng không đảm bảo mỗi neuron tương ứng một khái niệm con người đặt tên.

### 6.8. Mô hình học bằng cách nào? Forward, loss, gradient, backprop, optimizer

Giả sử một ảnh thật là plastic nhưng mô hình dự đoán plastic chỉ 0,2. Ta muốn điều chỉnh model để tăng khả năng dự đoán đúng.

1. Forward pass: đưa tensor ảnh qua các lớp, tạo điểm cho từng lớp.
2. Loss (hàm mất mát): đo mức sai của dự đoán so với đáp án thật. Cross-entropy là hàm thường dùng cho phân loại một nhãn.
3. Gradient (đạo hàm/độ dốc): cho biết nếu thay một tham số một lượng nhỏ, loss sẽ thay đổi theo hướng nào và mạnh ra sao.
4. Backpropagation (lan truyền ngược): tính gradient của loss đối với các tham số qua các lớp, dựa trên quy tắc đạo hàm hợp.
5. Optimizer (bộ tối ưu): dùng gradient để cập nhật tham số, ví dụ SGD hoặc Adam. Learning rate là hệ số quy định quy mô bước cập nhật.

Ví dụ đơn giản không phải CNN: dự đoán = w*x, x=2, đáp án=6, w=1. Dự đoán 2, loss bình phương (2−6)^2=16. Đạo hàm theo w là 2*x*(w*x−6)=−16. Với learning rate 0,1, một bước SGD cho w mới = 1−0,1*(−16)=2,6. Dự đoán mới 5,2, loss 0,64. Qua ví dụ này thấy loss là điểm sai, gradient chỉ hướng, optimizer mới cập nhật w.

Một batch cho một bước cập nhật thông thường; epoch là một lượt đi qua tập train. Ví dụ 700 mẫu, batch size 32, thường có 22 batch nếu giữ batch cuối. Không đồng nhất epoch với số bước. Learning rate quá lớn có thể làm dao động, quá nhỏ có thể học chậm.

### 6.9. Logits, softmax và cross-entropy

Logits là điểm thô mô hình đưa ra trước khi chuyển thành phân bố xác suất. Chúng có thể âm, dương và không cần tổng bằng 1. Softmax biến các điểm thành số không âm có tổng 1, điểm lớn hơn thường nhận xác suất lớn hơn. Ví dụ xác suất [0,1;0,8;0,1] nghĩa là model ưu tiên lớp thứ hai. Đây là mức tin cậy của mô hình, không mặc định là xác suất đúng đã được hiệu chuẩn.

Với một nhãn đúng, cross-entropy có thể hiểu là −ln(xác suất của lớp đúng). Nếu xác suất lớp đúng là 0,8 thì loss khoảng 0,223; nếu chỉ 0,2 thì loss khoảng 1,609. Mô hình tự tin sai bị phạt mạnh. Trong PyTorch, CrossEntropyLoss nhận logits trực tiếp và nhãn chỉ số lớp theo cách dùng thông thường; không softmax logits trước khi đưa vào loss này. Class weight có thể tăng ảnh hưởng lỗi của lớp ít mẫu. Accuracy là metric đánh giá, không đồng nghĩa loss.

### 6.10. Embedding + Logistic Regression

Backbone là phần mạng trích đặc trưng; head/classifier là phần chuyển đặc trưng thành dự đoán lớp. Lấy vector đặc trưng sâu (embedding) từ backbone tiền huấn luyện, dùng nó thay cho HSV/HOG/LBP. Ví dụ embedding minh họa [0,2;0,9;−0,1], thực tế thường nhiều chiều hơn.

Logistic Regression (hồi quy logistic) là mô hình phân loại dù có chữ regression. Nó học kết hợp các đặc trưng thành điểm lớp, với sigmoid trong bài toán nhị phân hoặc cách mở rộng nhiều lớp như softmax. Trong ML10, fit Logistic Regression trên embedding train và đánh giá validation. Không fit scaler/mô hình bằng test. Đây cũng là phương án học/thử nghiệm tạm nếu thiếu GPU, không thay thế hai mô hình transfer learning bắt buộc.

### 6.11. Transfer Learning — học lại từ mô hình đã có kinh nghiệm

Pretrained model (mô hình tiền huấn luyện) là model có sẵn trọng số đã học trên dữ liệu trước đó. ImageNet là bộ dữ liệu hình ảnh quy mô lớn thường dùng để huấn luyện trước các mạng phân loại. Mạng có thể đã học dấu hiệu chung như cạnh, texture, hình dạng, dù chưa học bài toán rác của nhóm.

Transfer learning (học chuyển giao) là tái sử dụng tri thức đó cho bài toán mới. ML10 dùng MobileNetV3 (kiến trúc chú trọng hiệu quả tính toán) và EfficientNet-B0 (kiến trúc thứ hai để so sánh). Thay classifier phù hợp 9 nhãn RealWaste; thí nghiệm chéo miền xây cấu hình 5 nhãn chung.

Giai đoạn 1: freeze backbone, nghĩa là giữ nguyên các tham số của phần trích đặc trưng, chỉ huấn luyện head mới. Cần lưu ý BatchNorm (lớp chuẩn hóa theo thống kê) có running mean/variance có thể thay đổi trong chế độ train dù tham số đã freeze. Kiểm soát chế độ train/eval của backbone khi cần giữ cố định. Giai đoạn 2: unfreeze một phần backbone và fine-tune (tinh chỉnh) với learning rate nhỏ hơn. Mục đích giữ phần hữu ích đã học và thích nghi với ảnh rác.

Hyperparameter (siêu tham số) là cấu hình do người thiết kế chọn, như learning rate, batch size, số epoch; khác weight mà model học. Early stopping là dừng khi metric validation không cải thiện sau số lượt chờ định trước. Checkpoint là bản lưu trọng số/trạng thái cần thiết để khôi phục model; chọn checkpoint tốt nhất bằng validation, không bằng test.

Mỗi thí nghiệm ghi seed, split, model, loại trọng số, learning rate, batch size, augmentation, lớp mở, epoch, metric và thời gian. Xem cách đọc số đo trong [notebook thực nghiệm](../notebooks/02_week3_pipeline.ipynb).

## 7. Tuần 3–4 — Đánh giá và nghiên cứu khác miền

### 7.1. Confusion matrix, Accuracy, Precision, Recall và F1

Confusion matrix (ma trận nhầm lẫn) là bảng đối chiếu nhãn thật với nhãn dự đoán. Ví dụ minh họa bài toán plastic/metal, hàng là nhãn thật, cột là dự đoán:

| Nhãn thật / dự đoán | Plastic | Metal |
|---|---:|---:|
| Plastic | 8 | 2 |
| Metal | 3 | 7 |

Có 20 ảnh, 15 ảnh đúng. Accuracy = 15/20 = 75%. Với lớp plastic: TP (đúng dương) = 8, FP (dương giả, dự đoán plastic nhưng thật là metal) = 3, FN (âm giả, nhựa thật bị đoán sai) = 2, TN (đúng âm) = 7.

Precision = TP/(TP+FP) = 8/11 ≈ 72,7%: trong những ảnh máy bảo là nhựa, bao nhiêu thật sự là nhựa?
Recall = TP/(TP+FN) = 8/10 = 80%: trong tất cả ảnh nhựa thật, máy tìm được bao nhiêu?
F1 = 2*Precision*Recall/(Precision+Recall) ≈ 76,2%: cân bằng hai chỉ số.
F1 metal = 2*7/(2*7+2+3) ≈ 73,7%. Macro-F1 ≈ (76,2%+73,7%)/2 ≈ 74,9%.

Macro-F1 tính F1 từng lớp rồi lấy trung bình ngang nhau, giúp lớp ít mẫu không bị lớp lớn lấn át. Ví dụ 90 ảnh nhựa, 10 ảnh kim loại; model luôn đoán nhựa vẫn đạt accuracy 90%, nhưng recall kim loại bằng 0. Khi F1 có mẫu số bằng 0, cần ghi rõ quy ước xử lý (ví dụ zero_division=0) và nhất quán.

Mốc 0,85 trên RealWaste là kỳ vọng trong yêu cầu, không phải kết quả hiện tại. Đối chiếu đề gốc để xác nhận metric của mốc đó.

### 7.2. Cross-domain evaluation (đánh giá chéo miền)

T là TrashNet, R là RealWaste; dùng đúng 5 lớp chung. Mũi tên có nghĩa train ở miền bên trái, test ở miền bên phải. Bốn thí nghiệm:

| Thí nghiệm | Train | Test | Ý nghĩa |
|---|---|---|---|
| T→T | TrashNet | TrashNet | Cùng miền nền trắng |
| T→R | TrashNet | RealWaste | Từ nền trắng sang bối cảnh thực tế |
| R→R | RealWaste | RealWaste | Cùng miền bãi rác |
| R→T | RealWaste | TrashNet | Từ bối cảnh thực tế sang nền trắng |

Ví dụ giả định T→T Macro-F1 0,80; T→R 0,30. Mức giảm tuyệt đối 0,50 (50 điểm phần trăm), gợi ý vấn đề tổng quát. Không suy ra chắc chắn nguyên nhân chỉ từ hai số; kiểm tra lỗi, phân bố lớp và đặc trưng ảnh. Báo số đo thực tế, cách chia, seed và độ biến thiên/khoảng tin cậy nếu thực hiện được.

Hai hướng giảm shift theo kế hoạch: augmentation mạnh hơn ở train nguồn, và bổ sung 10% ảnh train của miền đích. Miền nguồn là nơi học ban đầu, miền đích là nơi cần thích nghi/đánh giá. Ví dụ nếu train đích có 1.000 ảnh, lấy 100 ảnh theo phương pháp đã ghi rõ, tuyệt đối không lấy từ test. Giữ test đích và metric nhất quán, chọn cấu hình bằng validation.

### 7.3. Grad-CAM, heatmap và phân tích ảnh sai

Grad-CAM (Gradient-weighted Class Activation Mapping) dùng gradient của điểm lớp và feature map tại lớp convolution để tạo bản đồ vùng có ảnh hưởng dương tới dự đoán. Heatmap là bản đồ cường độ theo không gian; có thể chồng lên ảnh để quan sát. Nếu model đoán plastic nhưng vùng nổi bật nằm ở nền thay vì chai, ta đặt giả thuyết nó dùng shortcut. Đây là công cụ giải thích gần đúng, không khẳng định quan hệ nhân quả hoặc chứng minh model thực sự hiểu vật.

Phân tích ít nhất 30 ảnh sai thật theo kế hoạch: nhãn thật, dự đoán, điểm, ảnh/heatmap, giả thuyết nguyên nhân (nền phức tạp, ánh sáng, che khuất, vật bị biến dạng, hai chất liệu giống nhau...). Không bịa nguyên nhân nếu chưa đủ dấu hiệu. Tự chụp tối thiểu 45 ảnh quanh trường để đánh giá riêng, không dùng chúng để chọn mô hình rồi lại gọi là bộ đánh giá độc lập. Tránh mặt người, thông tin cá nhân và vật nguy hiểm.

## 8. Tuần 4 — MVP, Gradio và demo

MVP (Minimum Viable Product) là phiên bản sản phẩm nhỏ nhất đủ để người dùng thử chức năng chính. Với ML10, không cần xây robot hoặc hạ tầng cloud phức tạp. Gradio là thư viện Python giúp tạo giao diện web cho hàm xử lý, ví dụ nút tải ảnh lên và vùng kết quả. Nó không phải model AI.

Luồng demo:

```text
Người dùng tải ảnh / webcam
    -> kiểm tra file và giải mã ảnh (Pillow)
    -> tiền xử lý và tạo tensor
    -> model đã huấn luyện dự đoán logits
    -> softmax, sắp xếp top 3
    -> kiểm tra ngưỡng tin cậy
    -> Grad-CAM và gợi ý thùng rác
    -> hiển thị kết quả bằng Gradio
```

Top-3 là ba lớp có điểm cao nhất, không phải ba vật thể trong ảnh. Threshold (ngưỡng) là mốc để đưa ra quyết định, ví dụ nếu điểm cao nhất dưới ngưỡng thì hiển thị chưa chắc chắn. Các điểm 0,36;0,33;0,31 là minh họa cho trường hợp phân vân, không phải ngưỡng thật. Chọn ngưỡng bằng validation, cân nhắc độ chính xác và số trường hợp hệ thống từ chối dự đoán. Điểm softmax cao vẫn có thể sai, nhất là với ảnh lạ hoặc không có vật thuộc các lớp đã học.

Gợi ý thùng hữu cơ/tái chế/khác dựa trên mapping được ghi rõ, tùy quy định địa phương, chất liệu và độ sạch. Không mặc định mọi vật nhựa tái chế được, không khẳng định rác nguy hại được tái chế.

Latency (độ trễ) là thời gian từ lúc nhận yêu cầu đến lúc trả kết quả; đo trên CPU máy khác theo điều kiện ghi rõ, phân biệt thời gian nạp model lần đầu với suy luận sau khi đã nạp. Model size là kích thước file lưu mô hình, không phải toàn bộ RAM cần lúc chạy. Cần thử ảnh hợp lệ, ảnh lỗi, ảnh khó, model chưa tải được. Demo chỉ dùng checkpoint thực, không giả lập kết quả thành kết quả nghiên cứu.

### Tự giải thích một kết quả của Gom

Chọn **Vỏ quả**. Gom xếp thức ăn thừa lên đầu và gợi ý nhóm hữu cơ. Sau đó chọn **Lon nước**. Vật thật là kim loại nhưng máy ưu tiên nhựa với điểm khoảng 44%. Vì mức này dưới 55%, ứng dụng đề nghị chụp lại. Việc được phép nói “chưa chắc chắn” giúp giảm một số hướng dẫn sai. Nó không làm mô hình giỏi hơn.

Trên 713 ảnh validation, nếu luôn lấy nhãn đứng đầu thì máy đúng 633 ảnh. Nếu chỉ trả lời khi điểm đạt ít nhất 55%, có 686 ảnh được trả lời, trong đó 622 ảnh đúng. Như vậy còn 64 ảnh sai dù điểm đã vượt ngưỡng. Đừng gọi 90,67% là độ chính xác trên mọi ảnh. Điểm đó chỉ áp dụng cho những ảnh máy đồng ý trả lời theo ngưỡng. Khi dùng trực tiếp, giao diện còn cảnh báo ảnh quá mờ hoặc quá tối.

Chọn Grad-CAM. So sánh vùng nóng với vật và với nền. Nếu vùng nóng chỉ nằm trên nền, một phép thử hợp lý là chụp lại chính vật đó trên nền khác, giữ ánh sáng và góc máy gần như cũ. Màu nóng giúp đặt giả thuyết, còn phép thử mới giúp kiểm tra giả thuyết.

## 9. Checkpoint tự vấn đáp — không học thuộc câu trả lời

### Tuần 1: phải giải thích được trước khi chuyển sang EDA

1. Classification khác object detection ở đâu? Vì sao ML10 chọn phân loại?
2. JPG chứa gì? Giải mã ảnh là gì? Pillow có tự nhận diện rác không?
3. Pixel, RGB, channel là gì? Tự giải thích ảnh 2×2 có 12 giá trị.
4. Tensor là gì? So sánh scalar, vector, matrix, tensor ảnh.
5. HWC và CHW khác gì? Batch 16 ảnh RGB 224×224 có shape và số phần tử thế nào?
6. Resize, chuyển tensor, chia 255 và normalize khác nhau ở đâu?
7. CPU/GPU giúp công việc gì? Vì sao GPU không tự hiểu ảnh?
8. X và y là gì? Tại sao không đưa đường dẫn file chứa nhãn vào X?
9. Vì sao dùng hai dataset? Domain shift và shortcut khác gì?
10. Kể 5 lớp chung và giải thích tại sao không gộp trash với miscellaneous trash.
11. SHA256 và pHash khác nhau ở đâu? Có thể file khác byte mà ảnh nhìn giống nhau không?
12. Tình trạng thật của dữ liệu và model hiện tại là gì? Phải trình bày bằng log audit/commit có thật, không lấy số công bố hay ví dụ minh họa làm kết quả.

### Tuần 2: sau khi thực hành

Tự giải thích EDA dẫn tới quyết định nào; vai trò train/val/test; tại sao nhóm gần trùng phải ở cùng tập; vì sao augmentation chỉ trên train; khi nào class weight hữu ích; vì sao cụm t-SNE không chứng minh model tốt. Đưa bằng chứng từ notebook và manifest.

### Tuần 3–4: sau khi học mô hình

Tự tính một kernel đơn giản, một bước cập nhật trọng số và một confusion matrix. Phân biệt HSV/HOG/LBP; giải thích SVM baseline, embedding, Logistic Regression, CNN, logits, loss, gradient, optimizer, freeze/unfreeze. Trình bày 4 thí nghiệm chéo miền, cách lấy 10% train đích, giới hạn Grad-CAM và cách chọn ngưỡng MVP. Chỉ chuyển từ hiểu lý thuyết sang kết luận thực nghiệm khi có kết quả kiểm chứng.
