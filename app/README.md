# Gom · Một vật và nhiều vật

Từ **thư mục gốc của kho mã**, chạy lệnh sau và mở [Gom trên máy này](http://localhost:8000/app/).

```sh
python -m http.server 8000 --bind 127.0.0.1
```

Gom cần tải cả tài nguyên trong `app/` và trọng số trong `models/detection/`. Mở trực tiếp `index.html` bằng trình quản lý tệp sẽ không tải được mô hình. Camera cần trình duyệt cho phép truy cập trên localhost hoặc kết nối HTTPS. Gom xử lý ảnh ngay trong trình duyệt.

- **Một vật** chạy ba EfficientNet-B0 với [cấu hình đã khóa](../reports/realwaste/selected_model.lock.json). Chọn một ảnh mẫu, xem ba loại có điểm cao nhất, cách thu gom và nút Grad-CAM để tô màu vùng ảnh ảnh hưởng đến dự đoán.
- **Nhiều vật** nhận ảnh chụp hoặc ảnh tải lên, khoanh vật, ghi tên, điểm và đếm theo loại. Đổi chế độ để thử lại trên chính ảnh vừa chọn. Dùng thanh ngưỡng để lọc kết quả ngay, không cần chạy lại mô hình.
- **Chọn ảnh khác** để bỏ ảnh đang xem. Hỗ trợ JPG, PNG, WebP tối đa 10 MB, mỗi chiều ít nhất 32 điểm ảnh và tối đa 25 triệu điểm ảnh.

[detector.js](detector.js) nạp mô hình [phát hiện](../models/detection/gom-detector.onnx) bằng ONNX Runtime, thư viện chạy mô hình trong trình duyệt. Mỗi khung chọn loại có điểm cao nhất theo thứ tự [chín loại của Gom](metadata.json). Các khung cùng loại có phần giao chia phần hợp lớn hơn 45% so với khung đã giữ sẽ bị bỏ. Còn tối đa 100 khung theo điểm giảm dần, sau đó lọc theo ngưỡng. Số đếm tương ứng với khung đang hiện, có thể sai nếu vật nhỏ hoặc bị che. Xem [bài 12](../docs/PHAT_HIEN_VAT_THE_12.md) để biết phạm vi dữ liệu và kết quả thực nghiệm.

Các tệp phục vụ phân loại, ảnh mẫu RealWaste, phông chữ và thư viện chạy mô hình được giữ từ bản Gom cũ. Xem [nguồn ảnh](https://doi.org/10.24432/C5SS4G), [giấy phép phông chữ](gom-assets/OFL.txt) và [giấy phép ONNX Runtime](ORT-LICENSE.txt).

## Kiểm chứng chế độ một vật

Mô hình ở định dạng ONNX (Open Neural Network Exchange) chạy bằng ONNX Runtime. Trình duyệt chỉ tải ba tệp `A-seed*.onnx` khi cần phân loại. Nếu một tệp lỗi, Gom yêu cầu chọn lại ảnh và thử tải lại. Tệp `gom.onnx` của phiên bản cũ không tham gia tính điểm. [Thông tin từng tệp và thứ tự lớp](metadata.json).

Ảnh được co giãn theo hai chiều như trong [mã validation](../src/week3/multiscale_validation.py). Ở mỗi cỡ 224, 256, 288, Gom chuẩn hóa kênh đỏ, lục, lam theo ImageNet rồi tạo thêm bản lật ngang. Đây là tăng cường khi suy luận (test-time augmentation). Mỗi mô hình dự đoán sáu lần. 18 bộ xác suất sau softmax có trọng số bằng nhau. Ngưỡng cảnh báo 55% và kiểm tra chất lượng ảnh chỉ ảnh hưởng cách hiển thị.

**Grad-CAM** tô vùng ủng hộ lớp được cả bộ chọn. EfficientNet-B0 lấy trung bình không gian trước lớp tuyến tính nên có thể tính bản đồ bằng trọng số của lớp đó nhân với đặc trưng cuối, chia số vị trí rồi giữ phần dương. Gom đảo lại hướng các bản lật, đưa từng bản đồ về 9 × 9 rồi lấy trung bình. Đây là bản tổng hợp 18 bản đồ theo điểm lớp trước softmax. Nó không phải đạo hàm trực tiếp của xác suất trung bình và không chỉ đường viền vật.

[Đối chiếu toàn bộ tập test](../reports/realwaste/ensemble_A/onnx_parity.json) cho 715/715 nhãn trùng PyTorch. Sai lệch xác suất lớn nhất khoảng 0,00000162. Ba tệp mô hình có tổng dung lượng 48,33 MB. [Đo bằng Chrome trên máy Mac chạy thử](../reports/realwaste/ensemble_A/browser.json) mất 1,228 giây từ khi chọn ảnh đầu tiên tới lúc hiện kết quả qua máy chủ cục bộ. Khi mô hình đã nạp, trung vị là 0,903 giây mỗi ảnh trên chín ảnh validation. Kiểm thử cũng chặn tải một mô hình, xác nhận Gom không trả kết quả thiếu thành viên, sau đó tải lại thành công.

### Tái kiểm tra mà không huấn luyện

Từ thư mục gốc, `python -m unittest discover -s tests` kiểm tra báo cáo, dấu kiểm tra tệp và toàn bộ nhãn đã lưu, không chạy lại test bằng mô hình. Các bước sau dành cho người cần kiểm chứng bằng dữ liệu gốc. Dùng Python theo [requirements](../requirements.txt), RealWaste đúng cấu trúc `data/raw` và GitHub CLI đã đăng nhập để lấy các tệp từ Actions khi chúng còn hiệu lực. Có thể đặt trước các tệp ZIP gốc mang tên mã artifact trong thư mục `data/raw/ensemble_A`.

```sh
python -m pip install onnx==1.24.0 onnxruntime==1.32.0
python src/week3/locked_ensemble.py --artifacts data/raw/ensemble_A --out data/processed/check_A
```

Mặc định lệnh trên chỉ xác minh validation. Đối chiếu bốn tệp ZIP, ba trọng số và danh sách ảnh bằng SHA-256, sau đó kiểm tra nhãn và xác suất với kết quả Actions. Lần đánh giá chính thức dùng thêm `--confirm-test` sau khi khóa, trên máy Mac dùng `--device mps`. Lệnh từ chối ghi đè đợt đã chấm. [Dấu khóa](../reports/realwaste/ensemble_A/test_started.json) liên kết cấu hình và lần xác minh trước khi đọc ảnh test.

Để kiểm chứng bản xuất, chạy trên bản sao kho vì lệnh sẽ tạo lại ba tệp phục vụ trình duyệt. Lệnh so xác suất ONNX với dự đoán PyTorch đã lưu, không chọn lại cấu hình.

```sh
python src/week3/export_gom.py --artifacts data/raw/ensemble_A
```

[Kiểm thử từ tải ảnh đến kết quả](../tests/check_gom_ensemble.py) dùng Playwright cho Python và Chrome. Mở máy chủ tại cổng 8000 như trên rồi chạy lệnh dưới. Có thể thêm `--multi-photo` kèm đường dẫn ảnh TACO 839 để thử chuyển qua lại giữa hai chế độ.

```sh
python tests/check_gom_ensemble.py --url http://127.0.0.1:8000/app/ --validation-zip data/raw/ensemble_A/18168507207.zip
```

Ảnh dùng so số trên trình duyệt là ảnh validation đầu tiên của từng lớp, lưu tạm thành PNG từ đúng các điểm ảnh đã giải mã. Trình duyệt và Pillow có thể đọc ảnh JPEG, hướng chụp hoặc màu hơi khác nhau. Tốc độ trên máy khác còn tùy thiết bị và thời gian tải mô hình.
