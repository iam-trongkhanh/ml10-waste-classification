# Gom · Một vật và nhiều vật

Từ **thư mục gốc của kho mã**, chạy lệnh sau và mở [Gom trên máy này](http://localhost:8000/app/).

```sh
python -m http.server 8000 --bind 127.0.0.1
```

Gom cần tải cả tài nguyên trong `app/` và trọng số trong `models/detection/`. Mở trực tiếp `index.html` bằng trình quản lý tệp sẽ không tải được mô hình. Camera cần trình duyệt cho phép truy cập trên localhost hoặc kết nối HTTPS. Gom xử lý ảnh ngay trong trình duyệt.

- **Một vật** giữ ứng dụng [Gom](https://github.com/iam-trongkhanh/gom-realwaste/tree/599bda33e0da814d1e4255cd94363f6464eba66a/public) với MobileNetV3-Large. Chọn một ảnh mẫu, xem ba loại có điểm cao nhất, cách thu gom và nút Grad-CAM để tô màu vùng ảnh ảnh hưởng đến dự đoán.
- **Nhiều vật** nhận ảnh chụp hoặc ảnh tải lên, khoanh vật, ghi tên, điểm và đếm theo loại. Đổi chế độ để thử lại trên chính ảnh vừa chọn. Dùng thanh ngưỡng để lọc kết quả ngay, không cần chạy lại mô hình.
- **Chọn ảnh khác** để bỏ ảnh đang xem. Hỗ trợ JPG, PNG, WebP tối đa 10 MB, mỗi chiều ít nhất 32 điểm ảnh và tối đa 25 triệu điểm ảnh.

[detector.js](detector.js) nạp mô hình [phát hiện](../models/detection/gom-detector.onnx) bằng ONNX Runtime, thư viện chạy mô hình trong trình duyệt. Mỗi khung chọn loại có điểm cao nhất theo thứ tự [chín loại của Gom](metadata.json). Các khung cùng loại có phần giao chia phần hợp lớn hơn 45% so với khung đã giữ sẽ bị bỏ. Còn tối đa 100 khung theo điểm giảm dần, sau đó lọc theo ngưỡng. Số đếm tương ứng với khung đang hiện, có thể sai nếu vật nhỏ hoặc bị che. Xem [bài 12](../docs/PHAT_HIEN_VAT_THE_12.md) để biết phạm vi dữ liệu và kết quả thực nghiệm.

Các tệp phục vụ phân loại, ảnh mẫu RealWaste, phông chữ và thư viện chạy mô hình được giữ từ bản Gom cũ. Xem [nguồn ảnh](https://doi.org/10.24432/C5SS4G), [giấy phép phông chữ](gom-assets/OFL.txt) và [giấy phép ONNX Runtime](ORT-LICENSE.txt).
