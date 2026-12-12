# Từ điển dữ liệu

Khác với bài Bank Marketing, ở đây không có 17 cột thông tin sẵn. Mỗi file ảnh là một mẫu, tên thư mục chứa ảnh là nhãn y. X là tensor pixel RGB sau tiền xử lý; y là lớp vật liệu. Tên file, thư mục, domain và hash chỉ phục vụ quản lý/chia dữ liệu, không được đưa vào model như đặc trưng dự đoán.

| Nhãn chuẩn | Tiếng Việt / ví dụ | RealWaste | TrashNet | Chung |
|---|---|---:|---:|---|
| cardboard | Bìa carton, hộp giấy dày | 461 | 403 | Có |
| food organics | Thức ăn thừa, vỏ trái cây | 411 | – | Không |
| glass | Chai, lọ thủy tinh | 420 | 501 | Có |
| metal | Lon kim loại | 790 | 410 | Có |
| miscellaneous trash | Rác hỗn hợp/khác | 495 | – | Không |
| paper | Giấy in, giấy báo | 500 | 594 | Có |
| plastic | Chai/túi nhựa | 921 | 482 | Có |
| textile trash | Vải, quần áo bỏ đi | 318 | – | Không |
| vegetation | Lá, cành, cỏ | 436 | – | Không |
| trash | Rác khác theo TrashNet | – | 137 | Không |
| Tổng | | 4752 | 2527 | |

Các số là số công bố/đề cương, chưa phải audit của nhóm. 5 lớp chung có 3092 ảnh RealWaste, 2390 ảnh TrashNet; tổng cộng 5482. Trash và Miscellaneous Trash không đồng nhất về định nghĩa nên không ghép. Hai miền khác nhau về nền, ánh sáng, góc chụp và tình trạng vật liệu.

| Trường trong manifest | Ý nghĩa | Ví dụ minh họa |
|---|---|---|
| domain | Dataset gốc | realwaste |
| path | Đường dẫn tương đối đến file | realwaste/RealWaste/Plastic/Plastic_1.jpg |
| label | Nhãn chuẩn hóa chữ thường | plastic |
| width, height | Chiều rộng và cao tính bằng pixel | 524, 524 |
| mode | Chế độ màu gốc của Pillow | RGB |
| sha256 | Chuỗi băm nội dung để phát hiện file giống hệt | 64 ký tự hex |
| group_id (tuần 2) | Nhóm ảnh gần trùng, sau kiểm tra pHash | g001 |
| split (tuần 2) | train/val/test, mỗi nhóm chỉ thuộc một tập | train |

Ảnh RGB 224×224 có 150.528 giá trị màu, mỗi kênh 8-bit thường từ 0–255. RealWaste được công bố 524×524; TrashNet resized 512×384. Kích thước thực tế, ảnh lỗi, phân bố mode và hash phải kiểm tra bằng script.
