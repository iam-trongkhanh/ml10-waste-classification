# 8. Đóng góp phương pháp — ưu tiên ảnh rác khó nhận diện

**Vấn đề:** EfficientNet-B0 cũ đạt Macro-F1 90,36% trên 713 ảnh validation. Rác hỗn hợp 83,54%, vải 86,96%, nhựa 87,64%; thực vật 96,97%. Mục tiêu cô giao >95% Macro-F1, chưa đạt. [Số liệu gốc](../reports/realwaste/efficientnet_b0_seed0_summary.json).

## Ta thay đổi gì trong mô hình?
Giữ kiến trúc EfficientNet-B0 đã học trước. Thay hàm tính lỗi lúc học từ cross entropy có trọng số lớp sang focal loss có trọng số lớp. Trọng số lớp cũ giữ nguyên; yếu tố mới là (1−p)^γ. p là xác suất mạng gán cho nhãn thật, γ=2. Ảnh dễ (p=0,9) còn 1% hệ số lỗi; ảnh khó (p=0,3) còn 49%. Tức là giảm ảnh hưởng của mẫu dễ, tập trung tương đối hơn vào mẫu khó. Không phải tự phát minh Focal Loss ([Lin và cộng sự, 2017](https://arxiv.org/abs/1708.02002)); đóng góp là thiết kế, áp dụng, tinh chỉnh và đánh giá trên bài toán rác. Nhãn sai có thể bị chú ý quá mức, nên không bảo đảm tăng F1.

Mã mới: [losses.py](../src/week3/losses.py), tùy chọn `--focal-gamma 2` trong [transfer.py](../src/week3/transfer.py). Chỉ áp dụng cho bài đơn nhãn 9 loại; không dùng softmax focal này cho đa nhãn.

## Làm sao chứng minh đóng góp?
Giữ cùng EfficientNet-B0, 3.324 train, 713 validation, cùng seed, 224×224, trọng số lớp, augmentation, tốc độ học, số lượt tối đa và tiêu chí dừng. Tinh chỉnh toàn bộ mạng sau 3 lượt chỉ học đầu phân loại; tối đa 20 lượt tinh chỉnh. 4 cấu hình:

| | Tiền xử lý cơ bản | Thêm tăng tương phản 1% |
|---|---|---|
| Cross entropy có trọng số | A | B |
| Focal loss có trọng số | C | D |

C−A và D−B là ảnh hưởng hàm lỗi; B−A và D−C là ảnh hưởng tiền xử lý. Không lấy 90,36% cũ làm đối chứng trực tiếp vì lịch học khác. Chạy 3 seed ghép cặp; báo cáo từng seed, trung bình, độ lệch chuẩn và F1 từng lớp. Chỉ chốt cấu hình bằng validation; sau khi chốt mới đánh giá 715 ảnh test cuối, không chọn lại dựa trên test. Mục tiêu >95% không phải kết quả đã đo. Không xóa ảnh khó để nâng điểm, không thay tập chia.

## Chạy
[Mở notebook số 9 trên Colab](https://colab.research.google.com/github/iam-trongkhanh/ml10-waste-classification/blob/ml10-rebuild/notebooks/TINH_CHINH_DONG_GOP_9.ipynb). Notebook kiểm tra công thức rồi huấn luyện 4 cấu hình × 3 seed, xuất bảng đối chứng. Có thể chạy 1 seed trước để thử môi trường, không coi đó là đủ 3 seed. Chưa có kết quả huấn luyện mới. Nếu cải tiến không tăng F1, báo cáo trung thực và phân tích lỗi.

**Kiểm tra cuối:** notebook 9 có ô FINAL_TEST (mặc định tắt), gọi [final_test.py](../src/week3/final_test.py) sau khi đủ 12 lượt. Chọn cấu hình có trung bình F1 validation cao nhất, lấy seed tốt nhất của cấu hình đó, khóa checkpoint rồi chấm 715 ảnh. Xuất F1, từng lớp, ma trận nhầm lẫn và dự đoán. Không dùng kết quả test để chỉnh lại.
