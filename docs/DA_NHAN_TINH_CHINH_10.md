# 10. Đa nhãn hoàn chỉnh về phương pháp

Một ảnh có chai nhựa và lon kim loại: nhãn nhựa=1, kim loại=1, bảy nhãn khác=0 (ví dụ đủ nhãn). Mạng trả 9 điểm độc lập (sigmoid), ngưỡng 0,5. Không ép chọn một loại.

## Dữ liệu
RealWaste chỉ có nhãn chính. Tạo ảnh ghép hai ảnh khác lớp **trong cùng tập**: 3.324 ảnh đơn + 3.324 ảnh ghép để học; 713 ảnh đơn + 713 ảnh ghép để chọn mô hình. Cặp cố định seed 42/43, giống notebook 7. Các nhãn kế thừa có thể thiếu vật phụ; kết quả ảnh ghép không đại diện ảnh thực tế. Không mở 715 ảnh test. Để đánh giá thật, cần ảnh ngoài đã gắn đủ nhãn, không gần trùng với ảnh nguồn, điền CSV mẫu. Không coi “rác hỗn hợp” là nhãn mặc định chỉ vì ảnh có nhiều vật.

## Ba phương pháp
| Cách | Ta thay đổi gì? |
|---|---|
| MobileNet đóng băng + logistic độc lập | Mốc đa nhãn (notebook 7) |
| EfficientNet-B0 + BCE | Mạng học trực tiếp từng nhãn |
| EfficientNet-B0 + binary focal | Giảm ảnh hưởng của nhãn dễ; tập trung tương đối hơn vào nhãn khó |

Hai bản EfficientNet giống dữ liệu, trọng số nhãn, seed, lịch học, ngưỡng. Chỉ đổi gamma 0 thành 2. Đây là đối chứng đóng góp đa nhãn. So macro-F1, micro-F1, exact match, Hamming loss; báo riêng ảnh đơn, ảnh ghép và ảnh thật. So logistic với mạng tinh chỉnh chỉ là so hệ thống, không tách riêng ảnh hưởng backbone. Mục tiêu >95% chưa đạt/chưa đo trên đa nhãn; không lấy điểm đơn nhãn để thay thế.

## Chạy
[Notebook 11](https://colab.research.google.com/github/iam-trongkhanh/ml10-waste-classification/blob/ml10-rebuild/notebooks/DA_NHAN_TINH_CHINH_11.ipynb). [Code](../src/week4_multilabel.py). Chạy 3 seed, chọn theo validation, lưu trọng số, dự đoán và điểm từng lớp. Có tùy chọn `--real-labels` và `--real-root` để chấm tập ngoài **sau khi khóa mô hình**. Chưa có ảnh thật đa nhãn và chưa chạy GPU mới. Không tuyên bố F1 >95% nếu chưa có kết quả thật.
