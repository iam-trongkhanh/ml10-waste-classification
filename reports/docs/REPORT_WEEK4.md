# Báo cáo Week 4 — Hoàn thiện mô hình và ứng dụng Gom

**Đề tài ML10: Phân loại rác trong điều kiện thực tế**  
Cập nhật: 30/12/2026. Báo cáo tiến độ và thực nghiệm, không thay thế báo cáo PDF cuối môn.

## 1. Mục tiêu tuần 4

Nâng chất lượng phân loại một vật rác, giải thích yếu tố đóng góp, khóa mô hình trước khi đánh giá cuối, tích hợp mô hình vào Gom và kiểm tra khả năng chạy thực tế. Phân biệt bài toán phân loại một vật, đa nhãn và phát hiện nhiều vật.

## 2. Dữ liệu và quy trình đánh giá

RealWaste có 4.752 ảnh thuộc 9 lớp: bìa carton, rác hữu cơ thực phẩm, thủy tinh, kim loại, rác hỗn hợp, giấy, nhựa, vải và thực vật. Giữ nguyên bảng chia 3.324 ảnh huấn luyện, 713 ảnh validation (chọn cấu hình), 715 ảnh test độc lập. Kiểm tra không có nhóm ảnh gần trùng nằm ở nhiều tập. Không loại ảnh khó khi tính điểm. Macro-F1 là trung bình F1 của 9 lớp với trọng số bằng nhau; Accuracy là tỷ lệ ảnh dự đoán đúng. [Bảng chia](../realwaste/manifest.csv).

## 3. Đóng góp 1 — Tinh chỉnh mô hình học chuyển giao

Mô hình EfficientNet-B0 ban đầu đạt 90,36% Macro-F1 trên validation. Thay vì học từ trọng số ngẫu nhiên, dùng trọng số ImageNet, học đầu phân loại 3 epoch rồi mở toàn bộ backbone để tinh chỉnh tối đa 20 epoch (dừng sớm sau 5 epoch không cải thiện, batch 32). Giữ nguyên dữ liệu chia tập. Dùng ba seed 0, 1, 2 để kiểm tra độ ổn định. So sánh 2×2 hàm lỗi có trọng số lớp và tăng tương phản tự động:

| Cấu hình | Hàm lỗi | Tăng tương phản | Seed 0 | Seed 1 | Seed 2 | Trung bình xấp xỉ |
|---|---|---|---:|---:|---:|---:|
| A | Cross-entropy | Không | 93,85% | 94,40% | 93,45% | 93,90% |
| B | Cross-entropy | Có | 91,57% | 92,75% | 91,35% | 91,89% |
| C | Focal loss (gamma=2) | Không | 93,57% | 92,75% | 93,16% | 93,16% |
| D | Focal loss (gamma=2) | Có | 91,39% | 92,36% | 91,39% | 91,71% |

Số trong bảng được làm tròn từ log 12 lượt đã hoàn thành. [Log và artifact đối chứng](https://github.com/iam-trongkhanh/ml10-waste-classification/actions/runs/52553372311), [mã huấn luyện](../../src/week3/transfer.py). Cấu hình A có trung bình cao nhất. So cùng quy trình huấn luyện, tăng tương phản và focal loss không cải thiện trung bình so với A. Không kết luận F1 tăng nhờ lọc nhiễu hay focal loss. So với mô hình ban đầu, nhiều yếu tố lịch tinh chỉnh đã thay đổi; không thể quy toàn bộ mức tăng cho riêng một tham số.

Thử tiếp 6 epoch từ checkpoint A-seed1 đạt 94,40%, nhưng không vượt checkpoint cũ. [Log tinh chỉnh tiếp](https://github.com/iam-trongkhanh/ml10-waste-classification/actions/runs/52570964417).

## 4. Đóng góp 2 — Kết hợp mô hình và nhiều cách nhìn ảnh

Ba EfficientNet-B0 của cấu hình A có cùng kiến trúc và dữ liệu nhưng seed khác, tạo trọng số khác. Với một ảnh, mỗi mô hình đưa ra 9 xác suất. Lấy trung bình xác suất của ba mô hình để giảm ảnh hưởng của lỗi riêng từng mô hình (ensemble). Sau đó cho mô hình xem ảnh gốc và ảnh lật ngang (test-time augmentation, tăng cường lúc dự đoán), ở các kích thước 224, 256, 288 pixel (multi-scale inference, suy luận nhiều kích thước). Tổng cộng 3 × 3 × 2 = 18 lượt suy luận; lấy trung bình 18 bộ xác suất softmax và chọn lớp có xác suất cao nhất. Không học thêm trọng số ở bước này, không tăng tương phản.

| Phương pháp trên 713 ảnh validation | Macro-F1 |
|---|---:|
| EfficientNet-B0 ban đầu | 90,36% |
| A-seed1 tốt nhất riêng lẻ | 94,400943% |
| Trung bình ba mô hình A, ảnh gốc 224 | 94,615618% |
| Trung bình ba mô hình A, gốc + lật ngang 224 | 94,845666% |
| Gốc + lật ngang, 224 và 256 | 94,957503% |
| Gốc + lật ngang, 224, 256 và 288 | **95,237996%** |
| Gốc + lật ngang, 192, 224, 256 và 288 | 95,099756% |

Nguồn: [Ensemble](https://github.com/iam-trongkhanh/ml10-waste-classification/actions/runs/52572061161), [multi-scale](https://github.com/iam-trongkhanh/ml10-waste-classification/actions/runs/52576496637), [mã](../../src/week3/multiscale_validation.py). Lợi ích của cấu hình cuối so với A-seed1 là khoảng 0,837 điểm phần trăm trên validation. Đây là cải thiện nhờ cách suy luận trên các mô hình đã học, không phải một EfficientNet-B0 đơn lẻ đạt 95%.

## 5. Đánh giá cuối sau khi khóa cấu hình

[Cấu hình khóa trước test](../realwaste/selected_model.lock.json) giữ nguyên để chứng minh thứ tự chọn mô hình. Trạng thái test pending trong file khóa là trạng thái lịch sử; kết quả test thực tế nằm ở các tệp dưới đây. Kiểm tra lại SHA256 của ba trọng số, tái lập validation, sau đó chấm đủ 715 ảnh test, không tối ưu lại theo test.

| Chỉ số | Validation (713 ảnh) | Test (715 ảnh) |
|---|---:|---:|
| Macro-F1 | 95,238% | **95,025%** |
| Accuracy | 95,231% | 94,685% |
| Macro-Precision | 95,129% | 95,008% |
| Macro-Recall | 95,378% | 95,084% |
| Số ảnh đúng | 679/713 | 677/715 |

[Test metrics](../realwaste/ensemble_A/test_metrics.json), [validation tái lập](../realwaste/ensemble_A/verified.json), [dự đoán test](../realwaste/ensemble_A/test_predictions.csv), [ma trận nhầm lẫn](../realwaste/ensemble_A/confusion_matrix.csv).

| Lớp | F1 trên test | Số ảnh test |
|---|---:|---:|
| Bìa carton | 94,66% | 67 |
| Hữu cơ thực phẩm | 98,41% | 63 |
| Thủy tinh | 96,73% | 75 |
| Kim loại | 93,58% | 134 |
| Rác hỗn hợp | 88,55% | 66 |
| Giấy | 97,33% | 73 |
| Nhựa | 92,25% | 129 |
| Vải | 94,51% | 46 |
| Thực vật | 99,20% | 62 |

Rác hỗn hợp khó nhất, cần xem ma trận và ảnh sai trước khi giải thích nguyên nhân; không khẳng định nguyên nhân khi chưa kiểm tra. Có 38 ảnh dự đoán sai. Điểm test chỉ vượt mốc 95% khoảng 0,025 điểm phần trăm; chưa có khoảng tin cậy cho cấu hình cuối, không thể khẳng định độ chính xác ngoài thực tế luôn trên 95%.

## 6. Tích hợp ứng dụng Gom

Mã triển khai dùng ba mô hình ONNX, giữ đúng 18 lượt suy luận. Kết quả ONNX trùng nhãn PyTorch trên 715/715 ảnh test, chênh lệch xác suất tối đa khoảng 0,000001612. Mỗi file ONNX 16.110.108 byte, tổng khoảng 48,33 MB (chưa tính runtime). Thử trình duyệt trên 9 ảnh validation, thời gian trung vị 903 ms khi mô hình đã tải; lần đo từ lạnh đến hiển thị 1.228 ms. Kiểm tra Grad-CAM, thử tải lỗi và thử lại, bố cục điện thoại. Không suy diễn thời gian này cho mọi thiết bị. [ONNX parity](../realwaste/ensemble_A/onnx_parity.json), [browser test](../realwaste/ensemble_A/browser.json), [hướng dẫn Gom](../../app/README.md).

Chạy từ thư mục gốc: `python -m http.server 8000 --bind 127.0.0.1`, mở http://127.0.0.1:8000/app/ và chọn Một vật.

## 7. Phần mở rộng và việc còn thiếu

- Phát hiện nhiều vật: SSDLite trên TACO, F1 14,89% ở ngưỡng đã chọn, trên 159 ảnh test; chưa đạt yêu cầu chất lượng. Không dùng F1 của bộ phân loại một vật để báo cho bộ phát hiện. [Kết quả](../detection/metrics.json).
- Đa nhãn, học ít mẫu, học bán giám sát: có mã và notebook; chưa có bằng chứng kết quả thực nghiệm mới đầy đủ trong báo cáo này. [Notebook 7](../../notebooks/THUC_NGHIEM_BO_SUNG_7.ipynb), [Notebook 11](../../notebooks/DA_NHAN_TINH_CHINH_11.ipynb).
- Kiểm tra ảnh tự chụp: chưa có ít nhất 45 ảnh độc lập đã gắn nhãn; không lấy điểm test RealWaste thay thế điểm ảnh thô. [Hướng dẫn](../../docs/ANH_TU_CHUP_MAU.csv).
- Còn báo cáo PDF cuối môn 15–25 trang, slide cuối, video demo và các minh chứng bổ sung theo đề cương. Báo cáo này không tuyên bố hoàn thành toàn bộ yêu cầu.

## 8. Kết luận để vấn đáp

Nhóm cải thiện bộ phân loại từ 90,36% lên 95,238% trên validation nhờ kéo dài và mở toàn bộ mạng khi tinh chỉnh, sau đó kết hợp ba mô hình, lật ngang và thay đổi kích thước ảnh khi suy luận. Đối chứng cho thấy tăng tương phản và focal loss không giúp tăng điểm trung bình trong cấu hình này. Mô hình tổ hợp đã khóa đạt 95,025% Macro-F1 trên 715 ảnh test độc lập và đã tích hợp Gom. Đổi lại cần nhiều lượt suy luận hơn. Chưa chứng minh đạt 95% với ảnh tự chụp hoặc bài toán phát hiện nhiều vật.

Khai báo AI: ChatGPT và Codex hỗ trợ xây dựng mã, thực nghiệm, phân tích, ứng dụng và biên soạn; không tự nhận công việc chưa xác minh.
