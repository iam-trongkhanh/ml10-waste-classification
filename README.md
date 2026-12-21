# ML10 · Phân loại rác trong điều kiện thực tế

**Học máy ML10 · Lê Trọng Khánh và Trần Gia Huy**
[Kho mã của nhóm](https://github.com/iam-trongkhanh/ml10-waste-classification) · [Đề xuất](docs/DE_XUAT_TUAN_1.pdf) · [Báo cáo giữa kỳ](docs/BAO_CAO_MOC_2_3.pdf) · [5 slide](reports/ML10_Giua_ky.pptx)

Một chiếc lon bị móp trên nền bê tông có thể trông rất khác chiếc lon trên nền trắng. Nhóm nghiên cứu hai câu hỏi. Mô hình phân biệt chín loại rác trong ảnh thực tế tốt đến đâu? Khi đổi môi trường chụp mà vật liệu vẫn giống nhau, điểm giảm bao nhiêu?

## Bài nộp và tài liệu học

| Mốc | Tài liệu | Câu hỏi cần trả lời |
|---|---|---|
| 1 | [Đề xuất 3 trang](docs/DE_XUAT_TUAN_1.pdf) · [Notebook dữ liệu](notebooks/00_week1.ipynb) · [Từ điển](docs/TU_DIEN_DU_LIEU.md) | Mỗi ảnh là gì, nhãn lấy ở đâu và vì sao tách hai nguồn? |
| 2 | [Notebook EDA](notebooks/01_week2_pipeline.ipynb) | Có lớp hiếm, ảnh bất thường hoặc gần trùng không? Chia dữ liệu thế nào để tránh học thuộc? |
| 3 | [Notebook thực nghiệm](notebooks/02_week3_pipeline.ipynb) · [Báo cáo](docs/BAO_CAO_MOC_2_3.pdf) · [Slide PDF](reports/ML10_Giua_ky.pdf) | Cách học nào tốt hơn trên cùng tập ảnh? Vì sao đổi môi trường có thể gây sai? |

Để ôn vấn đáp, đọc [Giải thích từ nền tảng](docs/HOC_TU_NEN_TANG.md), [phân công](docs/KE_HOACH.md) và mở [30 dự đoán sai kèm vùng chú ý](reports/demo/error_review_30.html) bằng trình duyệt. Các notebook đã lưu kết quả. Mở trực tiếp để đọc. Muốn tính lại các bảng, dùng môi trường đầy đủ bên dưới.

## Cách đọc kết quả

Đã kiểm kê 4.752 ảnh RealWaste và 2.527 ảnh TrashNet. Không có ảnh lỗi khi đọc. Ba bản sao trùng từng byte được giữ trong cùng nhóm với ảnh tương ứng. Bảng chia [mốc 2](reports/week2/split_manifest.csv) ban đầu giữ nhóm. [Phiên bản thí nghiệm chính](reports/realwaste/manifest.csv) giữ nguyên toàn bộ test, cân đối lại train và validation theo nguồn và nhãn trong phần còn lại, không tách nhóm ảnh gần trùng. Tỷ lệ trên từng lớp chỉ xấp xỉ 70/15/15.

| Phương pháp trên RealWaste, 9 lớp | Macro-F1 | Tỷ lệ đúng |
|---|---:|---:|
| SVM với HSV, HOG, LBP | 73,32% | 73,49% |
| Đặc trưng MobileNetV3 và hồi quy logistic | 85,96% | 85,69% |
| MobileNetV3-Large tinh chỉnh, dùng cho Gom | 89,37% | 88,78% |
| EfficientNet-B0 tinh chỉnh | 90,36% | 90,04% |

Cùng 3.324 ảnh học và 713 ảnh validation. Macro-F1 cho mỗi lớp trọng số bằng nhau. Tỷ lệ đúng đếm số ảnh nhận diện đúng trên toàn bộ ảnh. [Bảng đủ 11 cấu hình](reports/realwaste/validation.csv) và [các lần dò tham số](reports/realwaste/trials.csv) cho thấy kết quả từng cách. EfficientNet-B0 đứng đầu ở lần chạy này. Khoảng tin cậy 95% cho chênh lệch Macro-F1 giữa hai mạng có chứa 0. Gom dùng MobileNetV3-Large vì đã kiểm tra cả tốc độ CPU, ngưỡng và Grad-CAM trên cấu hình đó.

**Thí nghiệm chéo miền** dùng năm nhãn chung, mỗi lần học từ một nguồn. Với cùng bộ trích đặc trưng và hồi quy logistic, khi học trên TrashNet, Macro-F1 đạt 92,02% trên TrashNet và 54,55% trên RealWaste. Thêm 215 ảnh học có nhãn từ RealWaste nâng điểm trên RealWaste lên 76,65%. Xem [bốn tổ hợp và hai cách cải thiện](reports/demo/cross_domain.csv). Kết quả [thăm dò cũ](outputs_week3/results/week3_eval_val.csv) trên 810 ảnh trộn hai nguồn được giữ để đối chiếu lịch sử.

**Phạm vi.** Toàn bộ điểm trên là validation. Tập test chưa được dùng để chọn mô hình. Kết quả cuối và đánh giá ít nhất 45 ảnh tự chụp quanh trường là phần việc tiếp theo. Các ảnh mẫu của ứng dụng đến từ RealWaste.

## Chạy lại thí nghiệm

Các lệnh sau chạy từ thư mục dự án. Dùng một bản sao nếu muốn giữ nguyên các bảng đã cung cấp. Trọng số và mã ứng dụng được lưu riêng. Lần đầu cần Internet để tải dữ liệu và trọng số ImageNet. Mã đã chạy với Python 3.13 trên Apple M2 Pro. Có thể thay `mps` bằng `cpu` hoặc `cuda` trên phần cứng phù hợp. Trên máy khác, số đo thời gian và điểm có thể thay đổi.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data/download.py
python src/audit_data.py
python src/week2_member2.py
python src/stratify.py
python -m jupyter lab
```

Mở ba tệp trong `notebooks/` theo thứ tự. Nếu chỉ muốn chạy lại thí nghiệm trên bảng chia đã cung cấp, có thể bỏ hai lệnh tạo bảng chia sau kiểm kê. [Hướng dẫn dữ liệu](data/README.md) giải thích nguồn và cấu trúc. Tùy chọn trong notebook EDA cho phép tạo ảnh 224 × 224 và tính lại tọa độ biểu diễn.

```bash
python src/week3/realwaste.py --device mps
python src/week3/transfer.py --manifest reports/realwaste/manifest.csv --img-root data/raw --domain realwaste --model efficientnet_b0 --seeds 0 --epochs-head 3 --epochs-ft 5 --patience-head 2 --patience-ft 2 --unfreeze-last-blocks 3 --rotation 12 --workers 0 --device mps --out-dir reports/realwaste --ckpt-dir models
python src/week3/transfer.py --manifest reports/realwaste/manifest.csv --img-root data/raw --domain realwaste --model mobilenetv3 --seeds 0 --epochs-head 3 --epochs-ft 6 --patience-head 2 --patience-ft 2 --unfreeze-last-blocks 6 --rotation 12 --workers 0 --device mps --out-dir reports/demo --ckpt-dir models
python src/validation_ci.py --compare
python -m unittest discover -s tests -v
```

Để đối chiếu các kết quả đã lưu, chạy [notebook thực nghiệm](notebooks/02_week3_pipeline.ipynb) trên bản gốc của các bảng. Notebook tính lại các chỉ số từ dự đoán, kiểm tra ngưỡng và phân tích bảng chéo miền. Các lệnh huấn luyện tạo trọng số mới, còn bảng dự đoán và ngưỡng đi kèm báo cáo gắn với lần chạy đã công bố.

[Thẻ mô hình](models/README.md) giải thích từng giai đoạn học. [Hồ sơ đánh giá](reports/demo/README.md) mô tả cách đọc ngưỡng và các lỗi. Phần nhận xét 30 ảnh được viết cho trọng số đi kèm, cần xem lại nếu thay mô hình.

**Khai báo AI.** Nhóm dùng ChatGPT và Codex để hỗ trợ giải thích kiến thức, viết và kiểm tra mã, chạy thí nghiệm, phân tích kết quả, biên tập báo cáo, chuẩn bị slide và làm giao diện. Hình linh vật do AI tạo. Ảnh thực nghiệm lấy từ các bộ dữ liệu đã ghi nguồn.
