# ML10 — Phân loại rác trong điều kiện thực tế

**[Báo cáo Week 4 — Hoàn thiện mô hình và Gom](reports/docs/REPORT_WEEK4.md)** · Đối chứng 12 lượt, đóng góp, kết quả validation/test và giới hạn.

## Gom · Phân loại một vật

Chạy `python -m http.server 8000 --bind 127.0.0.1` từ thư mục gốc, mở [Gom](http://127.0.0.1:8000/app/) và chọn **Một vật**. Ứng dụng chạy trực tiếp trên trình duyệt, không cần cài PyTorch. [Cách dùng, kiểm tra và xuất mô hình](app/README.md).

[Ba EfficientNet-B0 A-seed0/1/2](https://github.com/iam-trongkhanh/ml10-waste-classification/actions/runs/52553372311) cùng xem ảnh ở 224, 256 và 288 pixel, mỗi cỡ gồm bản gốc và lật ngang. Gom lấy trung bình 18 bộ xác suất rồi chọn lớp cao nhất. Không tăng tương phản. [Cấu hình đã khóa trước test](reports/realwaste/selected_model.lock.json) được giữ nguyên làm bằng chứng thời điểm chọn mô hình.

| RealWaste, 9 lớp | Đúng | Macro-F1 | Accuracy | Precision trung bình lớp | Recall trung bình lớp |
|---|---:|---:|---:|---:|---:|
| [Validation dùng chọn cấu hình](reports/realwaste/ensemble_A/verified.json) | 679/713 | 95,238% | 95,231% | 95,129% | 95,378% |
| [Test độc lập sau khi khóa](reports/realwaste/ensemble_A/test_metrics.json) | 677/715 | **95,025%** | 94,685% | 95,008% | 95,084% |

Đã đối chiếu trọng số và lặp lại đúng 713 dự đoán của [lần xác minh trên GitHub Actions](https://github.com/iam-trongkhanh/ml10-waste-classification/actions/runs/52576496637). Test giữ toàn bộ 715 ảnh, kể cả trường hợp giao diện báo chưa chắc chắn. Accuracy là tỷ lệ ảnh đúng. Macro-F1 lấy trung bình F1 của chín lớp, mỗi lớp có trọng số bằng nhau. Lớp rác hỗn hợp có F1 thấp nhất, 88,55%. Chưa có ảnh tự chụp độc lập kèm nhãn để kết luận về chất lượng ngoài thực tế.

[Xem từng lớp](reports/realwaste/ensemble_A/per_class.csv) · [Ma trận nhầm lẫn, hàng thật và cột dự đoán](reports/realwaste/ensemble_A/confusion_matrix.csv) · [Xác suất 715 ảnh](reports/realwaste/ensemble_A/test_predictions.csv) · [Đối chiếu ONNX](reports/realwaste/ensemble_A/onnx_parity.json) · [Kiểm tra trình duyệt](reports/realwaste/ensemble_A/browser.json)

## Gom · Phát hiện nhiều vật trong một ảnh

[12 · Cách làm và kết quả](docs/PHAT_HIEN_VAT_THE_12.md) · [13 · Notebook](notebooks/PHAT_HIEN_VAT_THE_13.ipynb) · [Mở Google Colab](https://colab.research.google.com/github/iam-trongkhanh/ml10-waste-classification/blob/ml10-rebuild/notebooks/PHAT_HIEN_VAT_THE_13.ipynb) · [Hướng dẫn Gom](app/README.md)

Trong Gom, chọn **Nhiều vật**. Tải hoặc chụp ảnh để xem khung, loại, điểm và số đếm theo từng loại. Chuyển về **Một vật** để dùng lại bản phân loại và bản đồ vùng ảnh quan trọng.

**Giới hạn của bản thử nghiệm.** Hai cấu hình đã học trên ảnh có khung thật của TACO. Bản mặc định đạt F1 phát hiện **14,89%** trên 159 ảnh kiểm tra ở ngưỡng 27%, chưa đạt 95%. Có dữ liệu cho 7/9 nhóm, thiếu vải và cành lá. Cần kiểm tra lại số đếm bằng mắt. [Xem bảng điểm](reports/detection/metrics.json).

## Phân loại ảnh

**Bài toán:** chụp một vật rác → nhận diện loại rác, mức điểm, vùng ảnh ảnh hưởng và gợi ý bỏ thùng. Kiểm tra thêm máy có nhận ra vật khi đổi từ nền trắng sang bãi rác thật không.

**Bắt đầu tại đây:** [HOC_TU_NEN_TANG_1.md](docs/HOC_TU_NEN_TANG_1.md). Đọc từ mục 1, không cần biết trước các chữ viết tắt.

**Ôn vấn đáp cuối môn:** [ON_VAN_DAP_CUOI_MON_14.md](docs/ON_VAN_DAP_CUOI_MON_14.md) — câu hỏi, câu trả lời ngắn, yêu cầu mới, đóng góp, số liệu thật và cách demo. Nếu sắp thi, đọc file này trước.

Đọc theo số ở cuối tên file: 1 → 2 → 3; sau đó xem 4 và 5 để kiểm tra yêu cầu và công việc còn thiếu.

| Thứ tự | Tài liệu | Hiểu gì? |
|---|---|---|
| 1 | [Bài toán, dữ liệu và đặc trưng](docs/HOC_TU_NEN_TANG_1.md) | 7.279 ảnh; 9 loại; máy nhìn thấy số màu nào, xử lý ra sao |
| 2 | [HOC_DU_LIEU_2.ipynb](notebooks/HOC_DU_LIEU_2.ipynb) · [Hình gốc](notebooks/01_week2_pipeline.ipynb) | Hình thật, chia tập, ảnh trùng, đặc trưng |
| 3 | [HOC_MO_HINH_3.ipynb](notebooks/HOC_MO_HINH_3.ipynb) · [Thực nghiệm gốc](notebooks/02_week3_pipeline.ipynb) | Các mô hình, cách tính điểm, đổi môi trường |
| 4 | [DOI_CHIEU_DE_CUONG_4.md](docs/DOI_CHIEU_DE_CUONG_4.md) | Toàn bộ 7 bước, 5 mốc và 8 sản phẩm |
| 5 | [HOAN_TAT_CONG_VIEC_5.md](docs/HOAN_TAT_CONG_VIEC_5.md) | Test cuối, ảnh quanh trường, ứng dụng, báo cáo cuối |

Nhánh học giữ nguyên dữ liệu, mã và kết quả đã có. Không chạy lại huấn luyện. Các sổ tay gốc đã chạy được giữ đầy đủ hình; hai sổ tay tóm tắt mới dùng bảng đã lưu để học dễ hơn. Bảng điểm cuối của bộ phân loại một vật và mô hình cho trình duyệt có ở đầu trang.

## Yêu cầu bổ sung của cô (29/12)

Đọc tiếp [6 — Học phần bổ sung](docs/YEU_CAU_BO_SUNG_6.md) và [7 — Notebook chạy thực nghiệm](notebooks/THUC_NGHIEM_BO_SUNG_7.ipynb) · [Mở Colab](https://colab.research.google.com/github/iam-trongkhanh/ml10-waste-classification/blob/ml10-rebuild/notebooks/THUC_NGHIEM_BO_SUNG_7.ipynb). Đa nhãn, học ít mẫu, học bán giám sát và đối chứng mô hình × tiền xử lý. Các phương pháp này giữ nguyên kết quả riêng.

## Các đối chứng trước khi khóa bộ phân loại

[Notebook 15 — tiếp tục từ checkpoint 94,40%](notebooks/TINH_CHINH_NHANH_15.ipynb). Kết quả A-seed1 từ [Actions run 52553372311](https://github.com/iam-trongkhanh/ml10-waste-classification/actions/runs/52553372311), validation Macro-F1 94,40% (log làm tròn). Tận dụng artifact đã lưu, đánh giá lại trước khi học thêm tối đa 6 epoch, so dự đoán thường với trung bình ảnh gốc/lật ngang. Điểm 94,40% thuộc một mô hình riêng.

**Thử nhanh không huấn luyện lại:** [ensemble_validation.py](src/week3/ensemble_validation.py) so từng checkpoint, trung bình 3 mô hình A, 3 mô hình B và 6 mô hình A+B, có/không lật ngang khi dự đoán. Sau bước này, [thử nhiều kích thước](src/week3/multiscale_validation.py) trên 713 ảnh validation đã xác định cấu hình đang chạy trong Gom.

## Đóng góp phương pháp và mục tiêu >95%

[8 — Giải thích cải tiến](docs/DONG_GOP_TINH_CHINH_8.md) · [9 — Notebook đối chứng](notebooks/TINH_CHINH_DONG_GOP_9.ipynb). Thêm focal loss có trọng số lớp, đối chứng 2×2 với tăng tương phản trên cùng EfficientNet-B0. Đã hoàn thành 12 lượt; cấu hình A (cross-entropy, không tăng tương phản) đạt trung bình khoảng 93,90% Macro-F1, cao nhất trong bốn cấu hình. Xem [báo cáo Week 4](reports/docs/REPORT_WEEK4.md).

**Kiểm tra ảnh thô ngoài thực tế:** ô cuối notebook 9, sau khi khóa và chấm test; dùng [CSV ảnh tự chụp](docs/ANH_TU_CHUP_MAU.csv), so hai cách tiền xử lý trên cùng ảnh, không chọn lại trọng số. Chưa có kết quả mới.

## Tinh chỉnh đa nhãn

[10 — Đa nhãn: bản chất và cách làm](docs/DA_NHAN_TINH_CHINH_10.md) · [11 — Notebook huấn luyện](notebooks/DA_NHAN_TINH_CHINH_11.ipynb). BCE và binary focal, đối chứng cùng EfficientNet-B0. Chưa có kết quả GPU mới; ảnh ghép không thay thế ảnh đa nhãn thật. Phát hiện vật thể là phần riêng.

## Đọc kết quả nhanh

RealWaste 4.752 ảnh (9 loại), TrashNet 2.527 ảnh (6 loại, 5 chung). Tập chính RealWaste 3.324 học, 713 chọn mô hình, 715 kiểm tra cuối. F1 trung bình theo lớp của EfficientNet-B0 là 90,36% và MobileNetV3-Large là 89,37% trên tập chọn mô hình. Đổi nguồn từ TrashNet sang RealWaste giảm 92,02% xuống 54,55% ở phép thử 5 loại. Thêm 215 ảnh học có nhãn RealWaste nâng lên 76,65%.

[Đề xuất](docs/DE_XUAT_TUAN_1.pdf) · [Báo cáo giữa kỳ](docs/BAO_CAO_MOC_2_3.pdf) · [5 slide giữa kỳ](reports/ML10_Giua_ky.pdf). Chưa xuất bản báo cáo và slide cuối.

## Chạy lại thí nghiệm

Các lệnh sau chạy từ thư mục dự án. Dùng một bản sao nếu muốn giữ nguyên các bảng đã cung cấp. Các lệnh huấn luyện cũ không cần thiết để chạy Gom. Lần đầu cần Internet để tải dữ liệu và trọng số ImageNet. Mã đã chạy với Python 3.13 trên Apple M2 Pro. Có thể thay `mps` bằng `cpu` hoặc `cuda` trên phần cứng phù hợp. Trên máy khác, số đo thời gian và điểm có thể thay đổi.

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
