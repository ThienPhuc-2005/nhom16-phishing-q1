# Round 6 Minimal Reproducibility Bundle (R01 — Zero-Text)

Gói này cho phép tái lập độc lập toàn bộ **24 ma trận nhầm lẫn ngoài** (`PhishPLENS` 755 và `PhishVal v3` 2.000), **9 ma trận nội bộ** (`18.575`), sàn nhánh đóng của tập thuần âm `8-LLM` (`10.035`), mệnh đề miền điểm chặn (`N02`), giới hạn ngân sách FP/FN (`N03`), phân rã lỗi sửa/mới (`N04`) và đường biên ngưỡng bảo toàn đồng điểm (`N05`) mà **không chứa bất kỳ văn bản email, tiêu đề, tên tệp `.eml`, mã băm nội dung hay thông tin định danh cá nhân (PII)** nào.

## Cấu trúc tệp
- `frozen_params.json`: toàn bộ ngưỡng, tham số Platt, biên cắt `[-20, 20]` và bảng tham chiếu 33 ma trận.
- `data/internal_18575_minimal.csv`: 18.575 dòng nội bộ (chỉ gồm mã cụm ẩn danh, nhóm nguồn thô, nhãn, xác suất C1, cờ cổng, cờ hợp lệ và hiệu logit LLM).
- `data/phishplens_755_minimal.csv`: 755 dòng PhishPLENS (kèm nhãn 3 lớp gốc, nhóm nguồn con, nhóm ngôn ngữ và cờ 6 dòng xung đột).
- `data/phishval_2000_minimal.csv`: 2.000 dòng PhishVal v3 (kèm nhóm nguồn `generated_v3` vs `original_v1`).
- `data/unseen_8llm_10035_minimal.csv`: 10.035 dòng thuần âm tách khỏi cả 5 vai trò Track A.
- `reproduce_all.py`: kịch bản kiểm tra độc lập không phụ thuộc thư mục cha.
- `manifest_sha256.json`: mã băm SHA-256 của toàn bộ tệp trong gói.
- `DATA_RIGHTS_AND_PRIVACY.md`: đánh giá quyền chia sẻ dữ liệu và rủi ro tái nhận dạng.

## Cách chạy sạch
```bash
python reproduce_all.py
```
Yêu cầu tối thiểu: Python 3.10+, `numpy`, `pandas`.
