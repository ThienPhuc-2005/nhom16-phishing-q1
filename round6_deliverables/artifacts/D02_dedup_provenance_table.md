# D02 — Bảng kiểm trùng theo từng vai trò và từng loại băm (Round 6)

- **Thời điểm tạo:** `2026-12-13T11:12:04Z`
- **Tổng 5 vai trò Track A:** `123,651` dòng (`134.853` dòng khi gộp thêm `11.202` thư `unseen_8llm_ham`).
- **Pipeline Kaggle V2.5 có ghi cột `body_sha256` trong mã nguồn không:** `True`

## 1. Bảng phạm vi kiểm trùng trên 5 vai trò Track A và tập bổ sung `unseen_8llm_ham` (`11.202` → `10.035`)
| Vai trò / Tập | Tổng dòng | Tổng cụm | Trùng cụm với `unseen_8llm_ham` (dòng / cụm) | Trùng cụm với `masked_8llm` (dòng / cụm) | Phạm vi băm toàn văn (`text_sha256`) | Phạm vi băm thân thư (`body_sha256`) |
|---|---:|---:|---:|---:|---|---|
| `train` | 74,646 | 49,855 | 0 / 0 | 0 / 0 | Đủ 100% (Colab Round 5) | Colab V2.5 (cột sẵn có) |
| `val_dev` | 11,632 | 8,402 | 0 / 0 | 0 / 0 | Đủ 100% (Colab Round 5) | Colab V2.5 (cột sẵn có) |
| `val_cal_c1` | 11,971 | 8,395 | 0 / 0 | 0 / 0 | Đủ 100% (Colab Round 5) | Colab V2.5 (cột sẵn có) |
| `val_c2_tune` | 6,827 | 4,214 | 284 / 192 | 396 / 241 | Đủ 100% (Colab Round 5) | Colab V2.5 + Round 6 cục bộ (dẫn xuất đủ 100%) |
| `test` | 18,575 | 12,614 | 883 / 571 | 1,208 / 722 | Đủ 100% (Colab Round 5) | Colab V2.5 + Round 6 cục bộ (dẫn xuất đủ 100%) |
| `unseen_8llm_ham` (gốc) | 11,202 | 10,459 | — | — | Đủ 100% (`11,202`) | **Round 5 thiếu `11,202`**; Round 6 đã tính dẫn xuất cục bộ `11,202/11,202` (rỗng: `0`) |
| `unseen_8llm_ham` (tách 5 vai trò) | **10,035** | **9,696** | 0 / 0 với cả 5 vai trò | — | Trùng `val_c2_tune`: `0`, trùng `test`: `0` | Trùng `val_c2_tune`: `0`, trùng `test`: `0` |

## 2. Kiểm trùng hai nguồn ngoài (`PhishPLENS` 755 & `PhishVal v3` 2.000) với tham chiếu
| Tập ngoài | Tổng thư | Trùng `text_sha256` vs 134.853 (Colab) | Trùng `body_sha256` vs 5 vai trò (Colab) | Round 6 vá `body_sha256` vs `unseen_11202` / `test` / `val_c2` | TF-IDF cosine cực đại (p99, số dòng ≥0,85) |
|---|---:|---:|---:|---|---|
| `PhishPLENS` | 755 | `0` | `0` | `0` / `0` / `0` (dẫn xuất: `0` / `0` / `0`) | `1.0` (p99 `0.7361`, ≥0,85: `1`) |
| `PhishVal_v3` | 2,000 | `0` | `0` | `0` / `0` / `0` (dẫn xuất: `0` / `0` / `0`) | `0.479` (p99 `0.4328`, ≥0,85: `0`) |

## 3. Giới hạn kết luận bắt buộc (chống tuyên bố `C08`)
- Trong nhật ký Round 5 Colab (run_round5_colab_a100.py dòng 224-235 & 298-299), băm toàn văn text_sha256 phủ đủ 134.853 dòng (5 vai trò Track A = 123.651 + unseen_8llm_ham = 11.202). Riêng cột body_sha256 của 5 vai trò Track A phụ thuộc việc cột đó có mặt trong tệp parquet Kaggle (pipeline V2.5 có sinh cột body_sha256: True), còn tập bổ sung 11.202 thư âm chưa có cột body_sha256 khi chạy Colab (thiếu 11.202 dòng ở phép kiểm thân thư Round 5). Round 6 đã tính bổ sung body_sha256 dẫn xuất từ text_canonical cho toàn bộ 11.202 thư âm, 18.575 thư test và 6.827 thư val_c2_tune trên máy cục bộ và xác nhận 0 trùng khớp với PhishPLENS và PhishVal v3. Với 3 vai trò train/val_dev/val_cal_c1 (98.249 dòng không lưu bản thô cục bộ), chỉ kết luận theo phạm vi đã ghi nhận ở Round 5 Colab (text_sha256 & TF-IDF cosine phủ đủ 134.853 dòng; body_sha256 theo cột sẵn có của parquet Kaggle).
- **Quy tắc viết trong bản thảo:** Không viết "đã loại trừ mọi rò rỉ dữ liệu". Thay bằng báo cáo rõ phạm vi kiểm trùng theo từng loại khóa (`cluster_group_id`, `text_sha256`, `body_sha256`, TF-IDF cosine) và ghi rõ phần nào kiểm trên Colab (5 vai trò) vs phần nào được vá bổ sung cục bộ ở Round 6 (`11.202` thư âm, `test`, `val_c2_tune`).
