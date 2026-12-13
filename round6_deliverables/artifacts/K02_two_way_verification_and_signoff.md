# K02 — Biên bản kiểm tra chéo hai chiều (Máy đã kiểm 100% · Chờ thành viên thứ hai ký duyệt)

- **Thời điểm chạy:** `2026-12-13T14:47:21Z`
- **Kiểm tra tự động cấm tuyên bố vượt bằng chứng (`C01–C10` + số liệu Word cũ):** `11/11` PASS (`0` vi phạm trên cả bản thảo Markdown và báo cáo Word Round 6).
- **Đối chiếu hai chiều số liệu cốt lõi (JSON gốc ↔ Bản thảo MD ↔ Báo cáo Word):** `37/37` PASS.
- **Trạng thái ký duyệt con người:** `CHỜ DUYỆT` — cần một thành viên khác trong nhóm đọc chéo tối thiểu 10 phút và ký mục dưới trước khi chuyển cột `Trạng thái` trong Excel từ `Chờ kiểm` sang `Đã duyệt`.

## 1. Kết quả kiểm tra tự động cờ cấm `C01–C10`
| Mã kiểm tra | Bản thảo Round 6 | Báo cáo Word Round 6 | Kết quả |
|---|---|---|:---:|
| `C01_first_cascade` | 0 cờ | 0 cờ | PASS |
| `C02_causal_33` | 0 cờ | 0 cờ | PASS |
| `C03_strict_pareto` | 0 cờ | 0 cờ | PASS |
| `C04_guarantees_1pct_ood` | 0 cờ | 0 cờ | PASS |
| `C05_prereg_blind` | 0 cờ | 0 cờ | PASS |
| `C06_all_real_emails` | 0 cờ | 0 cờ | PASS |
| `C07_direct_e2e_71ms` | 0 cờ | 0 cờ | PASS |
| `C08_zero_leakage_proof` | 0 cờ | 0 cờ | PASS |
| `C09_m3_proven_urlless` | 0 cờ | 0 cờ | PASS |
| `C10_three_train_runs` | 0 cờ | 0 cờ | PASS |
| `STALE_WORD_TABLE1` | 0 cờ | 0 cờ | PASS |

## 2. Kết quả đối chiếu số liệu hai chiều (`37` điểm kiểm chốt)
| Mục kiểm | Giá trị chuẩn từ JSON | Bản thảo MD | Báo cáo Word | Khớp |
|---|---|---:|---:|:---:|
| `D01_PhishPLENS_MD5` | `fb52a20ae6de88d8fd0487874977bfc3` | OK | OK | PASS |
| `D01_PhishPLENS_755` | `755` | OK | OK | PASS |
| `D01_PhishPLENS_32_gap` | `32` | OK | OK | PASS |
| `D01_PhishVal_2000` | `2.000` | OK | OK | PASS |
| `D02_Unseen_10035` | `10.035` | OK | OK | PASS |
| `D02_Ref_134853` | `134.853` | OK | OK | PASS |
| `N02_Qwen_pmin` | `0,434757` | OK | OK | PASS |
| `N02_Gemma_pmin` | `0,545478` | OK | OK | PASS |
| `N02_tau_sys` | `0,080839` | OK | OK | PASS |
| `N03_Internal_B_50` | `+50` | OK | OK | PASS |
| `N03_Internal_B_60` | `+60` | OK | OK | PASS |
| `N03_PhishPLENS_B_neg26` | `-26` | OK | OK | PASS |
| `N03_PhishVal_B_2` | `+2` | OK | OK | PASS |
| `N03_8LLM_B_neg23` | `-23` | OK | OK | PASS |
| `N03_PhishPLENS_floor_767` | `7,67` | OK | OK | PASS |
| `N04_Internal_Qwen_50_25` | `50` | OK | OK | PASS |
| `N04_PhishVal_Qwen_84_2` | `84` | OK | OK | PASS |
| `N05_Internal_Qwen_TPmax_3361` | `3.361` | OK | OK | PASS |
| `N05_Internal_Gemma_TPmax_3332` | `3.332` | OK | OK | PASS |
| `S02_PL_Qwen_dMF1_225` | `+2,25` | OK | OK | PASS |
| `S02_PL_Qwen_Bonf_039` | `+0,39` | OK | OK | PASS |
| `S02_PL_Gemma_Bonf_neg006` | `-0,06` | OK | OK | PASS |
| `S02_PV_Qwen_dMF1_478` | `+4,78` | OK | OK | PASS |
| `S02_PV_Gemma_dMF1_425` | `+4,25` | OK | OK | PASS |
| `S02_PV_FPR_CI_196` | `1,96%` | OK | OK | PASS |
| `S03_PV_LOO_0402` | `0,402%` | OK | OK | PASS |
| `X01_ArmB_n33_235` | `23,5%` | OK | OK | PASS |
| `X02_Direct_Qwen_7422` | `74,22` | OK | OK | PASS |
| `X02_Direct_Gemma_10363` | `103,63` | OK | OK | PASS |
| `X02_OOD_83208` | `832,08` | OK | OK | PASS |
| `X02_OOD_p99_5922` | `5.922,40` | OK | OK | PASS |
| `X04_TSA_DigiCert` | `DigiCert` | OK | OK | PASS |
| `X04_H1_329` | `+3,29` | OK | OK | PASS |
| `X04_CI_219` | `+2,19` | OK | OK | PASS |
| `X04_B_neg21` | `-21` | OK | OK | PASS |
| `X04_Gemma_MF1_8710` | `87,10%` | OK | OK | PASS |
| `X04_Qwen_FPR_330` | `3,30%` | OK | OK | PASS |

## 3. Phiếu ký kiểm chéo dành cho thành viên thứ hai (bắt buộc để hoàn tất `K02` theo quy tắc nhóm)
- [ ] Đã kiểm lại mẫu số `755` (PhishPLENS), `2.000` (PhishVal v3), `18.575` (Nội bộ), `10.035` (8-LLM) khớp giữa Tóm tắt, Bảng 3.1 và Bảng 4.3.
- [ ] Đã xác nhận `Nhom16_BaoCao_Q1_Round6_2026_12_13.docx` mở đúng định dạng, 5 hình hiển thị rõ nét, không còn con số cũ (`19,84 ms`, `0,9838 (181)`).
- [ ] Đã kiểm tra phần đọc văn liệu `N01` (`L1–L6` xác minh toàn văn OA cục bộ; `L7` mới tra tóm tắt/web).
- **Người kiểm chéo:** `_______________________` · **Ngày ký:** `____/____/2026`
