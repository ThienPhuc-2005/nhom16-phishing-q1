# W03 — Biên bản nghiệm thu chạy sạch, trả lời phản biện và chốt phạm vi Round 6

- **Thời điểm nghiệm thu:** `2026-12-13T14:47:22Z`
- **Trạng thái hoàn thiện (`P0 + P1 + P2`):** `19/20` đầu việc (`5/5` P0 + `11/11` P1 + `X01`, `X02`, `X04`) đã hoàn tất tệp bằng chứng, vượt kiểm tra máy `100%` (`0/11` overclaim, `37/37` kiểm số hai chiều, chạy sạch `42/42` ma trận) và đang ở trạng thái **`Chờ kiểm`** chờ thành viên thứ hai ký duyệt chéo `K02` trước khi đổi sang `Đã duyệt` trên Excel.
- **Phạm vi rút bỏ (`X03` — `Bỏ phạm vi`):** Hạng mục chấm tay người thật `X03` (`30` cặp `C5` và `250` mẫu nhãn) được chốt **`Bỏ phạm vi`**; mọi tuyên bố phụ thuộc chấm tay đã rút hoàn toàn khỏi thân bài chính (tuyệt đối không dùng AI mô phỏng).

## 1. Nhật ký chạy thử sạch gói tái lập `R01` (trong thư mục tạm cô lập)
```text
[CHECK 1] Privacy audit PASS (0 forbidden text/PII/hash columns across 5 minimal CSVs).
[CHECK 2] Confusion matrix reproduction PASS (42/42 exact matches: 24 R5 ext + 9 internal + 9 X04 confirmatory).
[CHECK 3] 8-LLM 10,035 pure-negative floor PASS (123 closed FP, 229 open, 0 fallback, B=-23 infeasible at 1%).
[CHECK 4] N02 bounded-score admissibility PASS (Qwen p_min=0.4348, Gemma p_min=0.5455 >> tau=0.080839).
[CHECK 5] N03/N04/N05 bounds, fixed/new errors, and tie-preserving frontier PASS (6/6 dataset-model pairs).
ALL REPRODUCIBILITY CHECKS PASSED 100%.
```

## 2. Bảng trả lời 6 trục yêu cầu phản biện từ `Nhom16_Gemini_phan_bien_Round6.md`
| Trục phản biện | Vấn đề trọng yếu từng bị bắt cờ | Cách Round 6 xử lý bằng bằng chứng mới | Tệp bằng chứng |
|---|---|---|---|
| 1. Phán quyết & định vị | Rủi ro bị bác vì tuyên bố 'lần đầu selective cascade' (`C01`) hoặc không phân biệt dữ kiện cũ vs mới | Thu hẹp rõ thành quy trình kiểm toán quyết định 3 bước; gắn nhãn hồi cứu toàn bộ phân tích mới trên dữ liệu đã xem; tách phụ lục `P2`. | `N01_literature_matrix.md`, `S01_retrospective_protocol_lock.json` |
| 2. Kiểm soát dữ liệu (`PP`) | Chênh lệch 755 vs 787 (`PhishPLENS`), 100 mẫu email/SMS (`PhishVal`), 3 cặp xung đột, thiếu `body_sha256` ở 11.202 thư âm, gói CSV cũ thiếu dữ liệu cụm | Khóa MD5 & CRC; chẩn đoán 3 cặp từ `.eml` gốc; vá cục bộ `body_sha256` đủ 11.202 thư âm (0 trùng); đóng gói `R01` không văn bản chạy sạch tái lập 33 ma trận. | `D01_external_sources_protocol.md`, `D02_dedup_provenance_table.md`, `round6_repro_bundle/` |
| 3. Tính mới (`TM`) | Trùng lặp với `L1` (Alajaji 2026), `L2` (Craven 2026), `L3–L6` | Đối chiếu chi tiết 7 bài (thêm `L7` Khan 2026); chứng minh biên `N02` (12 unit tests), biên `N03` 4 tập, phân rã `N04` có mặt nạ dự phòng, đường biên `N05` vét cạn + 1.000 hoán vị theo nguồn. | `N01`–`N05` |
| 4. Thống kê (`TN`) | Chưa có hiệu chỉnh đa so sánh cho 8 phép; chưa đối chứng `C1 đơn 0,072`; chưa bỏ từng cụm FP và tách cụm hỗn hợp | Chạy `B = 50.000` bootstrap 2 tầng (3 seed ổn định ≤ 0,065 pp) với KTC 95% + Bonferroni 99,375%; công bố thẳng `Gemma vs C1 hai ngưỡng` trên PhishPLENS chạm 0 (`[-0,06, +4,81]`) và 4/4 phép so `C1 đơn 0,072` chứa 0; đủ bảng bỏ 111 crafted, bỏ 6 xung đột, bỏ từng cụm FP và tách cụm hỗn hợp. | `S02_paired_bootstrap_50k.md`, `S03_sensitivity_and_cluster_units.md` |
| 5. Độ chính xác kết luận (`KL`) | 10 câu rủi ro `C01–C10` và báo cáo Word 11/12 lỗi thời (`19,84 ms`, `0,9838`) | Quét `K01`, viết lại toàn bộ bản thảo + Word Round 6, xác minh tự động `K02` cho 0 vi phạm `C01–C10` và 37/37 số chốt khớp hai chiều. | `K01_claims_audit_matrix.md`, `K02_two_way_verification_and_signoff.md` |
| 6. Hoàn thiện bản thảo (`BT`) | Chưa có bản thảo Round 6 hoàn chỉnh, hình cũ chưa phản ánh N02–N05/S02–S03/X01–X04 | Hoàn tất bản thảo đầy đủ (Tóm tắt VN + EN, 5 mục + Tài liệu tham khảo + Phụ lục A), 5 hình 300 DPI/PDF mới và báo cáo Word đồng bộ. | `Nhom16_BanThao_Round6_Full.md`, `Nhom16_BaoCao_Q1_Round6_2026_12_13.docx` |

## 3. Sổ cái SHA-256 toàn bộ đầu ra Round 6
| Tệp | Đường dẫn tương đối | Kích thước (bytes) | SHA-256 (16 ký tự đầu) |
|---|---|---:|---|
| `Nhom16_BanThao_Round6_Full.md` | `round6_deliverables\Nhom16_BanThao_Round6_Full.md` | 67,086 | `c115d7ed2ad01618...` |
| `Nhom16_BaoCao_Q1_Round6_2026_12_13.docx` | `Nhom16_BaoCao_Q1_Round6_2026_12_13.docx` | 1,626,831 | `38c00f1ec04b1ee5...` |
| `D01_external_sources_protocol.md` | `round6_deliverables\artifacts\D01_external_sources_protocol.md` | 5,669 | `80d433c293b844c8...` |
| `D02_dedup_provenance_table.md` | `round6_deliverables\artifacts\D02_dedup_provenance_table.md` | 3,889 | `d559e5144de7c9b3...` |
| `K01_claims_audit_matrix.md` | `round6_deliverables\artifacts\K01_claims_audit_matrix.md` | 17,647 | `ed6e00639658bd72...` |
| `N01_literature_matrix.md` | `round6_deliverables\artifacts\N01_literature_matrix.md` | 9,647 | `f128844497762d98...` |
| `S01_retrospective_protocol_lock.json` | `round6_deliverables\artifacts\S01_retrospective_protocol_lock.json` | 5,172 | `d44220431f410489...` |
| `N02_bounded_score_proposition_and_tests.md` | `round6_deliverables\artifacts\N02_bounded_score_proposition_and_tests.md` | 2,679 | `b7324c65565bfcce...` |
| `N03_budget_bounds_4datasets.md` | `round6_deliverables\artifacts\N03_budget_bounds_4datasets.md` | 1,505 | `b5880ceaa788a2d7...` |
| `N04_error_decomposition_fixed_new_fallback.md` | `round6_deliverables\artifacts\N04_error_decomposition_fixed_new_fallback.md` | 1,442 | `5a89d1be5e837f0c...` |
| `N05_threshold_frontier_and_permutation.md` | `round6_deliverables\artifacts\N05_threshold_frontier_and_permutation.md` | 2,338 | `b2c0cdaf4bf32b0a...` |
| `R01_clean_room_verification.json` | `round6_deliverables\artifacts\R01_clean_room_verification.json` | 2,391 | `ccee1267b175a758...` |
| `S02_paired_bootstrap_50k.md` | `round6_deliverables\artifacts\S02_paired_bootstrap_50k.md` | 6,349 | `b1ae891145a2d198...` |
| `S03_sensitivity_and_cluster_units.md` | `round6_deliverables\artifacts\S03_sensitivity_and_cluster_units.md` | 4,724 | `5fcccc21eee9f7fd...` |
| `K02_two_way_verification_and_signoff.md` | `round6_deliverables\artifacts\K02_two_way_verification_and_signoff.md` | 4,395 | `85ab4f6cea1cd6f6...` |
| `fig1_decision_flow_and_bounded_range.png` | `round6_deliverables\figures\fig1_decision_flow_and_bounded_range.png` | 400,469 | `95963ff4207cbb5b...` |
| `fig2_two_branch_budget_and_frontier.png` | `round6_deliverables\figures\fig2_two_branch_budget_and_frontier.png` | 305,555 | `d7b44226e32bb7e9...` |
| `fig3_fixed_vs_new_errors_and_fallback.png` | `round6_deliverables\figures\fig3_fixed_vs_new_errors_and_fallback.png` | 306,425 | `bb746874e4ae15fc...` |
| `fig4_paired_bootstrap_and_sensitivity.png` | `round6_deliverables\figures\fig4_paired_bootstrap_and_sensitivity.png` | 295,860 | `2c0d304e9c38555f...` |
| `fig5_p2_x01_x02_x04_extensions.png` | `round6_deliverables\figures\fig5_p2_x01_x02_x04_extensions.png` | 412,988 | `b84ba6075d63d299...` |
| `X01_calibration_ablation.md` | `round6_deliverables\artifacts\X01_calibration_ablation.md` | 6,680 | `327565c9a6a91f9f...` |
| `X02_direct_e2e_latency.md` | `round6_deliverables\artifacts\X02_direct_e2e_latency.md` | 1,256 | `add57ccf40705adb...` |
| `X04_confirmatory_ephishllm_report.md` | `round6_deliverables\artifacts\X04_confirmatory_ephishllm_report.md` | 2,524 | `91e19be48d7ed6d8...` |
| `X04_confirmatory_protocol_lock.tsr` | `round6_deliverables\x04_confirmatory\X04_confirmatory_protocol_lock.tsr` | 5,996 | `70500f101af91745...` |
| `manifest_sha256.json` | `round6_deliverables\round6_repro_bundle\manifest_sha256.json` | 1,431 | `9804e6bd426abd4b...` |
