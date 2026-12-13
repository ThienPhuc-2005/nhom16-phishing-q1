# K01 — Ma trận đối chiếu tuyên bố trong Abstract, Hình và Báo cáo Word với Bằng chứng (Round 6)

- **Thời điểm kiểm tra:** `2026-12-13T11:12:04Z`
- **Các tài liệu đã quét:** `PAPER1_Q1_MASTER_BLUEPRINT.md`, `AI_GRADING_CONTEXT_AND_RESULTS_ROUND5_2026_12_13.md`, `Nhom16_BaoCao_Q1_Full_C1_C5_2026_12_11.docx`, và mã vẽ 4 hình Round 5 (`run_round5_local_final_analysis_and_figures.py`).

| Mã | Vấn đề / Tuyên bố rủi ro | Xuất hiện ở (BP / R5 / Word / Hình) | Bảng & mẫu số chuẩn | Trạng thái bằng chứng | Hành động bắt buộc ở Round 6 |
|---|---|---|---|---|---|
| `C01` | Tuyên bố độc quyền/lần đầu về định tuyến chọn lọc phishing | BP(1) | N/A (phạm vi đóng góp khoa học) | Định vị bài toán | Bỏ mọi hàm ý 'lần đầu dùng định tuyến chọn lọc'; định vị bài là quy trình kiểm toán quyết định (miền điểm chặn, giới hạn 2 nhánh có dự phòng, phân rã lỗi sửa/lỗi mới so với đối chứng không LLM). |
| `C02` | Quy nguyên nhân nhân quả chỉ vì n=33 mẫu làm Platt thất bại | BP(4), R5(1) | z in [-20, 20]; τ_sys = 0.080839; Qwen a=0.029659, b=0.330712; Gemma a=0.007817, b=0.338754 | Toán học cố định (nhưng nguyên nhân n=33 chưa chứng minh nhân quả — cần X01 nếu muốn nói nhân quả) | Khẳng định mệnh đề tất định: với tham số Platt đã khóa trên miền cắt [-20, 20], p_min > τ_sys nên mọi ca hợp lệ bị gắn dương; tách rõ quan sát cỡ mẫu fit n=33 khỏi kết luận nhân quả. |
| `C03` | Tuyên bố cả hai LLM vượt trội Pareto đồng thời (strictly Pareto-dominates) | BP(4) | PhishPLENS n=755 (377 pos / 378 neg), đối chứng C1 hai ngưỡng (0.080839 / 0.5) và C1 đơn (0.072410) | Cố định trên Round 5; phân tích S02 là hồi cứu | XÓA cụm 'strictly Pareto-dominates' áp chung cho cả hai mô hình. Ghi đúng: cả hai tăng Macro-F1 so với C1 hai ngưỡng trên PhishPLENS; Qwen có recall quan sát cao hơn nhưng KTC 95% chứa 0, còn Gemma giảm 23 FP nhưng tăng 5 FN (-1.33 pp recall). So với C1 đơn 0.072410, KTC 95% của ΔMacro-F1 chứa 0 trên cả hai tập ngoài. |
| `C04` | Tuyên bố giữ FPR ≤ 1% khi đổi nguồn ngoài | BP(4), R5(4), Hình(1) | α=1%: Nội bộ B=+50/+60; PhishPLENS B=-26 (bất khả thi); 8-LLM B=-23 (bất khả thi); PhishVal B=+2 (8/1000, 3/36 cụm âm) | Hồi cứu trên dự đoán khóa | Không suy rộng thành cam kết giữ FPR ≤ 1% khi đổi miền. Nêu đồng thời: PhishVal đạt 0.80% theo thư nhưng KTC cụm tới ~1.96% (3/36 cụm âm); PhishPLENS bất khả thi (sàn đóng 7.67%); 8-LLM 10.035 bất khả thi (sàn đóng 1.23%). |
| `C05` | Dùng thuật ngữ 'pre-registered blind' như đăng ký trước độc lập bên thứ ba | BP(4), R5(4), Hình(4) | lock_content_sha256 = a68fa62e...; 12 cấu hình khóa | Khóa cục bộ trước suy luận Round 5; mọi phân tích Round 6 là hồi cứu | Đổi 'pre-registered blind prospective' thành 'khóa cấu hình nội bộ bằng SHA-256 trước lượt suy luận ghi nhận (locally locked before inference)'; ghi rõ thiếu dấu thời gian độc lập bên thứ ba và toàn bộ Round 6 là hồi cứu. |
| `C06` | Gọi PhishPLENS là '755 real university .eml' và PhishVal là '2,000 English emails' | BP(2) | PhishPLENS n=755 (vs 787 mô tả Zenodo); PhishVal n=2,000 (1,900 generated + 100 original email/SMS) | Kiểm kê trực tiếp từ tệp nguồn | Sửa mô tả nguồn ở mọi nơi (abstract, bảng, hình, Word): tách rõ 495 university / 149 private / 111 crafted (PhishPLENS) và 1.900 mẫu sinh + 100 mẫu gốc email/SMS (PhishVal v3), kèm ghi chú chênh lệch 32 thư private. |
| `C07` | Gọi độ trễ 71.69 ms / 99.74 ms là 'end-to-end measured directly' (và Word cũ vẫn ghi 19.84 ms) | BP(2), R5(2), Word(1) | NVIDIA L4 batch=1, tỷ lệ mở nội bộ 0.9% (9/1,000); không ngoại suy p99 sang PhishPLENS (10.6%) hay PhishVal (8.4%) | Đo từng tầng + ước tính ghép chuỗi | Sửa thành 'ước tính ghép từ phép đo từng thành phần cùng máy NVIDIA L4 (batch=1) ở tỷ lệ chuyển 0,9%'; xóa con số cũ 19,84 ms trong Word và bổ sung cảnh báo không ngoại suy p99 cho miền có tỷ lệ mở 8,4%–10,6%. |
| `C08` | Tuyên bố 'zero-leakage proof' / 'đã loại trừ mọi rò rỉ dữ liệu' | BP(4), R5(4), Word(1) | 5 vai trò = 123.651 + unseen = 11.202 => 134.853 (text_sha256 + TF-IDF) | Hồ sơ kiểm trùng có giới hạn phạm vi | Không dùng 'proof' hay 'loại trừ mọi rò rỉ'. Nêu đúng phạm vi đã kiểm theo cụm, text_sha256, body_sha256 và TF-IDF cosine, kèm bảng phần đã vá cục bộ và phần nằm trên môi trường Colab. |
| `C09` | Khẳng định M3 vượt trội trên thư không URL (naturally_urlless) | BP(1), R5(1), Word(2) | n=651 thư dương không URL trên test nội bộ | Không có ý nghĩa thống kê | Giữ đúng kết luận âm/chưa đủ bằng chứng trên thư không URL (KTC chứa 0, p=0.189); trong Word cũ không tô đậm M3 thắng trên cột URL-less. |
| `C10` | Dễ gây hiểu nhầm 'B = 5,000 x 3 seeds' là 3 lần huấn luyện độc lập | BP(4), R5(4), Word(2), Hình(2) | 1 checkpoint C1 + 1 lần suy luận LLM mỗi tập; Round 6 dùng 50.000 lượt bootstrap (kiểm ổn định 3 seed) | Bất định lấy mẫu có điều kiện theo checkpoint | Nêu tường minh: mọi khoảng bootstrap chỉ đo biến thiên lấy mẫu cụm có điều kiện trên checkpoint cố định, không đo độ ổn định khi huấn luyện lại mô hình. |
| `W_STALE` | Báo cáo Word 11/12/2026 lỗi thời toàn bộ phần C2 (dùng số cũ pre-Round 4D/Round 5) | BP(1), R5(1), Word(4) | Toàn bộ file Nhom16_BaoCao_Q1_Full_C1_C5_2026_12_11.docx | Lệch nghiêm trọng so với bằng chứng mới nhất | Xây dựng lại trọn vẹn báo cáo Word đồng bộ Round 6 (`Nhom16_BaoCao_Q1_Round6_2026_12_13.docx`) thay thế các bảng C2/độ trễ cũ và gỡ toàn bộ C01–C10. |

## Trích đoạn cụ thể bị bắt cờ cần sửa
### `C01` — Tuyên bố độc quyền/lần đầu về định tuyến chọn lọc phishing
- **Blueprint:**
  - `...s at low average latency. Yet cascade evaluations rarely isolate whether an LLM alters final binary verdicts beyond gating, fallback r...`
- **Hướng sửa:** Bỏ mọi hàm ý 'lần đầu dùng định tuyến chọn lọc'; định vị bài là quy trình kiểm toán quyết định (miền điểm chặn, giới hạn 2 nhánh có dự phòng, phân rã lỗi sửa/lỗi mới so với đối chứng không LLM).

### `C02` — Quy nguyên nhân nhân quả chỉ vì n=33 mẫu làm Platt thất bại
- **Blueprint:**
  - `...holding rules—why do ranking gains collapse under small-sample shared-threshold Platt scaling, and does decoupling `(τ_closed, τ_open)` replicate prospecti...`
  - `...S 755` & `PhishVal v3 2,000`)**, proving both the small-sample shared-threshold Platt fail-open trap (`Rule A` `100%` identity on both holdouts) and the pr...`
  - `...ed protocol—fitting 2-parameter Platt scaling on `n = 33` valid open development rows and applying a single shared Cluster-CP95 threshold (`τ_sys = 0.080839`)—both Platt slopes collapse (`a = 0.0297` Qwen; `0.0078` Gemma-4), bounding every valid Stage-2 p...`
- **Hướng sửa:** Khẳng định mệnh đề tất định: với tham số Platt đã khóa trên miền cắt [-20, 20], p_min > τ_sys nên mọi ca hợp lệ bị gắn dương; tách rõ quan sát cỡ mẫu fit n=33 khỏi kết luận nhân quả.

### `C03` — Tuyên bố cả hai LLM vượt trội Pareto đồng thời (strictly Pareto-dominates)
- **Blueprint:**
  - `...C1). Decoupling `(τ_closed, τ_open = logit > 0)` strictly Pareto-dominates the zero-LLM `Two-Thr C1` control (`Qwen`: `ΔFPR -2.65 pp, p = 0.0026...`
  - `...ctive replication of Locked fail-open & Decoupled Pareto dominance over `Two-Thr C1` (Fig. 4a), **`NVIDIA L4` `batch=1` homogeneous wall...`
  - `...F1 = +2.25 pp` (`p = 0.0014–0.0022`)** → **Strict Pareto dominance!**   - **`Decoupled Gemma − Two-Thr C1 (0 LLM control)`:** **`ΔFPR =...`
- **Hướng sửa:** XÓA cụm 'strictly Pareto-dominates' áp chung cho cả hai mô hình. Ghi đúng: cả hai tăng Macro-F1 so với C1 hai ngưỡng trên PhishPLENS; Qwen có recall quan sát cao hơn nhưng KTC 95% chứa 0, còn Gemma giảm 23 FP nhưng tăng 5 FN (-1.33 pp recall). So với C1 đơn 0.072410, KTC 95% của ΔMacro-F1 chứa 0 trên cả hai tập ngoài.

### `C04` — Tuyên bố giữ FPR ≤ 1% khi đổi nguồn ngoài
- **Blueprint:**
  - `...s; `1.115%–1.220%`) despite holding cluster-level FPR under `1%` (`0.761%–0.857%`) due to `9.53` rows/cluster multiplicity in FP-bearing cluste...`
  - `...0%` to `Rule A` (`0/755` disagreements, worsening FPR `+1.32 pp`, `p = 0.029–0.032`), whereas on the `80` open emails both LLMs strongly outperform near-random `C1` (`AUC 0.7970` Qwen, `0.8667` Gemma-4 vs `0.4600` C1). Decoupling `(τ_closed, τ_open = logit > 0)` strictly Pareto-dominates the zero-LLM `Two-Thr C1` control (`Qwen`: `ΔFPR -2.65 pp, p = 0.0026–0.0042`; `ΔRec +1.86 pp`; `ΔMacro-F1 +2.25 pp, p = 0.0014–0.0022`; `Gemma-4`: `ΔFPR -6.08 pp, p = 0.0002`, cutting open FPs `34 -> 1`; `ΔMacro-F1 +2.35 pp, p = 0.0096–0.0106`), while `PhishVal v3` (`168/2,000` open; `AUC 0.9902` Qwen, `1.0000` Gemma-4 vs `0.6019` C1) reduces Row-FPR back under budget (`2.60% -> 0.80% ≤ 1%`, `0/18` open FP) and lifts Macro-F1 `+4.78 / +4.25 pp` (`p = 0.0002–...`
  - `...ocol with an explicit false-positive budget (`FPR ≤ 1%`), when does escalating uncertain/OOD emails from a fast schema-invar...`
- **Mã vẽ hình R5:**
  - `...) Decoupling Moves Both LLMs Past Two-Thr C1 Into ≤1% Budget", pad=10)     ax2.legend(loc="lower left", frameon=True, frame...`
- **Hướng sửa:** Không suy rộng thành cam kết giữ FPR ≤ 1% khi đổi miền. Nêu đồng thời: PhishVal đạt 0.80% theo thư nhưng KTC cụm tới ~1.96% (3/36 cụm âm); PhishPLENS bất khả thi (sàn đóng 7.67%); 8-LLM 10.035 bất khả thi (sàn đóng 1.23%).

### `C05` — Dùng thuật ngữ 'pre-registered blind' như đăng ký trước độc lập bên thứ ba
- **Blueprint:**
  - `...ap across `train`/`val_dev`/`val_cal_c1`) and two pre-registered blind external holdouts published in Oct–Nov 2026 (`PhishPLENS`, `755...`
  - `...while decoupled LLMs rescue `6–7/7` open FPs. > > Pre-registered blind prospective evaluation replicates every mechanism without retun...`
  - `...5 negative case studies. | | **Main Body** | **§6 Pre-Registered Blind Prospective Validation & Single-GPU Systems Profile** | SHA-256...`
- **Mã vẽ hình R5:**
  - `...array, np.ndarray, str]]:     """Compute exact 12 pre-registered policies from round5_prospective_protocol_lock.json (+ 3 diagnostic 0...`
  - `...(p1 > 0.5).astype(int)      return {         # 12 Pre-Registered Policies (exact names from round5_prospective_protocol_lock.json)...`
  - `...ondary Diagnostics (clearly tagged; not in the 12 pre-registered set)         "Diag_C1_at_0.5": (c1_050, qv, "secondary_diagnostic"),...`
- **Hướng sửa:** Đổi 'pre-registered blind prospective' thành 'khóa cấu hình nội bộ bằng SHA-256 trước lượt suy luận ghi nhận (locally locked before inference)'; ghi rõ thiếu dấu thời gian độc lập bên thứ ba và toàn bộ Round 6 là hồi cứu.

### `C06` — Gọi PhishPLENS là '755 real university .eml' và PhishVal là '2,000 English emails'
- **Blueprint:**
  - `...oldouts published in Oct–Nov 2026 (`PhishPLENS`, `755` real university `.eml` emails across `600` clusters; `PhishVal v3`, `2,000` English e...`
  - `...ml` emails across `600` clusters; `PhishVal v3`, `2,000` English emails; `0` exact SHA-256 overlap with `134,853` reference rows). > > On the...`
- **Hướng sửa:** Sửa mô tả nguồn ở mọi nơi (abstract, bảng, hình, Word): tách rõ 495 university / 149 private / 111 crafted (PhishPLENS) và 1.900 mẫu sinh + 100 mẫu gốc email/SMS (PhishVal v3), kèm ghi chú chênh lệch 32 thư private.

### `C07` — Gọi độ trễ 71.69 ms / 99.74 ms là 'end-to-end measured directly' (và Word cũ vẫn ghi 19.84 ms)
- **Blueprint:**
  - `.../ `8,776 ms` Gemma-4 open adjudication, yielding `71.7 ms` (Qwen) and `99.7 ms` (Gemma-4) end-to-end 1,000-email mean latency w...`
  - `...y-Only** (`9/1,000` open = `0.9%`) | `1,000` | **`71.69`** | `548.85` | `18.35` | `35.41` | **`59.04`** | `8,122.70` | | **E2...`
- **Word 11/12:**
  - `...236 (2.11%) OODGate_1pct + PlattReplace | 1.17% | 19.84 ms (72.5x) | 0.9838 (181) | p=0.013 | 0.9911 | 0.9865 | 0.7727 | 190 (1....`
- **Hướng sửa:** Sửa thành 'ước tính ghép từ phép đo từng thành phần cùng máy NVIDIA L4 (batch=1) ở tỷ lệ chuyển 0,9%'; xóa con số cũ 19,84 ms trong Word và bổ sung cảnh báo không ngoại suy p99 cho miền có tỷ lệ mở 8,4%–10,6%.

### `C08` — Tuyên bố 'zero-leakage proof' / 'đã loại trừ mọi rò rỉ dữ liệu'
- **Blueprint:**
  - `...76`), 5 cluster-disjoint roles, **complete 5-role zero-leakage proof** (`unseen_8llm_ham` & `masked_8llm_zeroshot` have `0` overlap with `...`
  - `...(`400k+ -> 233,676`), 5 cluster-disjoint roles, **complete 5-role zero-leakage proof** (`unseen_8llm_ham` & `masked_8llm_zeroshot` have `0` overlap...`
  - `...` English emails; `0` exact SHA-256 overlap with `134,853` reference rows). > > On the `149` commonly valid escalated internal...`
- **Word 11/12:**
  - `...nhật số liệu xác minh ngày 11/12/2026 | Hợp đồng chống rò rỉ V2.5.1 1. Tóm tắt kiến trúc & Mức độ hoàn thành (C1–C5) Hệ thống triể...`
- **Hướng sửa:** Không dùng 'proof' hay 'loại trừ mọi rò rỉ'. Nêu đúng phạm vi đã kiểm theo cụm, text_sha256, body_sha256 và TF-IDF cosine, kèm bảng phần đã vá cục bộ và phần nằm trên môi trường Colab.

### `C09` — Khẳng định M3 vượt trội trên thư không URL (naturally_urlless)
- **Blueprint:**
  - `...trading `-4.78 pp` recall (`67.43% -> 62.65%`); `naturally_urlless` (`+0.46 pp, p=0.189`) is inconclusive; out-of-domain URL invariance...`
- **Word 11/12:**
  - `...) PHÁT HIỆN EMAIL PHISHING DO LLM SINH & PHISHING KHÔNG CHỨA URL Nhóm 16 | Học máy cho Bảo mật | Cập nhật số liệu xác minh ngày 11/12/...`
  - `...t) | 3.04 ms | 0.9812 | 0.9983 | 0.9807 (0.97%) | 0.9693 | 2.57% | 0.9159 / 4.85% M3 WithWeak8LLM (Ref S2) | 3.01 ms | 0.9797...`
- **Hướng sửa:** Giữ đúng kết luận âm/chưa đủ bằng chứng trên thư không URL (KTC chứa 0, p=0.189); trong Word cũ không tô đậm M3 thắng trên cột URL-less.

### `C10` — Dễ gây hiểu nhầm 'B = 5,000 x 3 seeds' là 3 lần huấn luyện độc lập
- **Blueprint:**
  - `...6282`, `+0.1928`, `p = 0.0054–0.0078` across `B = 5,000 × 3` seeds), whereas `Gemma-4-12B-it` is inconclusive (`0.7248`, `p = 0.1...`
  - `...P cluster) vs `1.3264` overall. - **Internal `B = 5,000 × 3 seeds` Key Comparisons:** `Qwen logit>0 − Two-Thr C1`: `ΔRow-FPR = -0...`
  - `...81.17%` | **`86.58%`** | `29 / 1` | — |  - **`B = 5,000 × 3 seeds` Stratified Cluster Bootstrap (`PhishPLENS`, `600` clusters):**...`
- **Word 11/12:**
  - `...& 4 Trục Tổng Quát Hóa  Kiểm định cặp M3 vs M2b (Cluster Bootstrap B=1,000, 12,614 cụm): delta Recall@ValFPR1% = +0.50% (p=0.002). Trên tập Mask...`
  - `...uả phản thực Tier-2 XAI trên Qwen3.5-9B (p = 0.0, Cluster Bootstrap B=1,000). 5. Contribution 5: Input Sanitizer & Tấn Công Đối Kháng Thích Nghi...`
- **Mã vẽ hình R5:**
  - `...e] = sub_d      # Stratified Cluster Bootstrap (B=5,000 x 3 seeds)     boot_res = {}     if run_boot:         pairs = [...`
  - `..._d      # Stratified Cluster Bootstrap (B=5,000 x 3 seeds)     boot_res = {}     if run_boot:         pairs = [             ("Q...`
- **Hướng sửa:** Nêu tường minh: mọi khoảng bootstrap chỉ đo biến thiên lấy mẫu cụm có điều kiện trên checkpoint cố định, không đo độ ổn định khi huấn luyện lại mô hình.

### `W_STALE` — Báo cáo Word 11/12/2026 lỗi thời toàn bộ phần C2 (dùng số cũ pre-Round 4D/Round 5)
- **Blueprint:**
  - `...** | `348` | `71` | **`7.94%`** | **`8.33%`** | `81.17%` | **`86.58%`** | `29 / 1` | — |  - **`B = 5,000 × 3 seeds` Stratifie...`
- **Word 11/12:**
  - `...236 (2.11%) OODGate_1pct + PlattReplace | 1.17% | 19.84 ms (72.5x) | 0.9838 (181) | p=0.013 | 0.9911 | 0.9865 | 0.7727 | 190 (1....`
  - `..._1pct + PlattReplace | 1.17% | 19.84 ms (72.5x) | 0.9838 (181) | p=0.013 | 0.9911 | 0.9865 | 0.7727 | 190 (1.70%) DualRobustGate (En...`
  - `....7566 | 236 (2.11%) OODGate_1pct + PlattReplace | 1.17% | 19.84 ms (72.5x) | 0.9838 (181) | p=0.013 | 0.9911 | 0.9865 | 0.772...`
- **Hướng sửa:** Xây dựng lại trọn vẹn báo cáo Word đồng bộ Round 6 (`Nhom16_BaoCao_Q1_Round6_2026_12_13.docx`) thay thế các bảng C2/độ trễ cũ và gỡ toàn bộ C01–C10.

