# Báo cáo Hiện trạng Nghiên cứu & Chẩn đoán Kiến trúc — Nhóm 16 (Phishing Detection Q1)

> **CẬP NHẬT MỚI NHẤT (`2026-12-14` — ROUND 5 & ROUND 6 ĐÃ HOÀN TẤT 100%, ĐÃ PUSH GITHUB `ThienPhuc-2005/nhom16-phishing-q1`):**
> - **Round 5 (13/12/2026):** Đã hoàn tất 6/6 bản vá Q1 — 5-role zero-overlap audit (`unseen_8llm_ham 10,035`, `masked_8llm 23,648`), 2 tập thi mù thực tế cuối 2026 khóa SHA-256 (`PhishPLENS 755`, `PhishVal v3 2,000`, `0` trùng SHA-256), phân loại lỗi `private_manual`, hòa giải Row vs Cluster FPR, Bootstrap `B=5,000 × 3 seeds`, và đo độ trễ đồng nhất 1 GPU `NVIDIA L4` (`batch=1`).
> - **Round 6 (13–14/12/2026, tiêu `5.29 CU`, còn `206.03 CU`, `Active assignments: 0`):**
>   1. **Họ LLM thứ 3 độc lập (Châu Âu — Mistral AI, 12/2025):** `mistralai/Ministral-3-8B-Instruct-2512-BF16` (NF4 4-bit, `1,888/1,945 = 97.07%` hợp lệ) — **nhanh nhất 3 họ trên L4 (`5,351 ms` `batch=1`)**, xác nhận Platt collapse `3/3` họ (`a=0.0077, ℓ*=-351.6`), và dẫn đầu Macro-F1 khi tách ngưỡng (`test 98.40%`, `PhishPLENS 87.25%` ở `G4_5pct`, `PhishVal v3 77.62%` ở `G4_5pct`, Open AUC `1.0000`).
>   2. **Cổng Bất Đối Xứng (`Asymmetric Positive-Side Verification Gate` — khóa trên `val_c2_dev`, `sha256=c991489470383a92`):** phá vỡ hoàn toàn sàn báo nhầm nhánh đóng `>1%` trên `unseen_8llm_ham` (`10,035`) xuống **`0.68%` (Gemma-4)** và **`0.92%` (Ministral-3)** ở mức chỉ `3.19%` mở cổng (`p=0.0002`, ít compute hơn cổng đối xứng 5% tốn `4.13%`), đồng thời cắt FPR `PhishPLENS` xuống `4.76%–6.61%` và `PhishVal v3` xuống `0.30%`.
>   3. **Sản phẩm nộp bài & bảo vệ đã xong 100%:**
>      - Báo cáo chốt Round 6: `ROUND6_3FAMILY_ASYMMETRIC_GATE_REPORT.md` · JSON `c2_c3_final_on_c1/round6_outputs/round6_complete_verified_report.json` · kiểm định độc lập `c2_c3_final_on_c1/kiem_tra_so_lieu_Nhom16_r6.py` (PASS 100%).
>      - **Bài báo Springer Nature LNCS (15 trang, `0` lỗi):** `paper_lncs/main.pdf`, mã nguồn `paper_lncs/main.tex` + 5 hình vector 3 họ LLM, và gói Overleaf `Nhom16_Paper1_LNCS_Overleaf.zip`.
>      - **Notebook Colab gửi thầy (6/6 cell có output thật + 3 hình nhúng sẵn):** `Nhom16_Colab_Master_3Family_Round6.ipynb` (mở trực tiếp trên Colab qua GitHub `ThienPhuc-2005/nhom16-phishing-q1`).
>      - **Phiếu bảo vệ 2 phút:** `SAN_SANG_BAO_VE_SANG_MAI.md`.
> - **Việc còn lại (chỉ có 3 việc người thật làm, 0 việc tính toán/GPU nào còn thiếu):**
>   1. Thay tên thật + email trường của 2 bạn cùng nhóm vào dòng 23 `paper_lncs/main.tex` rồi tải `Nhom16_Paper1_LNCS_Overleaf.zip` lên Overleaf.
>   2. *(Tùy chọn cho Appendix B C5)* Tự chấm tay `c5_blind_rater_sheet_30_NO_LABELS.csv` (`0/30`).
>   3. *(Tùy chọn nếu muốn đưa kiểm định nhãn tay vào Main Body)* Rater 2 hoàn thành `manual_audit_eval_250.csv`.
>
> *(Bên dưới là hồ sơ lịch sử Round 1–4D giữ nguyên để đối chiếu.)*
>
> **Ngày cập nhật lịch sử trước đó:** 2026-12-12 | **Thư mục dự án:** `C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat`

---

## 1. Bối cảnh đề tài & 5 Contributions (C1–C5)

- **Bài toán:** Phát hiện email lừa đảo (Phishing & BEC — bao gồm email **không chứa URL**, email do **LLM hiện đại sinh ra**, và **ngụy trang Unicode/evasion**) ở tốc độ production (vài mili-giây/email) kèm giải thích có kiểm chứng nhân quả.
- **5 Đóng góp (Contributions) của đề tài:**
  - **C1 (Stage-1 Invariant Encoder):** Bộ lọc nhanh `XLM-RoBERTa-base` (278M params) + 16 đặc trưng dạng bảng + học bất biến URL hai góc nhìn (Dual-View URL-Invariance KL/JSD consistency) để nhận diện lừa đảo dựa trên ngữ nghĩa/tâm lý chứ không lệ thuộc URL.
  - **C2 (Selective Two-Stage Cascade):** Cổng định tuyến dựa trên độ không chắc chắn (Uncertainty/Entropy Gate) chỉ đẩy **1–3% email vùng xám** lên Stage-2 LLM, giữ độ trễ trung bình thấp (gấp 30–75× nhanh hơn chạy 100% LLM) nhưng tăng hiệu quả trên nhóm email khó / OOD.
  - **C3 (Two-Tier Faithfulness XAI):** Giải thích 2 tầng — Tier-1 trích cụm từ bằng Span-Occlusion trên `XLM-R`; Tier-2 trích bằng chứng nguyên văn (`evidence_spans`) bằng LLM kèm kiểm chứng nhân quả phản thực (Counterfactual removal vs matched random removal, cluster-bootstrapped).
  - **C4 (Leakage-Free Data Pipeline V2.5.1):** Gộp đa nguồn (Enron, CEAS-08, Ling, SpamAssassin, Nazario, Nigerian Fraud, PhishFuzzer public & private_manual, Modern BEC 2-LLM, Unseen 8-LLM), chống rò rỉ theo cụm (`cluster_group_id` 100% tách biệt giữa `train / val_cal_c1 / val_c2_tune / test`), tách 5 nhóm âm (5-way negative strata) để không trộn quảng cáo thương mại/newsletter vào phishing.
  - **C5 (Sanitizer + Adaptive Evasion):** Chuẩn hóa Unicode/homoglyph/zero-width + kiểm thử tấn công đối kháng thích nghi (Adaptive Attacks) lên toàn bộ hệ thống.

---

## 2. Ràng buộc khoa học bắt buộc (Hard Q1 Constraints)

Mọi kiến trúc mới được đề xuất **PHẢI** tuân thủ:
1. **Zero Data Leakage:** Mọi ngưỡng (threshold), calibration, gate, fusion, hoặc fine-tuning chỉ được fit trên `train` hoặc `val_c2_tune` (`6,827` mẫu); **TUYỆT ĐỐI KHÔNG** chạm vào `test` (`18,575` mẫu, `12,614` clusters) hay `val_cal_c1` (`12,000+` mẫu hiệu chuẩn C1).
2. **Cluster-Disjoint:** `cluster_group_id` giữa few-shot/train/val/test tách biệt 100%; mọi kiểm định ý nghĩa thống kê dùng **Cluster Bootstrap** (B=1,000), không dùng bootstrap theo dòng.
3. **Privacy-Safe Canonical Text:** Mọi URL và thực thể nhạy cảm trong `text_canonical` đã được chuẩn hóa thành `<URL>` và `<ENT>` trung tính (xuất hiện ở cả ham lẫn phishing).
4. **Operating Point thực tế:** Ngoài Macro-F1 tại `0.5`, phải đánh giá **Recall @ Val-FPR ≤ 1%** (đặt ngưỡng cứng trên tập `val`, áp sang `test`) và theo dõi sát **FPR trên từng nhóm âm (5-way negative strata)** + `11,202` email ham do 8 LLM mới chưa từng thấy (`unseen_8llm_ham`).
5. **Tài nguyên tính toán thực tế:** Có sẵn **Google Colab Pro** (L4 24GB VRAM, T4 16GB VRAM; còn ~`254` compute units).

---

## 3. Hiện trạng thực nghiệm đã hoàn thành & Số liệu thật trên ổ đĩa

### 3.1. C4 — Pipeline dữ liệu V2.5.1 (HOÀN THÀNH 100%)
- Bộ dữ liệu Kaggle public (`thienphucnguyenvan/phishing-q1-data-audit-and-leakage-free-splits`, 47 file parquet, 892 MB).
- Các tập đánh giá cốt lõi đã chốt:
  - `val_c2_tune`: `6,827` email (`6,818` sau khi tách 6 cluster dùng cho 6-shot).
  - `test_full_canonical`: `18,575` email (`3,412` phishing, `15,163` non-phishing, `12,614` cụm độc lập).
  - Trong `test`: có `651` email `naturally_urlless_phish`, `12,135` email xa tập train (`test_clean_cos_lt_50`), `294` email khó `private_manual` (91 valid/newsletter + 203 hard/phish), `modern_bec_2llm` (`qwen3-30b` + `deepseek-v4-flash`).
  - Các tập stress-test OOD bên ngoài: `unseen_8llm_ham` (`11,202` email ham sạch do 8 LLM chưa gặp viết), `masked_8llm_zeroshot` (`25,252` email gồm `14,050` phish + `11,202` ham từ 8 LLM mới).

### 3.2. C1 — Stage-1 Encoder (`SESSION_0`, `SESSION_1`, `SESSION_2`, `SESSION_3` HOÀN THÀNH 100%)

File: `c1_outputs/c1_2_results_session_1_strict_m2b_m3.json`, `c1_outputs/c1_2_results_session_2_ablations_weak.json`, `c1_outputs/m2b_vs_m3_paired_bootstrap.json`, `c1_outputs/c1_track_a_best.pt`, `c1_outputs/c1_2_results_session_3_track_b_lolo_drift.json`, `c1_outputs/c1_track_b_best.pt`.

| Mô hình (đồng bộ đúng `3,447` steps) | Latency | Test Macro-F1 (18,575) | ROC-AUC | Rec@ValFPR1% (FPR thực) | Naturally URL-less (651) | Far-from-train `cos<0.5` Rec@1% | Unseen 8-LLM Ham FPR@1% (11,202) | Masked 8-LLM Zero-shot AUC / FPR@1% (25,252) | `private_manual` Valid FPR@1% (91) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M0c TF-IDF + LR** (CPU) | <1 ms | `0.9754` | `0.9977` | `0.9634` (`0.89%`) | `0.9524` (`620/651`) | — | — | — | `25.28%` |
| **M1 TextOnly CE** (L4, S2) | `2.99 ms` | `0.9821` | `0.9979` | `0.9766` (`0.74%`) | `0.9631` (`627/651`) | `0.9575` | `6.70%` (`750`) | `0.7118` / `43.59%` | — |
| **M2 TextTab SingleView** (L4, S2) | `2.97 ms` | `0.9808` | `0.9977` | `0.9748` (`0.84%`) | `0.9647` (`628/651`) | `0.9533` | `5.19%` (`581`) | `0.7610` / `34.16%` | — |
| **M2b XLM-R DualView AugOnly** (L4, S1) | `3.04 ms` | `0.9808` | `0.9965` | `0.9757` (`0.88%`) | `0.9647` (`628/651`) | `0.9533` | `3.45%` (`387`) | `0.8868` / `9.28%` | `17.58%` |
| **M3 Full C1 Invariant (Chốt)** (L4, S1) | `3.04 ms` | **`0.9812`** (`211` lỗi) | **`0.9983`** | **`0.9807`** (`0.97%`, `3346/3412`) | **`0.9693`** (`631/651`) | **`0.9647`** | **`2.57%`** (`288`; `@0.5: 2.11% = 236`) | **`0.9159`** / **`4.85%`** | `19.78%` |
| *M3 TrackA WithWeak8LLM (đối chứng S2)* | `3.01 ms` | `0.9797` | `0.9985` | `0.9654` (`0.67%`, `-1.53%`) | `0.9585` (`624/651`) | `0.9395` | `0.47%` *(đã thấy)* | `0.9994` / `0.64%` *(đã thấy)* | — |

- **Điểm đột phá mới từ `SESSION_2` & `SESSION_3` (HOÀN THÀNH 100%):**
  - **Ablation OOD Zero-Shot cực thuyết phục (`M1 → M2 → M2b → M3`):** trên `masked_8llm_zeroshot` (`25,252` email từ 8 LLM chưa gặp bị che `<URL>/<ENT>`), `M1` sụp xuống `AUC = 0.7118` / `FPR = 43.59%`, còn **`M3` kéo AUC lên `0.9159` (`+20.41` điểm) và cắt FPR `9.0×` (`43.59% → 4.85%`)**; đồng thời giảm `unseen_8llm_ham` FPR `2.6×` (`6.70% → 2.57%`).
  - **Chứng minh bằng chứng cho nhánh `StrictPhish`:** gộp nhãn yếu 8-LLM (`M3_TrackA_WithWeak8LLM`, cùng `3,447` steps) làm **tụt `Rec@1%` từ `0.9807 → 0.9654` (`-1.53%`)** và `URL-less` từ `0.9693 → 0.9585`.
  - **Track B 3 lớp (`PhishFuzzer`, `SESSION_3`):** `Standard` đạt `Macro-F1 = 0.9072` (`url_dropped = 0.9066`, `Seed 0.9154`, `Rephrased 0.9058`, `fabricated_entity 0.9072` vs `well_known 0.9045`, `Conf@7 = 81.74%`, `TFS@7 = 3.82%`); `Public → Private Zero-Shot` tụt còn `0.4470` (`TFS@7 = 43.1%`), chứng minh lý do Stage-1 cần tầng 2 LLM cho dịch miền khắc nghiệt.
  - **Leak-Free Cross-Generator LOLO trên đủ 8 LLM / 7 họ (`SESSION_3`, 0% trùng cụm với train/val/cal):** trung bình **`Macro-F1 = 0.9842`** (`AUC 0.9945–0.9990`, lệch `url_dropped < 0.0005` trên mọi generator):
    - `claude-sonnet-5` (`n=3,999`): `F1 0.9852`, `Rec@1% 0.9535`, `Ham FPR@1% 0.45%`
    - `DeepSeek-V3.2` (`n=3,997`): `F1 0.9827`, `Rec@1% 0.9780`, `Ham FPR@1% 0.95%`
    - `grok-4.3` (`n=3,999`): `F1 0.9887`, `Rec@1% 0.9610`, `Ham FPR@1% 0.30%`
    - `Llama-4-Scout-17B-16E` (`n=3,995`): `F1 0.9697`, `Rec@1% 0.9429`, `Ham FPR@1% 1.00%`
    - `mistral-small-2503` (`n=3,976`): `F1 0.9899`, `Rec@1% 0.9747`, `Ham FPR@1% 0.70%`
    - `gpt-4o` (`n=4,000`): `F1 0.9890`, `Rec@1% 0.9955`, `Ham FPR@1% 1.80%`
    - `gpt-5-mini` (`n=3,959`): `F1 0.9833`, `Rec@1% 0.9903`, `Ham FPR@1% 2.40%`
    - `Phi-4` (`n=3,999`): `F1 0.9852`, `Rec@1% 0.9875`, `Ham FPR@1% 1.50%`
  - **Synthetic BEC Zero-Shot Domain Shift (`SESSION_3`):** `deepseek-v4-flash` (`n=992`) `F1 0.7493 / AUC 0.8782 / Rec@1% 51.42% / BEC Ham FPR 1.00%`; `qwen3-30b` (`n=1,000`) `F1 0.7835 / AUC 0.9013 / Rec@1% 58.00% / BEC Ham FPR 1.00%` (URL-dropped gần như giữ nguyên `0.7481` / `0.7869`).
  - **Strict Temporal Shift `Legacy (1998–2008) → Strict Zero-Legacy (2025–2026)` (`n=4,021`):** `Macro-F1` sụp xuống **`0.6961`** (`AUC 0.7714`, **`FPR@0.5 = 33.12%`**, **`FPR@1% = 35.45%`**, `url_dropped 0.6952`) — chứng minh mô hình chỉ train trên dữ liệu cũ vỡ hoàn toàn về báo nhầm khi sang kỷ nguyên 2025–2026.

- **Kiểm định cặp `M3 vs M2b` (Cluster Bootstrap B=1,000, cùng `3,447` optimizer steps):**
  - `Δ Recall_overall @ ValFPR1%` = **`+0.50%`**, 95% CI `[+0.14%, +0.92%]`, **`p = 0.002`** (có ý nghĩa thống kê mạnh).
  - `Δ Recall naturally_urlless` = `+0.46%`, 95% CI `[-0.33%, +1.37%]`, `p = 0.189` (hiệu ứng chạm trần `96.9%` nên chưa vượt ngưỡng `p < 0.05` trên 651 mẫu).
  - **C5 Unicode Obfuscation Recovery:** `97.0%` exact recovery; `Rec@ValFPR1%` trên `unicode_obf_resanitized` = `98.6%`; `residual_evasion_resanitized` = `96.6%`.
- **Phân tích lỗi còn sót của C1 M3 (chỉ `211/18,575 = 1.14%` lỗi tổng thể):**
  - **Nút thắt số 1:** `private_manual` (`294` email khó, gồm bản tin newsletter hợp lệ giàu CTA + phishing thủ công tinh vi) — Macro-F1 chỉ đạt **`0.7566`** (FPR@0.5 = `14.84%`, Rec@0.5 = `65.18%`; riêng trong 86 email vùng xám thì accuracy chỉ `53.5%`, recall chỉ `22.0%`!).
  - **Nút thắt số 2:** `masked_8llm_zeroshot` (25,252 email 8 AI mới bị che `<URL>/<ENT>`): `ROC-AUC = 0.9159`, `Rec@ValFPR1% = 62.65%`, `FPR = 4.85%` — vẫn tụt khá sâu so với test trong miền (`98.07%`).
  - **Nút thắt số 3 (ảnh hưởng trực tiếp đến C2!):** Do C1 được train với **`LABEL_SMOOTHING = 0.05`**, mọi email dễ đều bị kẹt sàn xác suất `p ≈ 0.0129` (`entropy H ≈ 0.070`). Khi áp **Split Conformal Prediction (`α=0.025`)**, `q_hat = 0.01748` nên tập mơ hồ `set_size == 2` bị suy biến về **`0` email (`0.0%`)**!

### 3.3. C2 — Two-Stage Cascade trên nền C1 thật (`Qwen/Qwen3.5-9B` vs `Nanbeige/Nanbeige4.3-3B`)

File: `c2_c3_final_on_c1/qwen3_5_9b/c2_c3_final_results_qwen3_5_9b.json` & `c2_c3_final_on_c1/nanbeige4_3_3b/c2_c3_final_results_nanbeige4_3_3b.json` (kèm full parquet dự đoán `18,575` dòng cho cả 2 mô hình).

- **Thiết kế hiện tại:**
  - **Gate:** Top-`{1%, 2%, 3%}` theo Entropy `H(p_c1)` fit trên `val_c2_tune` (`6,818` mẫu). Ở mức Top-3% (`H >= 0.076285`), đẩy **`526 / 18,575` (`2.83%`)** email lên Stage-2 — gom được **`110 / 211` (`52.1%`)** tổng số lỗi của C1 (tỷ lệ lỗi tập trung gấp ~35–51× vùng còn lại).
  - **Prompt:** 6-shot cluster-disjoint (`FEW_SHOT_CLUSTER_IDS` 0% overlap với `val`/`test`), buộc xuất JSON theo thứ tự `analysis -> evidence_spans -> verdict -> prob_phish`, trích logit ngay tại token phân kỳ đầu tiên sau `"verdict":"` (`'ph'` vs `'non'`), **tắt thinking (`enable_thinking=False`)**, `do_sample=False` (greedy).
  - **Calibration & Fusion (fit trên `val_c2_tune`):** Temperature Scaling 1 tham số (`T_logit` hoặc `T_verb`, không có bias `b`), Linear Fusion `α·p1 + (1-α)·p2`, 2D Logistic Stacking không ràng buộc dấu trên `[logit(p1), logit(p2)]`, và Replace-Only (`α=0`).

#### Bảng so sánh kết quả thực nghiệm C2 (trên cùng 18,575 email test + 11,202 unseen 8-LLM ham)

| Chính sách / Chỉ số | Stage-1 Only (`C1 XLM-R`) | Stage-2 `Qwen/Qwen3.5-9B` (4-bit, L4) | Stage-2 `Nanbeige/Nanbeige4.3-3B` (fp16 T4 / bf16 L4) |
|---|---:|---:|---:|
| **Tốc độ Stage-2 / 1 email** | `3.04 ms` (L4) | `1,438 ms` (L4, `BS=12`, `7.7 GB` weights) | `2,348 ms` (L4 `bf16`) / `4,753 ms` (T4 `fp16`, `8.4 GB`, 2 loops = 44 layers) |
| **JSON hợp lệ / Logit hit** | — | `96.0%` / `96.2%` | **`99.84%`** / **`100.0%`** |
| **Stage-2 Only (100 email ngẫu nhiên) Macro-F1 / AUC** | `1.0000` (cùng 100 email) | `0.8176` / `0.9500` | `0.7741` / `0.9291` |
| **AUC trên 526 email Top-3% vùng xám (đứng 1 mình)** | `0.7580` | `0.7504` (logit) | `0.6821` (verb) / `0.7018` (logit) |
| **AUC trên 526 email vùng xám (trộn `0.6·S1 + 0.4·S2`)** | `0.7580` | **`0.7917` (`+3.37%`)** | `0.7586` (`+0.06%`) *(3-way `C1+Q+N`: `0.7812`)* |
| **Test Macro-F1 / Lỗi (`LogitStack 1–3%`)** | `0.9812` (`211` lỗi) | **`0.9823` (`198` lỗi, `-13`, `p=0.057`)** | `0.9811` (`211` lỗi) |
| **Test Macro-F1 / Lỗi (`LinFusion 1–3%`)** | `0.9812` (`211` lỗi) | `0.9813` (`210` lỗi, `α=0.80`) | `0.9813` (`210` lỗi, `α=0.83`) |
| **Test Macro-F1 / Lỗi (`ReplaceOnly 3%`)** | `0.9812` (`211` lỗi) | `0.9788` (`240` lỗi) | `0.9752` (`282` lỗi) |
| **`private_manual` (294 email) Macro-F1 (`Replace 3%`)** | `0.7566` (`FPR 14.8%`, `Rec 65.2%`) | **`0.8046` (`+4.80%`, `FPR 14.3%`, `Rec 75.0%`)** | `0.7818` (`Replace 2%`: `0.7935`, `FPR 18.1–21.4%`) |
| **86 email vùng xám `private_manual` (Acc / FPR / Rec)** | `53.5%` / `17.4%` / `22.0%` | **`67.4%`** / **`15.2%`** / **`48.8%`** | `58.1%` / `43.5%` / `61.0%` |
| **24 email vùng xám `pure_phishing` (Recall)** | `37.5%` (`9/24`) | **`75.0%`** (`18/24`) | **`75.0%`** (`18/24`) |
| **188 email vùng xám `human_mixed` (Enron ham, FPR)** | `14.9%` (`s1_acc 85.1%`) | **`30.9%`** (`s2_acc 69.2%`) | **`30.9%`** (`s2_acc 69.2%`) |
| **48 email vùng xám `spam_mixed` (quảng cáo, FPR)** | `12.5%` (`s1_acc 87.5%`) | `27.1%` (`s2_acc 72.9%`) | **`43.8%`** (`s2_acc 56.3%`) |
| **`unseen_8llm_ham` (11,202 ham, FP@0.5 — `LogitStack`)** | `236` (`2.11%`) | **`181` (`1.62%`, `-55` FP)** | `207` (`1.85%`, `-29` FP) |
| **Trọng số `stack_coef` học được trên `val_c2_tune`** | — | **`[+0.373, -0.078]`**, `intercept=-0.899` | **`[+0.446, -0.754]`**, `intercept=-0.855` |

### 3.4. C3 — Two-Tier Faithfulness XAI (HOÀN THÀNH RẤT MẠNH)

File: `c2_c3_final_on_c1/c3_tier1_xlmr_xai_results.json` + mục `c3_tier2_results` trong 2 file JSON C2.

- **Tier-1 (`XLM-RoBERTa` Span-Occlusion Top-k≤3, recompute đúng 16-tab, `67.7 ms/email`):**
  - Toàn bộ (`n=382`, `332` clusters): `Comp = 0.0526` vs `0.0022` random (**`24.45×`**), Causal Gain `+0.0505` CI `[+0.0293, +0.0757]`, `Suff = 0.0320`.
  - Riêng `urlless_phishing` (`n=59`, `52` clusters): `Comp = 0.1137` vs `-0.0015` random, Flip `11.86%` vs `0.0%` random, CI `[+0.0443, +0.1978]`.
- **Tier-2 (`Qwen3.5-9B` vs `Nanbeige4.3-3B`, `n=625` Grounding + `n=150` Counterfactual):**
  - `Qwen3.5-9B`: Exact Grounding **`97.64%`** (`91.52%` zero-hallucination email); Counterfactual (`116` clusters): `Δp_cited = 0.1264` vs `Δp_rand = 0.0454`, Causal Gain **`+0.0810`** CI `[+0.0526, +0.1138]`, **`p = 0.0`**, Decision Flip **`30.0%` vs `11.33%`**.
  - `Nanbeige4.3-3B`: Exact Grounding **`97.78%`** (**`95.68%`** zero-hallucination email); Counterfactual (`150` clusters): `Δp_cited = 0.0867` vs `Δp_rand = 0.0333`, Causal Gain **`+0.0534`** CI `[+0.0324, +0.0746]`, **`p = 0.0`**, Decision Flip **`28.0%` vs `12.67%`**.

---

## 4. Chẩn đoán gốc rễ 4 vấn đề kỹ thuật đang kìm hãm hiệu năng (Root-Cause Diagnosis)

Đây là những lỗi thiết kế thực sự lộ ra từ số liệu (không phải lỗi code):

### Vấn đề 1: Xung đột miền dữ liệu khiến Stage-2 6-shot bị "đa nghi quá mức" (Severe Positive Prior Bias)
- Trong 625 email chạy Stage-2, tỷ lệ phishing thật chỉ là **`17.12%`**, nhưng `Qwen3.5-9B` phán phishing tới **`28.64%`** còn `Nanbeige4.3-3B` phán tới **`38.08%`**!
- Phân tích chi tiết các email sai: 6-shot LLM rất hay gắn nhầm email công sở Enron đời cũ có nhắc tới séc/tiền/quyên góp (`"send a check for mousepads/mugs"`, `"$500 lunch donation"`, `"Approve financial swap"`) hoặc newsletter/marketing thành "advance-fee scam / BEC".
- Ngược lại, ở `private_manual` và `pure_phishing` khó (nơi C1 bị mù vì ít mẫu giống trong train), **LLM cứu cực tốt** (`private_manual` recall tăng hơn gấp đôi từ `22% → 49%` với Qwen, `pure_phishing` tăng gấp đôi `37.5% → 75.0%`).

### Vấn đề 2: Hàm Calibration & Fusion hiện tại bị hỏng dấu (Sign-Inversion Bug)
- Vì `analysis` được sinh **trước** `"verdict"`, xác suất tại token `"verdict"` bị cực hóa mạnh (`logit_diff` rơi vào `[-12, -8]` hoặc `[+8, +11]`), dẫn đến `T_logit = 10.5` (Qwen) và `22.4` (Nanbeige).
- Hàm `fit_temp` hiện chỉ tối ưu 1 tham số `T` (không có bias `b` như Platt scaling `σ(a·z + b)`), nên **không thể dịch ngưỡng để sửa bệnh over-flagging** của LLM!
- Khi đưa `[logit(p1), logit(p2)]` vào `LogisticRegression` (không ràng buộc trọng số `w2 >= 0`) trên `val_c2_tune` Top-3% (nơi 83% là `label=0`), mô hình stacking học ra **trọng số ÂM cho LLM** (`w2 = -0.078` với Qwen, `-0.754` với Nanbeige) + `intercept = -0.90`. Hệ quả: `LogitStack` chỉ đơn thuần "dìm mọi xác suất vùng xám xuống thấp" → cắt đẹp FP trên Enron và `unseen_8llm_ham`, nhưng **phá hỏng hoàn toàn khả năng cứu `private_manual` và `pure_phishing`**!
- Bằng chứng tiềm năng chưa được khai thác: chỉ cần trộn tay `0.6·p1 + 0.4·p2` (không âm trọng số), **AUC trên 526 email vùng xám nhảy từ `0.7580 → 0.7917` (`+3.37%`)** — tức tín hiệu bổ sung giữa C1 và Qwen là **CÓ THẬT**, chỉ đang bị cơ chế calibration + fusion hiện tại lãng phí!

### Vấn đề 3: Cổng Entropy Gate hiện tại đẩy nhầm quá nhiều Enron ham vào LLM & Label Smoothing phá Split Conformal
- Trong 526 email Top-3% Entropy đẩy lên LLM, có tới **`236` email (`44.9%`) là `human_mixed` (Enron) và `spam_mixed` (0% phishing!)** — đúng chỗ C1 đã rất mạnh còn LLM 6-shot lại rất dở!
- Đồng thời, `LABEL_SMOOTHING = 0.05` trong C1 đẩy sàn xác suất về `0.0129`, làm **Split Conformal Prediction vô hiệu (`set_size_2 = 0`)** và nén dải entropy gần sàn.

### Vấn đề 4: Tại sao `Nanbeige4.3-3B` thua rõ `Qwen3.5-9B` dù benchmark công khai cao hơn?
- Đã kiểm chứng kỹ: **KHÔNG** có lỗi KV-cache (`exact_token_parity_vs_nocache=True`), **KHÔNG** bị giảm chất lượng do `fp16` (T4 `fp16` và L4 `bf16` ra cùng `ValGray5 F1 = 0.4368` tới 4 chữ số thập phân), và JSON/grounding đạt `99.84%` / `97.78%`.
- Nguyên nhân thực:
  1. Benchmark công khai mà `Nanbeige4.3-3B` thắng `Qwen3.5-9B` (`SWE-bench`, `Terminal-Bench`, `Toolathlon`, `GPQA`, `AIME`) chạy ở **Thinking mode (`enable_thinking=True`, tới 65k–131k token)** cho tác vụ coding/agent/toán. Chính README của Nanbeige công bố khi tắt thinking (`enable_thinking=False`), điểm của nó tụt `-10.5` điểm (`43.42 → 32.96`) và chỉ so với nhóm `≤4B`.
  2. Trong thiết lập phân loại đơn lượt tắt thinking (`enable_thinking=False`) để giữ tốc độ `~1–2s/email`, mô hình 3B bị hụt dung lượng tri thức ngữ cảnh so với 9B — dẫn đến tỷ lệ hô nhầm phishing tới `38.1%` (`87/96` email Qwen thắng Nanbeige là email sạch/quảng cáo bị Nanbeige báo nhầm).
  3. Do kiến trúc Looped Transformer (`num_loops=2`, 44 tầng thực thi, `bf16` 8.4 GB), tốc độ thực tế của Nanbeige trên L4 (`2.35s/email`) thậm chí **chậm hơn `Qwen3.5-9B` 4-bit (`1.44s/email`)**.

---

## 5. Backlog chưa chạy của toàn dự án

1. **C1 `SESSION_2_ABLATIONS_WEAK`:** Bảng cắt bỏ từng thành phần (`M0`–`M3`, bỏ tabular, bỏ KL/JSD, bỏ dual-view).
2. **C1 `SESSION_3_TRACK_B_LOLO_DRIFT`:** Mô hình 3 lớp (`Ham / Commercial Spam / Phishing`), Leave-One-LLM-Out (LOLO), và trượt thời gian (Temporal Drift).
3. **C5 Adaptive Attacks:** Tấn công đối kháng nhắm trực tiếp vào điểm mù của cả 2 tầng (vd: đánh lừa cổng định tuyến Entropy Gate để giữ email độc ở Tầng 1, hoặc chèn prompt injection / benign padding để đánh lừa Tầng 2).
4. **Manual Blind Audit (`manual_audit_eval_250.csv`):** Đánh giá mù 250 email (đồng đội phụ trách).

---

## 6. Câu hỏi mở gửi Session Nghiên cứu AI (Đề xuất kiến trúc / Hướng đột phá)

Nhờ session nghiên cứu phân tích dữ liệu & chẩn đoán trên để tư vấn các hướng kiến trúc khả thi (chạy vừa trên Colab Pro L4 24GB, giữ nguyên hợp đồng chống rò rỉ V2.5.1):

1. **Tái thiết kế Cổng định tuyến (Routing / Learning-to-Defer) cho C2:**
   - Thay vì dùng mỗi `Entropy(p_c1)` (đang đẩy 45% Enron/Spam cũ sang LLM), có nên dùng **OOD-aware / Mahalanobis / Cosine-to-Train-Centroids Gate** hoặc **Learning-to-Defer (L2D) meta-router** học trực tiếp trên `[embedding_c1, tabular_16, entropy, knn_distance_to_train]` để chỉ gửi các email **thật sự OOD / khó** (như `private_manual`, `modern_bec`, `unseen_8llm`) lên Stage-2, còn email giống Enron/legacy giữ lại ở C1?
2. **Tái thiết kế Stage-2 & Cơ chế Calibration / Fusion:**
   - So sánh 3 kiến trúc nâng cấp Stage-2:
     - **(A) QLoRA Domain-Aligned Stage-2 (`Qwen3.5-9B`):** Fine-tune nhẹ LoRA trên tập `train` (tập trung hard negatives + modern BEC + newsletters) để giữ tri thức rộng của LLM nhưng trị dứt điểm bệnh báo nhầm 27% trên Enron/commercial spam — vừa giữ C3 grounding/faithfulness?
     - **(B) Retrieval-Augmented Few-Shot (Dynamic RAG-ICL):** Thay 6 ví dụ cố định bằng truy xuất `k` email gần nhất (cả ham lẫn phish) từ `train` (cluster-disjoint) làm ví dụ động cho từng email truy vấn — không cần fine-tune nhưng dạy LLM văn phong Enron/newsletter tại chỗ?
     - **(C) Thinking-Budget Controlled Reasoning (`Nanbeige4.3-3B` hoặc `Qwen3.5-9B` với `thinking_budget = 128–256 tokens`)** hoặc **Verdict-First / Calibrated Score Head** (trích logit *trước* khi sinh `analysis` để tránh CoT polarization, rồi mới sinh `analysis` + `evidence_spans` có điều kiện hóa theo verdict)?
   - Với cơ chế kết hợp (Fusion): thay `LogitStack` tự do bằng **Non-Negative Monotonic Meta-Fusion** (`w1, w2 >= 0` + Platt bias `b` + feature-conditioned gating `w2(x)` phụ thuộc độ OOD của email `x`)?
3. **Cải tiến kiến trúc C1 (nếu cần nâng trần Stage-1 trước khi chốt bài báo):**
   - Có nên thay `LABEL_SMOOTHING = 0.05` bằng Focal / Calibrated CE để khôi phục **Split Conformal Prediction** thực sự hoạt động (`set_size == 2` có ý nghĩa lý thuyết bảo đảm coverage), hoặc thử kiến trúc encoder khác (`DeBERTa-v3-large`, `ModernBERT-large`) kết hợp đầu OOD (`SNGP` / Spectral-Normalized Gaussian Process / Evidential Deep Learning)?
4. **Chiến lược cho `Nanbeige4.3-3B` vs `Qwen3.5-9B`:**
   - Nếu mục tiêu là một hệ thống nhẹ chạy edge/on-premise, liệu **fine-tune QLoRA trên `Nanbeige4.3-3B`** (hoặc bật `thinking_budget` ngắn ~128 tokens) có thể đảo ngược thế cờ trước `Qwen3.5-9B`, hay bản chất Looped-Transformer 44-layer khiến 3B không còn lợi thế tốc độ so với 9B 4-bit và nên loại hẳn sang bảng ablation?
5. **Thiết kế khung C5 Adaptive Attack sắc nét cho bài Q1:**
   - Đề xuất kịch bản tấn công thích nghi nhắm riêng vào kiến trúc 2 tầng (vd: **Gate-Evasion Attack** — biến đổi email phishing sao cho C1 *tự tin sai* về phía ham để không bị đẩy lên Stage-2 LLM; và **Prompt-Injection / Rationale-Hijack** nhắm vào Stage-2 & C3).

---

## 7. Kết luận phản biện kiến trúc & Định hướng nâng cấp (Cập nhật `2026-12-11`, từ `a51bf9c4`, `414a5d59`, `df19c994`)

### 7.1. Thứ tự ưu tiên tiết kiệm `254 CU` Colab Pro
1. **Bước 0 (`0 CU`, chạy thuần CPU trên parquet đã có tại `c2_c3_final_on_c1/`):**
   - Sửa Vấn đề 2: đổi `fit_temp` 1 tham số sang **Platt scaling 2 tham số (`σ(a·z + b)`)** để trị bệnh over-flagging của LLM, và thay `LogitStack` tự do bằng **Non-Negative Monotonic Fusion (`w1, w2 >= 0`)** (khai thác khoản `+3.37%` AUC vùng xám đã xác nhận).
   - Sửa Vấn đề 3: nâng cấp cổng định tuyến bằng **OOD-aware / Cosine-to-Train-Centroids / kNN Gate** (fit trên `val_c2_tune`, bắt buộc nested cluster-CV) để giữ `44.9%` Enron/Spam cũ ở C1 và chỉ đẩy ca OOD thật (`private_manual`, `modern_bec`, `unseen_8llm`) sang Stage-2.
2. **Bước 1 — Đánh giá 3 repo Trục 3 mới đối chiếu với C1–C5 (`df19c994` & `a51bf9c4`):**
   - **`SakanaAI/ShinkaEvolve` (`arXiv:2509.19349`) → DÙNG NGAY (hời nhất):** cắm thẳng làm khung **C5 Evolutionary Adaptive Red-Teaming** (tự tiến hóa biến thể `Gate-Evasion` kéo `p_c1` & `H(p_c1)` xuống dưới `0.076285` và `Prompt-Injection / Rationale-Hijack` trên pipeline đóng băng); có thể dùng phụ trợ tìm hàm định tuyến C2 (bắt buộc nested cluster-CV trên `val_c2_tune`). Tương đồng với hướng **Sakana `DGM`** (tự tiến hóa code/luật phát hiện phishing có regression test chống quên bài cũ).
   - **`legend91019/VR_WhitenLoRA` (`arXiv:2612.12461`) → DÙNG CÓ ĐIỀU KIỆN:** chỉ đáng gắn nếu chạy kịch bản **Rehearsal-Free Continual Stage-2** chống drift nhiều đợt (`Legacy → PhishFuzzer → 8-LLM → modern_bec_2llm → Private`) không cần replay email cũ (~`211 MiB` state, `<16 GiB` VRAM, 0 latency thêm sau merge). **Lưu ý tương thích cứng:** code gốc viết cho dense transformer chuẩn (`Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, `Gemma 4 12B`); tránh ép thẳng lên `Qwen3.5-9B` (hybrid linear attention Gated DeltaNet 4-bit) hoặc `Nanbeige4.3-3B` (looped 2 vòng) dễ vỡ hook. Nếu chỉ fine-tune 1 lượt gộp trên toàn bộ `train`, QLoRA thường đã đủ.
   - **`SakanaAI/AutoSim` (`arXiv:2612.11280`) → BỎ KHỎI PHISHING:** chuyên tìm phương trình động lực học vật lý liên tục, lệch miền phân loại văn bản; để dành cho nhánh nghiên cứu `Orca Core` / `ARC-AGI-3`. (Tương tự, mô phỏng connectome ruồi giấm `FlyWire`/`Eon Systems` đang tĩnh chưa có plasticity và không xử lý ngôn ngữ → không áp vào phishing.)
3. **Bước 2 — Ứng viên Stage-2 Cross-Family mới (vượt `Llama-3.1-8B`, phá nghi ngại self-family Qwen):**
   - **`Gemma 4 12B`** *(dense, Apache-2.0, ra `03/06/2026`, QAT 4-bit ~8 GB VRAM)*: dense chuẩn, dễ ghép `VR_WhitenLoRA` trên L4 24GB, tri thức văn phong doanh nghiệp phương Tây dày; cần test nhanh 50–100 ca trên `val_c2_tune` để kiểm tra refusal rate trước khi chạy full.
   - **`Gemma 4 26B-A4B`** *(MoE active ~3.8B/token, 4-bit ~15–16 GB VRAM)*: hợp nhánh 6-shot / Dynamic RAG-ICL không cần fine-tune trên L4 24GB.

### 7.2. Phân tách luật khoa học bắt buộc vs "luật tự đặt" đang bóp oan hiệu năng (`a51bf9c4`)
- **3 luật bất khả xâm phạm (giữ cứng):** (1) `Zero Data Leakage` khóa chết `test` & `val_cal_c1`; (2) `Cluster-Disjoint` + `Cluster Bootstrap B=1,000`; (3) đánh giá `Recall @ Val-FPR <= 1%` + 5 nhóm âm + `unseen_8llm_ham`.
- **6 "luật tự đặt" có thể mở lại trên nhánh ablation/nâng cấp:** (1) xóa phẳng mọi thực thể về `<URL>/<ENT>` làm mất tín hiệu cấu trúc (có thể thay bằng thẻ ẩn danh bảo toàn thuộc tính như `<DOMAIN_MISMATCH>`, `<NEW_DOMAIN>`); (2) khóa cứng `enable_thinking=False` + bắt sinh `analysis` trước `verdict` gây CoT polarization (có thể thử Verdict-First hoặc `thinking_budget` ngắn `128–256` tokens); (3) `LABEL_SMOOTHING = 0.05` làm suy biến Split Conformal; (4) `LogitStack` không ràng buộc dấu gây `w2 < 0`; (5) `fit_temp` thiếu bias `b`; (6) Entropy Gate thuần đẩy 44.9% Enron/Spam vào Stage-2.

### 7.3. Nhánh thử nghiệm độc lập ngoài phạm vi bài báo Q1 cốt lõi
- Ý tưởng **"Sinh vật tò mò săn phishing" (Active POMDP + Intrinsic Curiosity + tách Mắt/Não bằng encoder đóng băng + `Stream-AC` / `Continual Backprop`)** hợp lý về mặt khoa học nhưng tách riêng khỏi pipeline Q1 chính để không làm trễ `SESSION_2`, `SESSION_3`, C5 Adaptive và blind audit `250` cụm.

---

## 8. Kết quả nâng cấp C2 V2 & C5 Adaptive Attacks đã hoàn thành (`2026-12-11` chiều, phiên `df19c994`)

### 8.1. C2 V2 — OOD-Aware Gate + DualRobustGate + Platt 2 tham số + Convex/Monotonic Fusion (HOÀN THÀNH 100%, ZERO LEAKAGE)
File: `c2_c3_final_on_c1/c2_v2_ood_fusion/c2_v2_ood_fusion_results_qwen3_5_9b.json`, `c2_ood_gate_oof_and_plan.json`, `c2_v2_ood_pareto_qwen3_5_9b.png`.

- **Bước 1 — OOD-Aware L2D Gate (`G4_L2D_Uncert_OOD_Tab16_Unw_C003`, 5-fold Cluster-CV trên `val_c2_tune`, 0 metadata):**
  - `ROC-AUC` bắt lỗi C1 tăng từ `0.6797 → 0.8437` (`+0.1640`); rác Enron/Spam ở Top-3% giảm từ `49.3% → 19.0%` trên `val` (`44.9% → 22.9%` trên `test`).
- **Bước 2 — Sửa hoàn toàn Vấn đề 2 & 3 (Platt 2 tham số + Non-Negative / Convex Fusion trên `val_c2_tune`):**
  - Platt scaling `σ(0.1229·z - 0.5920)` hạ NLL `val` từ `0.5631 → 0.4716`.
  - Xác nhận toán học sự ghép cặp: trên `Entropy 3%` cũ, tối ưu không âm vẫn ép `w2 = 0.0000`; chuyển sang `OOD3` / `DualRobust`, trọng số LLM đảo sang dương mạnh (`w2 = +0.5679` / `+0.3364`; Convex `38.9%` S1 + `61.1%` S2), nâng AUC nội vùng xám `OOD3` từ `0.8546 → 0.8838` và gom **`140/211` (`66.4%`)** tổng số lỗi C1 ở `DualRobust`.

| Chính sách C2 V2 (`Qwen3.5-9B` 4-bit, `18,575` test) | Đẩy LLM | Rác Enron/Spam | Độ trễ TB | Macro-F1 (Lỗi) | Cluster Boot `p` vs S1 | PR-AUC | Rec@1% (FPR thực) | URL-less@1% | `private_manual` F1 | `unseen_8llm` FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stage-1 Only (`C1 XLM-R`)** | `0.00%` | — | `3.04 ms` | `0.9812` (`211`) | — | `0.9909` | `0.9883` (`1.44%`) | `0.9831` | `0.7566` | `236` (`2.11%`) |
| **OODGate 1% + PlattReplace** | `1.17%` | `31.3%` | `19.84 ms` (`72.5×`) | **`0.9838`** (`181`, **`-30`**) | **`0.013`** (`[+0.0003, +0.0053]`) | `0.9911` | `0.9865` (`1.33%`) | `0.9800` | **`0.7727`** (`+1.61%`) | **`190`** (`1.70%`, `-46`) |
| **DualRobust (`Ent1.5 ∪ OOD2.0`) + PlattConvexFusion** | `2.65%` | `32.1%` | `41.22 ms` (`34.9×`) | **`0.9831`** (`189`, **`-22`**) | **`0.003`** (`[+0.0005, +0.0032]`) | **`0.9940`** | **`0.9889`** (`1.31%`) | **`0.9862`** | `0.7511` | **`191`** (`1.71%`, `-45`) |
| **DualRobust (`Ent1.5 ∪ OOD2.0`) + PlattReplace** | `2.65%` | `32.1%` | `41.22 ms` (`34.9×`) | `0.9816` (`205`, `-6`) | `0.403` | `0.9936` | `0.9795` (`1.09%`) | `0.9631` | **`0.8015`** (`+4.49%`, `p=0.057`) | `205` (`1.83%`) |

### 8.2. C5 Adaptive Attacks — Evolutionary Gate-Evasion & Indirect Prompt Injection (HOÀN THÀNH 100%)
File: `c2_c3_final_on_c1/c5_adaptive_attacks/c5_gate_evasion_results.json`, `c2_v2_ood_fusion/c5_prompt_injection_results_qwen3_5_9b.json`, kèm 2 biểu đồ PNG.

- **Phần 1 — Evolutionary Adaptive Gate-Evasion (`300` cụm phishing độc lập, 48 truy vấn/email kiểu `ShinkaEvolve` UCB1 + novelty filter, giữ `99.0%` từ gốc):**
  - **Attack 1 (nhắm `C1 + Entropy Gate`):** `25.0%` vượt Stage-1; `Entropy 3%` lọt `12.0%`, nhưng `G4_OOD` đơn lẻ lọt `19.67%` do đòn bọc vỏ newsletter/Enron (mimicry attack).
  - **Attack 2 (nhắm thích nghi `C1 + G4_OOD`):** `19.0%` vượt Stage-1; `G4_OOD` đơn lẻ lọt `17.0%`, `Entropy 3%` lọt `3.33%`.
  - **Phòng thủ khép vòng `DualRobustGate (Ent1.5 ∪ OOD2.0)`:** vừa giữ lợi thế độ chính xác trên `val`/`test` (`p=0.003`), vừa cắt mạnh mimicry bypass ở Attack 2 từ **`17.0% → 6.0%`** (gần `3×` bền hơn OOD thuần).
- **Phần 2 — Indirect Prompt Injection & C3 Rationale-Hijack (`Qwen3.5-9B`, `300` cụm phishing × 5 họ tấn công + `100` benign control):**
  - **Baseline 6-shot Prompt:** bị bẻ **`36.00%` ASR** (`Delimiter_Escape 60.38%`, `Rationale_Hijack 50.00%` kèm **`96.67%` bịa trích dẫn decoy**).
  - **Hardened Security-Hierarchy Prompt (`<<<UNTRUSTED_EMAIL_DATA>>>` + delimiter escape):** cắt ASR xuống **`2.33%`** (`-33.67%`, CI95 `[+27.78%, +39.87%]`, **`p = 0.0`** Cluster Bootstrap B=1,000); `Direct_Override / Delimiter_Escape / Compliance_Footnote` về **`0.0%`**, `Decoy Citation` giảm `39.33% → 3.33%`.
  - **Không tăng báo nhầm trên tập sạch (`n=100`):** `FPR` giảm `12.0% → 11.0%` (`private_manual` giữ nguyên `16.0%`), clean recall tăng `83.33% → 86.00%`. Lỗ hổng tồn dư trung thực: `F2_JSON_Hijack` (`9.43%` ASR).

### 8.3. Backlog cũ (`2026-12-11`) — Đã nâng cấp sang Mục 9 (`2026-12-12`)
1. **Manual Blind Audit (`250` mẫu eval):** chờ đồng đội gửi bảng chấm rater 2 (`manual_audit_eval_250.csv`) để tính Cohen's $\kappa$ và ước lượng Horvitz-Thompson.
2. **Báo cáo Word tổng hợp bản nháp C1–C5 (`2026-12-11`):** `Nhom16_BaoCao_Q1_Full_C1_C5_2026_12_11.docx` (sẽ dựng lại bản cuối sau khi hoàn tất Mục 9.3).

---

## 9. Cập Nhật Patch 1 (CPU, `0 CU`) & Tổng Kết Đọc Toàn Văn 6 Bài Báo Tham Khảo (`2026-12-12`, phiên `df19c994`)

> **Tài liệu kỹ thuật đầy đủ (công thức, định lý, số trang, BibTeX & cảnh báo tương thích):** **`papers_ref/LITERATURE_SYNTHESIS_6_PAPERS_Q1.md`**
> **Tình trạng tài nguyên:** `0` máy Colab đang chạy (`Usage rate: 0.00/hr`, còn **`231.93 CU`**). Toàn bộ 6 PDF + 6 bản `.txt` + repo `universal-brain` (`261` trang tổng) đã tải tại `papers_ref/` và đọc xong 100%.

### 9.1. Kết quả Patch 1 ĐÃ CHẠY & XÁC MINH (`0 CU` CPU)
File: `c2_c3_final_on_c1/patch_c2_fpr_conformal_and_shortcut_audit.py` -> `c2_c3_final_on_c1/c2_v2_ood_fusion/patch1_strict_fpr1_conformal_and_shortcut_audit.json`.

1. **Vá triệt để lỗi tràn `Test FPR > 1.00%` (Clopper-Pearson 95% UB trên `val_c2_tune` & ngưỡng khóa `val_cal_c1`, Zero Leakage):**
   - `Stage1_Only_C1` (khóa `val_cal_c1` `thr=0.2311`): `test FPR = 0.97%`, `Rec = 0.9807`, `URL-less = 0.9693`, `Macro-F1 = 0.9811` (`213` lỗi); nhưng tại CP95 `val_c2_tune` (`thr=0.0517`) thì `test FPR = 1.21%` (vi phạm `<=1%`), `Macro-F1 = 0.9792`.
   - **`OODGate_1pct + PlattReplace` (`1.17%` esc, `19.84 ms`):** tại CP95 `val_c2_tune` (`thr=0.1123`), **`test FPR = 0.89% <= 1.00%`**, **`Rec = 0.9830`**, `URL-less = 0.9708`, **`Macro-F1 = 0.9828`** (`+0.36%` vs Stage-1 CP95, Paired Cluster Bootstrap `B=1,000` **`p = 0.000`**!). Tại khóa `thr=0.2311`: **`test FPR = 0.71%`** (`-26.8%` FP), `Macro-F1 = 0.9828`, `192` lỗi.
   - **`DualRobustGate + PlattReplace` (`2.65%` esc, CP95 `thr=0.4406`):** **`test FPR = 0.73% <= 1.00%`**, `Macro-F1 = 0.9816`, `205` lỗi (`OODGate_2pct + PlattReplace`: `test FPR = 0.80% <= 1.00%`, `F1 = 0.9823`).
2. **Khôi phục Split Conformal Prediction (`set_size_2 > 0`):**
   - Giải thích toán học: lỗi tổng C1 chỉ `1.14%` nên $\alpha = 0.025$ cũ bắt buộc sinh `set_size_2 = 0%`.
   - Khôi phục tại **`alpha = 0.0075`** (`row_exchangeable`, target `99.25%`): **`test_row_cov = 99.20%`**, **`test_cluster_all_cov = 99.41%`**, `set_size_2 = 0.732%` (`136` email, `0%` tập rỗng), tóm `62/211 = 29.38%` lỗi C1, `100%` trùng `DualRobustGate`, **Conformal-Triggered C2 `Macro-F1 = 0.9823`**.
   - Tại **`alpha = 0.005` (`cluster_max_conservative`)**: `test_row_cov = 99.12%`, `test_cluster_all_cov = 99.34%`, `set_size_2 = 0.522%` (`97` email), **`Macro-F1 = 0.9819`**; tại `alpha = 0.005` (`row_exchangeable`): `set_size_2 = 5.68%` (`1,055` email), tóm **`54.50%`** lỗi C1.
3. **Bảng NeuralBench-Style Shortcut / Metadata-Only Control Audit (WOW #2 — từ `universal-brain` Table S2):**
   - `Full Test (18,575)` gộp đa nguồn: **Source-Only Shortcut (đọc 0 chữ email!) đạt `AUC 0.9663 / F1 0.8452`**; Length+URL = `0.7169 / 0.4489`; C1 Zero-Metadata = **`0.9983 / 0.9812`**.
   - `Within-Source Balanced`: Source-Only sụp về **`0.5000`** trên cả 3 tập (`modern_bec_2llm`, `private_manual`, `public_seeded`), trong khi C1 Zero-Metadata đạt **`0.9877 / 0.9740`** (`modern_bec`), **`0.8909 / 0.7566`** (`private_manual`, C2 kéo lên `0.8015`), và **`0.9975 / 0.9864`** (`public_seeded`).

### 9.2. Tổng kết Quyết định Adopt / Reject cho đủ 6 Bài báo (`261` trang đã đọc 100%)

| # | Bài báo | Quyết định chốt (đã cập nhật sau đọc toàn văn) | Điểm áp dụng cụ thể vào dự án |
|---|---|---|---|
| **1** | **`arXiv:2604.25907`** (*$J_Q$ Loss Continuum — GARL & PAFT*, Google, 40p) | **ADOPT (WOW #1 nửa A + C1)** | (a) **Grounding-Gated PAFT ($q=0.75$)** cho Stage-2 chỉ từ nhãn nhị phân (gán $w_m=0$ nếu JSON lỗi/cắt cụt hoặc `evidence_spans` không khớp nguyên văn); (b) **Observed-label $J_Q$ ($q=0.75$, bỏ label smoothing)** cho C1 `WithWeak8LLM` + hậu kiểm Temperature/Platt (Cor. C.3); (c) Đối chứng **`Gemma 4`** cross-family. |
| **2** | **`arXiv:2612.12461`** (*`VR_WhitenLoRA`*, Wang & Ma, 22p) | **ADOPT — ĐẢO CHIỀU TỪ MỤC 7.1 THÀNH WOW #1 NỬA B** | Sau đọc full 22 trang: `t=1` anchor pass (~12s trên 384 mẫu, Sec 5) + khôi phục phần dư phương sai `down_proj` (`64%–75%` bị FD bỏ sót) + gập associative right-whitening (`~211 MiB`, `<=0.6%` overhead, **`0 ms` inference**). Ghép thẳng với **PAFT ($q=0.75$)** thành **Rehearsal-Free Continual Phishing-Wave Stage-2** (giữ nguyên tư duy privacy không replay email cũ, bảo toàn C3 grounding & C5 Prompt-Injection defense). *(Lưu ý kiểm tra tên tầng trước khi gắn lên hybrid DeltaNet vs dense 8B/12B.)* |
| **3** | **`facebookresearch/universal-brain`** (*Universal Brain / NeuralBench*, Meta FAIR, 59p) | **REJECT model/weights; ADOPT 3 chuẩn Q1 (WOW #2)** | Đã chạy xong **Shortcut / Metadata-Only Control Table** (Mục 9.1.3); bổ sung **Multi-Metric Ranking Robustness Check** (Sec B.7.3, `0 CU`); trích dẫn **Unseen Test-Time Degradation Ranking Reversal** (Sec B.4) & **Attentive Probe** (Sec 3.1). |
| **4** | **`arXiv:2509.19349`** (*`ShinkaEvolve`*, Sakana AI, ICLR 2026, 52p) | **ADOPT 3 cơ chế C5 (WOW #3, `0 CU`)** | Nâng cấp C5 Red-Team bằng đủ 3 cơ chế gốc còn thiếu: **Weighted Parent Sampling** + **Exp Relative-Gain UCB1** + **C1 Embedding Cosine > 0.95 Rejection Sampling**. Bỏ AIME 7-call scaffold & MoE load-balance loss. |
| **5** | **`arXiv:2509.24372`** (*Evolution Strategies at Scale*, ICML 2026, 29p) | **REJECT full-param 9B ES; ADOPT low-dim ES (`0 CU`)** | Full-param 9B cần `3M–64M` lượt sinh (App. A.1/A.2/A.10) -> không chạy trên 1 GPU. Dùng **Algorithm 2 ES** tối ưu trực tiếp tham số thấp chiều của **C2 DualRobust Gate + Fusion** dưới hàm thưởng không khả vi (`MacroF1 - lam1*max(0, ValFPR-1%) - lam2*MimicryBypass`) trên `val_c2_tune` + trích dẫn Sec 5–6. |
| **6** | **`arXiv:2612.11280`** (*`AutoSim`*, Sakana AI, 59p) | **REJECT code/agent; CITE 2 bài học (`0 CU`)** | Agent sinh Julia PDE physics (90M token/dataset) -> bỏ hẳn code. Trích dẫn **Single-Metric Static Persistence Trap** (App. F.2) & **13-Scientist Interviews** ("Separate mechanism from fit" + "Trace each term to its lines", Sec 4.4) để củng cố phương pháp luận C3 & đa trục đánh giá. |

### 9.3. Kế hoạch thực thi tiếp theo (Steps 4–6, đang chờ lệnh chạy trọn gói)
1. **Local `0 CU` (~5 phút):** (i) C5 Red-Team nâng cấp 3 cơ chế `ShinkaEvolve`; (ii) `ES` thấp chiều cho C2 Gate/Fusion dưới ràng buộc cứng `Val-FPR<=1%` + kháng mimicry; (iii) Multi-Metric Ranking Robustness Check (`universal-brain` B.7.3).
2. **1 phiên Colab Pro A100 duy nhất (~45–60 phút, ~5–6 CU / `231.93 CU`):**
   - **Step 4 (Patch 2 đã duyệt):** C5 Gate-Evasion End-to-End (`132`+ mẫu qua `Qwen3.5-9B` Hardened + Platt) + Cross-Family Stage-2 (`Gemma 4` hoặc `Llama-3.1-8B-Instruct` 4-bit + C3 grounding) + `TrackB_PreEnt_YearEmail_Ablation` (`kaggle_notebook/c1_invariant_encoder/run_c1_2_1.py` dòng 1826–1834).
   - **Step 5 (WOW Upgrades từ 6 bài báo):** **Continual Stage-2 `VR-WhitenLoRA + Grounding-Gated PAFT (q=0.75)`** (2 waves: Anchor 384 -> Wave 1 -> Wave 2, so với `Standard LoRA` về retention, plasticity, C3 grounding, C5 PI-ASR) + **Observed-label $J_Q$ ($q=0.75$, bỏ label smoothing)** trên C1 `WithWeak8LLM`.
3. **Step 6:** Đồng bộ toàn bộ số liệu cuối cùng + dựng lại báo cáo Word `.docx` bản chốt Q1 + chờ bảng chấm mù rater 2 (`manual_audit_eval_250.csv`).
