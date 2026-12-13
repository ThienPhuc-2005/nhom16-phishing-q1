# YÊU CẦU CHẤM ĐIỂM & PHẢN BIỆN ĐỘC LẬP — ĐỀ TÀI PHÁT HIỆN EMAIL PHISHING ĐA TẦNG (NHÓM 16 / PAPER 1 Q1)

## VAI TRÒ & QUY TẮC CHẤM ĐIỂM
Bạn là **Reviewer / Hội đồng chấm điểm độc lập, khắt khe, không nịnh**. Hãy đọc toàn bộ ngữ cảnh, kiến trúc, giao thức chống rò rỉ, kết quả thực nghiệm (gồm cả **kết quả dương tính lẫn kết quả âm tính/thất bại**) và các hạng mục còn dang dở dưới đây, sau đó chấm điểm thẳng thắn theo **2 hệ quy chiếu tách biệt**:

1. **Thang bài báo khoa học Q1** (mục tiêu: *Computers & Security*, *Expert Systems with Applications*, hoặc *Cybersecurity (Springer)*):
   - Chấm thang **0–10** (kèm trọng số & giải thích gắn đúng số liệu) cho 5 trục:
     1. *Tính mới & Giá trị khoa học (Novelty & Significance)*
     2. *Độ chặt phương pháp & Chống rò rỉ dữ liệu (Methodological Rigor & Leakage Control)*
     3. *Chất lượng thực nghiệm, Thống kê & Đối chứng (Empirical & Statistical Rigor)*
     4. *Độ trung thực khoa học & Định khung kết quả âm tính (Scientific Honesty & Claim Calibration)*
     5. *Khả năng chuyển thành bài báo hoàn chỉnh (Publishability / Readiness)*
   - Chốt phán quyết mô phỏng: **Accept / Minor Revision / Major Revision / Reject** và nêu rõ điều kiện tối thiểu nếu muốn nâng mức.
2. **Thang đồ án chuyên ngành / môn Học máy cho Bảo mật** (sinh viên năm 4): chấm **0–10** kèm nhận xét kỹ thuật.
3. **Bắt buộc chỉ ra 3 danh mục rõ ràng**:
   - **(a)** Những đóng góp thực sự vững, bảo vệ được trước phản biện khó tính.
   - **(b)** Các điểm trừ lớn / lỗ hổng còn tồn tại (tách rõ *fatal flaw* vs *major* vs *minor*).
   - **(c)** Câu tuyên bố nào trong mục "Trục viết Paper 1 dự kiến" là **hợp lệ**, câu nào vẫn **quá đà (overclaim)** cần siết lại.

---

## 1. BỐI CẢNH ĐỀ TÀI & KIẾN TRÚC TỔNG THỂ

- **Bài toán:** Phát hiện email lừa đảo (**Phishing & BEC**, bao gồm email **không chứa URL**, email **do LLM hiện đại sinh ra**, và email **bị ngụy trang bề mặt / tấn công thích nghi**) ở độ trễ production (mili-giây) kèm giải thích có kiểm chứng.
- **Pipeline 4 khối (5 đóng góp C1–C5):**
  `Input Sanitizer (C5) -> Invariant Dual-View Encoder XLM-R + Tab16 (C1) -> OOD/Uncertainty Gate (C2) -> 4-bit Open-Weight LLM Adjudicator + Grounded Evidence Spans (C2 + C3)`
  *(Kiểm định trên khung dữ liệu chống rò rỉ 4 trục C4 và đánh giá tấn công thích nghi C5.)*
- **Phạm vi đã khóa (Scope Freeze cho Paper 1):** Đã cắt bỏ khỏi Paper 1 các nhánh mở rộng (`Low-dim ES`, `VR-WhitenLoRA + PAFT`, `Observed-label J_Q`). Thực nghiệm đã đóng băng để viết bản thảo; tổng ngân sách GPU riêng vòng kiểm toán cuối (Round 4D) là `5.22 CU` trên Google Colab (A100 `4.36 CU` + T4 `0.86 CU`).

---

## 2. DỮ LIỆU & GIAO THỨC CHỐNG RÒ RỈ (C4 — PIPELINE V2.5.1)

- **3 nguồn gốc (~400.604 bản ghi thô sau lọc & kiểm toán):**
  1. **Legacy Multi-Source:** `CEAS_08`, `Enron`, `Ling`, `Nazario`, `Nigerian_Fraud`, `SpamAssassin`.
  2. **Anti-PLUTO Multi-LLM Corpus:** `human_written` (`215.471` benign + `45.547` phish) + `llm_generated` (`17.000` benign + `17.000` phish: 8 LLM viết lại từ seed legacy có bản `masked/` `32.000` dòng + 2 LLM BEC 2026 `deepseek-v4-flash` & `qwen3-30b` không có `masked/`). Đã lọc `46` mẫu LLM refusal (`45` phish + `1` benign).
  3. **PhishFuzzer 2026 (CYBERSEC 2026):** `23.100` email (`3.300` seed năm 2025 + `19.800` biến thể rephrased 2026), 3 lớp (`Phishing / Valid / Spam`), gồm nhánh `Public` (`3.000` seed) và `Private/Manual` (`300` seed).
- **Khử shortcut & chống rò rỉ:**
  - Chuẩn hóa URL/placeholder → `<URL>`, thực thể/email/năm → `<ENT>` (riêng Track B giữ thêm `text_pre_ent` cho ablation `<YEAR>/<EMAIL>`). Gỡ dấu vết nguồn (`enron`, `monkey.org`, `ceas`, MIME headers, mojibake...).
  - Exact conflict purge (`assert == 0`), gom cụm 3 tầng (Exact/MinHash LSH `J >= 0.70`, `Original_ID`, Embedding cosine `>= 0.68` có anti-chaining).
  - **5 split 100% cluster-disjoint (20-fold):**
    - `train`: `74,646` dòng (`49,855` cụm; `train_balanced = 36,769`)
    - `val_dev`: `11,632` (`8,402` cụm; `val_dev_balanced = 6,023`)
    - `val_cal_c1`: `11,971` (`8,395` cụm) — hiệu chuẩn C1
    - `val_c2_tune`: `6,827` (`4,214` cụm) → sau khi loại `3` cụm nằm trong `6` cụm few-shot cố định còn **`6,818` dòng (`4,211` cụm)**
    - `test`: **`18,575` dòng (`12,614` cụm: `3,412` phish, `15,163` neg; trong đó `651` naturally URL-less phishing)**
  - **Tập OOD bên ngoài (loại cả 2 lớp `legacy_seeded_8llm` khỏi `Track A StrictPhish` train):**
    - `unseen_8llm_ham`: `11,202` email ham sạch từ 8 LLM chưa gặp (`10,459` cụm).
    - `masked_8llm_zeroshot`: `25,252` email (`14,050` phish + `11,202` ham từ 8 LLM mới che `<URL>/<ENT>` — chỉ đánh giá cho Stage-1 C1, không có Stage-2 cache).
  - **5 tầng âm tính trên `test` (`15,163` neg):** `human_mixed` (`6,968`), `spam_mixed` (`5,748`), `public_seeded` (`2,110`), `private_manual` (`182`), `modern_bec_2llm` (`155`).
- **Công khai giới hạn dữ liệu & post-hoc:**
  - **Locked-Protocol Post-Hoc Disclosure (Round 4D):** Việc tách 50/50 `val_c2_tune` thành `val_c2_dev` (`3,256` dòng / `2,105` cụm) và `val_c2_thr` (`3,562` dòng / `2,106` cụm), chọn chính sách trong `val_c2_dev`, khóa ngưỡng duy nhất 1 lần trên `val_c2_thr` rồi đánh giá lại `test` diễn ra **sau khi `test` đã từng được quan sát ở Round 3**, nên được công bố minh bạch là **kiểm toán hậu kiểm theo giao thức khóa (locked-protocol post-hoc audit)**, không phải blind prospective holdout lần đầu.
  - Trên đĩa cục bộ kiểm toán sạch `0` trùng cụm và `0` trùng `text_canonical` SHA-256 giữa `val`, `test`, `unseen_8llm_ham`, và `6` cụm few-shot (`tab16` khớp bit `max_abs_diff = 0.0`). Tuy nhiên `train_balanced.parquet` lưu trên Kaggle nên giao seed-cluster giữa `unseen_8llm_ham` với `{train, val_dev, val_cal_c1}` chưa đối soát lại cục bộ (chỉ đối soát với `val_c2_tune` & `test`).
  - **Chưa hoàn tất phần manual audit C4:** Tập kiểm tay mù 2 người `manual_audit_eval_250.csv` (tính Cohen's $\kappa$ & Horvitz-Thompson) đang chờ đồng đội gửi bảng chấm rater 2.

---

## 3. KẾT QUẢ THỰC NGHIỆM ĐÃ XÁC MINH

### 3.1. C1 — Stage-1 Invariant Dual-View Encoder (`XLM-RoBERTa-base` + `Tab16` Zero-Metadata)
- **Cơ chế:** Head-256 + Tail-128 (`384` tokens), Gated MLP cho 16 đặc trưng văn phong/CTA trích 100% từ văn bản sạch (không dùng `sender_domain`/`url_count`/`has_attachments`), Dual-View URL-Invariance Loss ($\mathcal{L}_{\text{CE}}$ 2 view + $\text{SymKL}_{\text{sg}}$ + Cosine alignment; `LABEL_SMOOTHING = 0.05`). Tất cả bản ablation đồng bộ đúng `3,447` optimizer steps.

| Mô hình Stage-1 (`Track A StrictPhish`, ngưỡng khóa trên `val_cal_c1`) | Latency (L4) | Test Macro-F1 (`18,575`) | ROC-AUC | Rec@ValFPR1% (FPR thực) | Naturally URL-less (`651`) | `unseen_8llm_ham` FPR (`11,202`) | `masked_8llm_zeroshot` AUC / FPR (`25,252`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M0c TF-IDF + LR` (CPU) | `<1 ms` | `0.9754` | `0.9977` | `0.9634` (`0.89%`) | `0.9524` (`620`) | — | — |
| `M1 TextOnly CE` | `2.99 ms` | `0.9821` | `0.9979` | `0.9766` (`0.74%`) | `0.9631` (`627`) | `6.70%` (`750`) | `0.7118` / `43.59%` |
| `M2 TextTab SingleView` | `2.97 ms` | `0.9808` | `0.9977` | `0.9748` (`0.84%`) | `0.9647` (`628`) | `5.19%` (`581`) | `0.7610` / `34.16%` |
| `M2b DualView AugOnly` (`λ=0`) | `3.04 ms` | `0.9808` | `0.9965` | `0.9757` (`0.88%`) | `0.9647` (`628`) | `3.45%` (`387`) | `0.8868` / `9.28%` |
| **`M3 Full C1 Invariant` (Chốt)** | `3.04 ms` | **`0.9812`** (`211` lỗi) | **`0.9983`** | **`0.9807`** (`0.97%`) | **`0.9693`** (`631`) | **`2.57%`** (`288`) | **`0.9159`** / **`4.85%`** |
| *`M3 WithWeak8LLM` (đối chứng)* | `3.01 ms` | `0.9797` | `0.9985` | `0.9654` (`-1.53 pp`) | `0.9585` (`624`) | *(đã thấy)* | *(đã thấy)* |

- **Kiểm định cặp `M3 vs M2b` (Paired Cluster Bootstrap `B=1,000`):**
  - `ΔRecall_overall @ ValFPR1%`: **`+0.50 pp`**, 95% CI `[+0.14, +0.92]`, **`p = 0.002`**.
  - `ΔRecall naturally_urlless` (primary endpoint đăng ký trước trên `651` mẫu): **`+0.46 pp`**, 95% CI `[-0.33, +1.37]`, **`p = 0.189`** (**không đạt ý nghĩa thống kê 5%** do chạm trần `96.9%`).
- **Kiểm toán Shortcut (NeuralBench-style):** Trên `test` gộp đa nguồn, mô hình **chỉ đọc tên nguồn (0 chữ email)** đạt `AUC 0.9663 / F1 0.8452`; nhưng trên 3 tập cân bằng nội nguồn (`modern_bec_2llm`, `private_manual`, `public_seeded`), Source-Only sụp về **`0.5000`**, trong khi `C1` zero-metadata đạt `AUC 0.9877 / 0.8909 / 0.9975` (`F1 0.9740 / 0.7566 / 0.9864`).
- **4 trục tổng quát hóa & stress-test (`SESSION_3` + Round 4D `B3`):**
  - **Leak-Free Cross-Generator LOLO (8 LLM / 7 họ, lọc cụm đích khỏi cả `train + val_dev + val_cal_c1`):** trung bình **`Macro-F1 = 0.9842`** (`0.9697–0.9899`, `AUC 0.9945–0.9990`, `|Δ_url_drop| < 0.0005`).
  - **Synthetic BEC Zero-Shot Domain Shift:** `deepseek-v4-flash` (`n=992`) `F1 0.7493 / AUC 0.8782 / Rec@1% 51.42%`; `qwen3-30b` (`n=1,000`) `F1 0.7835 / AUC 0.9013 / Rec@1% 58.00%` (BEC Ham FPR `1.00%`).
  - **Strict Temporal Shift `Legacy (1998–2008) -> Strict Zero-Legacy (2025–2026)` (`n=4,021`):** sụp còn `Macro-F1 = 0.6961`, `AUC = 0.7714`, **`FPR@1% = 35.45%`**.
  - **Track B 3 lớp (`PhishFuzzer`, `3,345` test / `471` template):**
    - Standard (`<ENT>`): `Macro-F1 = 0.9072` (`url_dropped = 0.9066`, `Seed = 0.9154`, `Rephrased = 0.9058`, `Public -> Private zero-shot = 0.4470`).
    - Round 4D `B3` Ablation (`<YEAR>/<EMAIL>` riêng, patched View-2, token parity `10/10`, đơn seed trên T4): `all_canonical` **`Macro-F1 = 0.9150 (+0.78 pp)`**, `all_url_dropped` **`0.9129 (+0.63 pp)`**, Valid→Phish FP giảm `38 → 28`, calibration NLL/Brier/ECE đều tốt hơn. *Giới hạn minh bạch:* độ tụt khi xóa URL nhích `-0.06 → -0.21 pp`, `attachment_reply_phish` giảm `94 → 93/98`, không lưu dự đoán từng dòng nên chưa có CI theo `471` template, và kết quả chỉ áp dụng cho Track B đồng thời gian (không suy sang Track A).

---

### 3.2. C2 — Round 4D Locked-Protocol Cascade (`OODGate_1pct + PlattReplace`, Cross-Family `Qwen3.5-9B` vs `Gemma-4-12B-it`)
- **Giao thức khóa (Round 4D):**
  - Fit `G4` OOD/L2D gate (5-fold Cluster-CV trên `val_c2_dev`, OOF Error AUC `0.8141`) và chọn ứng viên **thuần trên `val_c2_dev`** (`5/5` fold `n_missing = 0`, `n_fallback = 0`): thắng cuộc là **`OODGate_1pct + PlattReplace`** (`esc = 0.952%`, OOF Macro-F1 `0.97546`).
  - Fit Platt 2 tham số trên `n_fit = 33` mẫu mở của `val_c2_dev`: `Qwen3.5-9B` (`nf4_4bit`): `a = 0.029659, b = 0.330712`; `google/gemma-4-12B-it` (`nf4_4bit`, thay `Llama-3.1-8B` bị HTTP 401 thiếu `HF_TOKEN`): `a = 0.007817, b = 0.338754`.
  - Khóa ngưỡng **1 lần duy nhất trên `val_c2_thr`** (`1,916` cụm neg, Exact Binomial `Cluster-CP95` với `k = 11`, `CP95_UB = 0.009485`): `τ_C1 = 0.072410`, `τ_sys = 0.080839` (cả Qwen và Gemma-4; non-circular fallback check `0` sai khác).

#### (a) Kết quả Test & Đối chứng 4 lớp (`18,575` email, `163` lượt mở Gate = `0.878%`)
*(Mọi kiểm định dùng **Stratified Paired Cluster Bootstrap `B=1,000, seed=42`**; báo song song `obs_diff`, 95% percentile CI và `p` centered 2-sided.)*

| Hệ thống / Đối chứng (trên `test = 18,575`) | `τ` | Open / FB | `TP` | `FP` | `TN` | `FN` | `FP ≤ 151` | FPR | Recall | URL-less (`651`) | Macro-F1 | Bất đồng `row_id` vs `Rule A` |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| `C1 @ 0.072410` (Cluster-CP95 riêng C1) | `0.07241` | `0 / 0` | `3,358` | `169` | `14,994` | `54` | **FAIL** | `1.115%` | `0.98417` | `634` (`97.39%`) | `0.98024` | — |
| `C1 @ 0.080839` (cùng `τ_sys`, tách dịch ngưỡng) | `0.08084` | `0 / 0` | `3,356` | `166` | `14,997` | `56` | **FAIL** | `1.095%` | `0.98359` | `634` (`97.39%`) | `0.98032` | — |
| `Rule A` (Always-Phish-When-Open, **0 gọi LLM**) | `0.08084` | `163 / —` | `3,363` | `185` | `14,978` | `49` | **FAIL** | `1.220%` | `0.98564` | `637` (`97.85%`) | `0.97931` | `0` |
| **`Qwen3.5-9B` Locked** (`13/163` JSON parse fail) | `0.08084` | `163 / 13` | `3,363` | `184` | `14,979` | `49` | **FAIL** | `1.213%` | `0.98564` | `637` (`97.85%`) | `0.97940` | **`1 / 18,575`**\* |
| **`Gemma-4-12B-it` Locked** (`2/163` fallback) | `0.08084` | `163 / 2` | `3,363` | `185` | `14,978` | `49` | **FAIL** | `1.220%` | `0.98564` | `637` (`97.85%`) | `0.97931` | **`0 / 18,575`** |

*\*Ca bất đồng duy nhất giữa `Qwen Locked` và `Rule A` (và giữa `Qwen` vs `Gemma-4`) nằm ở `1` email âm tính rơi vào nhóm `13` ca lỗi parse JSON của Qwen nên fallback về `C1` (`pred=0`). So với `Rule B` (Always-Phish-When-Open-Valid), cả Qwen và Gemma-4 có `0 / 18,575` bất đồng.*

- **Bootstrap cặp (Phase 2B):**
  - `Qwen Locked − C1@0.07241`: `ΔRecall = +0.147 pp` (`[0, +0.332]`, `p=0.0799`), **`ΔFPR = +0.099 pp` (`[+0.045, +0.163]`, `p=0.0010`)**, `ΔMacro-F1 = -0.084 pp` (`[-0.186, +0.004]`, `p=0.0749`).
  - `Gemma-4 Locked − C1@0.07241`: `ΔRecall = +0.147 pp` (`p=0.0799`), **`ΔFPR = +0.106 pp` (`[+0.053, +0.169]`, `p=0.0010`)**, `ΔMacro-F1 = -0.093 pp` (`[-0.197, -0.005]`, `p=0.0540`).
  - `Qwen Locked − C1@0.08084`: `ΔRecall = +0.205 pp` (`p=0.0180`), `ΔFPR = +0.119 pp` (`p=0.0010`), `ΔMacro-F1 = -0.092 pp` (`p=0.0619`).
- **5 tầng âm tính (`C1 / Qwen / Gemma` FP):** `human_mixed`: `74 / 78 / 79`; `spam_mixed`: `15 / 16 / 16`; `public_seeded`: `43 / 53 / 53`; **`private_manual (182)`: `29 / 29 / 29 (15.93%)`**; `modern_bec_2llm (155)`: `8 / 8 / 8 (5.16%)`.
- **`unseen_8llm_ham` (`11,202`, `254` mở = `2.268%`):** `C1@0.072 = 371 (3.312%)`, `C1@0.081 = 361`, `Rule A / Qwen / Gemma-4 = 400 (3.571%)` (`0/11,202` bất đồng). Khi lọc sạch seed-cluster trùng `val` & `test` (`10,035` dòng): `C1 = 3.239% (-0.073 pp)`, `Cascade = 3.508% (-0.063 pp)` — loại trừ nghi ngờ rò rỉ làm méo FPR.

#### (b) Phát hiện âm tính cốt lõi (Chứng minh toán học & đối chiếu với năng lực xếp hạng thô trên `149` mẫu mở chung)
- **Nguyên nhân gãy tại điểm vận hành:** Platt scaling fit trên tập mở quá nhỏ (`n = 33`) làm sập hệ số góc (`a = 0.0297` Qwen, `0.0078` Gemma-4). Kiểm tra cận thực nghiệm trên toàn bộ các tập đã đánh giá (`473` lượt mở hợp lệ của Qwen trên 4 tập; `415` lượt của Gemma-4 trên 2 tập): **`min(p2) = 0.4558` (Qwen) và `0.5455` (Gemma-4) >> `τ_sys = 0.080839` → `0` ca `p2 ≤ τ_sys`**. Kết quả là mọi email mở gate trả JSON hợp lệ đều bị cưỡng bức gán `pred = 1` (`149/149` thành `TP=67, FP=82, TN=0, FN=0`, Macro-F1 tập con tụt còn `0.31019`). Ngay cả thử nghiệm chẩn đoán nới Platt lên `n=249` mẫu mở (`a=0.1418`) cũng chỉ giảm `184 → 183` FP vì đa số benign `logit_diff ∈ [-10, -2]` vẫn ứng với `p2 ∈ [0.17, 0.39] > 0.0808`.
- **Đối chiếu năng lực phân biệt thô (Raw Discrimination) trên đúng `149` mẫu mở hợp lệ chung (`98` cụm: `67` pos, `82` neg):**
  - `C1 @ p>0.5`: `TP=44, FP=44, TN=38, FN=23`, `Macro-F1 = 0.54961`, **`ROC-AUC = 0.62823`**.
  - **`Qwen3.5-9B @ logit>0`**: `TP=42, FP=14, TN=68, FN=25`, `Macro-F1 = 0.73003`, **`ROC-AUC = 0.82099`** (`+0.1928 vs C1`, `95% CI [+0.0509, +0.3164]`, **`p = 0.0050`**).
  - **`Gemma-4-12B-it @ logit>0`**: `TP=29, FP=4, TN=78, FN=38`, `Macro-F1 = 0.68394`, **`ROC-AUC = 0.72479`** (`+0.0966 vs C1`, `95% CI [-0.0410, +0.2244]`, **`p = 0.1568` — không đạt ý nghĩa thống kê**; `Qwen − Gemma = +0.0962, p = 0.0110`).
  - Trên `254` mẫu mở `unseen_8llm_ham` (chỉ có lớp âm, không có recall đi kèm): raw FP `C1 = 93` → `Qwen = 68` → `Gemma-4 = 24` (nhưng không chuyển hóa thành lợi ích tại ngưỡng khóa `0.080839`).
- **Độ trễ (Composite Analytical Estimate — KHÔNG phải p99 đo đơn email end-to-end):** kết hợp `C1` cố định `3.04 ms` (L4), Tier-1 XAI `67.70 ms` (L4), và Stage-2 batch trên A100 (`esc = 0.878%`): `classify_only` mean `15.59 ms` (Qwen) / `16.02 ms` (Gemma-4); `with_xai` mean `82.69 ms` / `83.13 ms`; riêng nhánh Stage-2 (`163` mẫu): Qwen mean `1,429.6 ms` (`p95 1,842.6 ms`), Gemma-4 mean `1,479.3 ms` (`p95 2,594.4 ms`).

---

### 3.3. C3 — Two-Tier Faithfulness XAI
- **Tier-1 (`XLM-R` Span-Occlusion Top-k≤3, recompute đúng `Tab16`, `67.7 ms`, `n = 382 / 332` cụm):**
  - Toàn bộ: `Comprehensiveness = 0.0526` vs `0.0022` random (**`24.45×`**, gain `+0.0505`, CI `[+0.0293, +0.0757]`), `Sufficiency = 0.0320`.
  - Riêng `naturally_urlless` (`n = 59 / 52` cụm): `Comp = 0.1137` vs `-0.0015`, Flip `11.86%` vs `0.0%`.
- **Tier-2 (`google/gemma-4-12B-it`, Round 4D, `161` test open hợp lệ):**
  - **Exact substring match rate:** `370 / 374` (**`98.93%`**); tỷ lệ email có `0` span không khớp: `157 / 161` (**`97.52%`**).
  - **Counterfactual Deletion Control** (`100` email hợp lệ đầu tiên theo thứ tự chỉ số test = `60` cụm: `52` phish / `48` neg; đối chứng ngẫu nhiên trong code **chỉ khớp tổng độ dài ký tự `total_del_len`**, **KHÔNG khớp vị trí hay loại token**):
    - Độ lớn vô hướng `|Δlogit|`: `2.8946` (cited) vs `0.9736` (random), tỷ số **`2.973×`**, hiệu **`+1.9210`**, 95% CI `[+0.5427, +3.6259]`, **`p = 0.019`** (flip sau Platt = `0% / 0%`).
    - **Chiều dịch chuyển có dấu xa nhãn gốc** (`21` pred-phish: `-6.158` vs `-1.325`; `79` pred-benign: `+1.009` vs `+0.509`): tổng hợp `+2.0901` vs `+0.6802`, hiệu **`+1.4100`**, 95% CI `[-0.0249, +3.2740]`, **`p = 0.0779`** (**chưa đạt mức ý nghĩa 5%**).
- *(Tham chiếu tiền Round 4D trên `Qwen3.5-9B` & `Nanbeige4.3-3B`, `n=625` grounding / `150` counterfactual: exact match `97.64%` / `97.78%`; `Δp` `+0.0810` / `+0.0534`, `p < 0.001`, flip `30.0%` / `28.0%` vs `11.3%` / `12.7%`.)*

---

### 3.4. C5 — Sanitizer, Indirect Prompt Injection & Adaptive Gate-Evasion E2E
1. **Surface Unicode Sanitizer (`V2.5`):** khôi phục bit-exact `97.0%–98.2%` trên homoglyph/zero-width; `Rec@ValFPR1%` sau sanitize đạt `98.6%` (`unicode_obf`) và `96.6%` (`residual_evasion` không bị NFKC khử).
2. **Indirect Prompt Injection & Rationale-Hijack (`Qwen3.5-9B`, `300` cụm phish × 5 họ + `100` benign control, tiền 4D):**
   - Baseline 6-shot Prompt: **`36.00%` ASR** (`Delimiter_Escape 60.38%`, `Rationale_Hijack 50.00%` kèm `96.67%` decoy citation).
   - Hardened Security-Hierarchy Prompt (`<<<UNTRUSTED_EMAIL_DATA>>>` + escape): giảm ASR còn **`2.33%`** (`-33.67 pp`, CI `[+27.78, +39.87]`, `p < 0.001`), tồn dư trung thực ở `F2_JSON_Hijack` (`9.43%`); benign FPR giảm `12% → 11%`.
3. **Round 4D Adaptive Gate-Evasion E2E (`900` obs = `300` cụm phish × 3 điều kiện đầu vào dưới CÙNG 1 hệ thống khóa `OODGate_1pct + PlattReplace`, `48` queries/email, giữ nguyên mẫu số `300` kể cả `90/300` cụm `no_valid_mutation` có `0` flip):**
   - `atk1_entropy` (`46` mở): Locked Recall = `0.8667` (`ASR = 13.33%`; trên `210` ca đột biến hợp lệ: `19.05%`).
   - `atk2_ood` (`5` mở): Locked Recall = `0.8367` (`ASR = 16.33%`; `atk2 − atk1 = -3.00 pp, p = 0.017`).
   - `atk3_dual_robust` (`2` mở): Locked Recall = `0.9000` (`ASR = 10.00%`; `atk3 − atk2 = +6.33 pp, p = 0.001`).
   - **Giới hạn & phát hiện nghiêm trọng đã đính chính:**
     - `Rule A` khớp `300/300` trên cả 3 điều kiện (tức mọi kết quả locked recall đều là hệ quả của Platt collapse; không tuyên bố phòng thủ `DualRobustGate` vì cả 3 điều kiện chạy trên cùng 1 gate khóa).
     - Ở `atk1_entropy`, trong `45` lượt `TP_open` có **`28/45` lượt `adv_s2_logit ≤ 0`** (bất đồng giữa Qwen thô và C1 trên đầu vào đột biến). Kiểm tra cặp sạch trên đĩa cho thấy chỉ `11/28` có cặp sạch hợp lệ (`8` vốn đã bị Qwen gán benign ngay trên thư gốc, `3` thực sự đảo `clean(+) -> adv(-)`), nên **chỉ phát biểu là bất đồng trên đầu vào đột biến, không gọi là ASR tổng quát**. Cả `5` ca `FN_open` qua 3 đòn nằm trong `3` cụm duy nhất.
     - **Hạng mục duy nhất còn thiếu trước khi khóa bảng C5:** Bảng chấm mù độc lập `30` cặp / `27` cụm (`c5_blind_rater_sheet_30_NO_LABELS.csv`, đánh giá 2 cột `orig_is_valid_phish` và `adv_preserves_phish_intent`) đã xuất xong nhưng hiện **`0/30` dòng được chấm**.

---

## 4. TRỤC VIẾT PAPER 1 DỰ KIẾN (CLAIM BOUNDARIES ĐÃ SIẾT)
Nhóm dự kiến khóa trục bài báo theo đúng kết luận hậu kiểm sau — hãy chấm xem trục này **đủ thuyết phục cho Q1 chưa hay còn lỗ hổng/overclaim nào**:
> 1. `C1` Invariant Dual-View Encoder tạo nền mạnh, triệt tiêu metadata shortcut, cắt `9×` FPR trên `masked_8llm_zeroshot` (`43.59% -> 4.85%`), đạt `0.9842` LOLO trên 8 LLM, và chứng minh sự sụp đổ khi dịch thời gian (`35.45%` FPR) cũng như lợi ích tách `<YEAR>/<EMAIL>` trên Track B đồng thời gian (`+0.78 pp`).
> 2. Trong `149` email khó mở gate chung trên test, `Qwen3.5-9B` nâng raw ROC-AUC từ `0.6282 -> 0.8210` (`+0.1928, p = 0.005`), còn `Gemma-4-12B-it` đạt `0.7248` (`+0.0966`, CI chứa `0`, `p = 0.157`). Tuy nhiên, tại điểm vận hành khóa một ngưỡng (`τ_sys = 0.080839`), cả hai cascade gán `149/149` email là phishing (`Macro-F1 = 0.31019`), `Rule A` (0 LLM) tái tạo `18,575/18,575` nhãn Gemma-4 và `18,574/18,575` nhãn Qwen, và cả 3 hệ đều vượt trần `FP ≤ 151` (`169 / 184 / 185`). **Bài báo đóng khung đây là phát hiện phương pháp luận âm tính (failure-mode analysis):** cải thiện xếp hạng trên tập con mở không tự chuyển thành lợi ích phân loại khi dùng Platt trên tập mở nhỏ (`n=33`) dưới một ngưỡng dùng chung.
> 3. `C3` đạt `24.45×` Comprehensiveness ở Tier-1 và `98.93%` exact substring match + `2.973×` vô hướng `|Δlogit|` (`p = 0.019`; nhưng chiều có dấu `p = 0.0779`, đối chứng random chỉ khớp độ dài) ở Tier-2 Gemma-4.
> 4. `C5` giảm Indirect Prompt Injection ASR `36.00% -> 2.33%` (`p < 0.001`) bằng Hardened Prompt và chỉ ra độ nhạy thực tế của hệ thống trước adaptive gate-evasion / corporate-mimicry (chờ bổ sung tỷ lệ bảo toàn ý định từ bảng chấm mù `30` cặp / `27` cụm).

Hãy bắt đầu chấm điểm chi tiết, phản biện thẳng tay và chỉ ra những chỗ dễ bị Reviewer Q1 đánh rớt nhất.
