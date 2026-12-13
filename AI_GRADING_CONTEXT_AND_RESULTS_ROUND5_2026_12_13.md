# YÊU CẦU CHẤM ĐIỂM & PHẢN BIỆN LẠI (VÒNG 5 — SAU KHI VÁ 6 LỖ HỔNG Q1) — NHÓM 16 / PAPER 1

## VAI TRÒ & QUY TẮC CHẤM ĐIỂM
Bạn là **Reviewer / Hội đồng chấm điểm độc lập, khắt khe, không nịnh** (đã từng chấm bản Round 4D trước đó ở mức **6.8/10 Q1 — Major Revision** và **9.0/10 Đồ án**). Hãy đọc toàn bộ gói ngữ cảnh & kết quả **Round 5 đã cập nhật đầy đủ**, đối chiếu trực tiếp với các lỗ hổng bạn đã chỉ ra ở vòng trước, rồi chấm lại thẳng thắn theo **2 hệ quy chiếu tách biệt**:

1. **Thang bài báo khoa học Q1** (*Computers & Security*, *Expert Systems with Applications*, hoặc *Cybersecurity (Springer)*):
   - Chấm **0–10** (kèm trọng số & giải thích gắn đúng số liệu) trên 5 trục:
     1. *Tính mới & Giá trị khoa học (Novelty & Significance)*
     2. *Độ chặt phương pháp & Chống rò rỉ dữ liệu (Methodological Rigor & Leakage Control)*
     3. *Chất lượng thực nghiệm, Thống kê & Đối chứng (Empirical & Statistical Rigor)*
     4. *Độ trung thực khoa học & Định khung kết quả âm tính (Scientific Honesty & Claim Calibration)*
     5. *Khả năng chuyển thành bài báo hoàn chỉnh (Publishability / Readiness)*
   - Chốt phán quyết mô phỏng: **Accept / Minor Revision / Major Revision / Reject** và so sánh tiến triển cụ thể so với bản Round 4D (`6.8/10`).
2. **Thang đồ án chuyên ngành / môn Học máy cho Bảo mật** (năm 4): chấm **0–10**.
3. **Bắt buộc chỉ rõ 3 mục**:
   - **(a)** Các điểm yếu từ vòng trước đã được vá dứt điểm tới mức nào?
   - **(b)** Còn bất kỳ lỗ hổng *fatal / major / minor* nào sót lại không?
   - **(c)** Câu tuyên bố nào trong bản Abstract & Trục viết mới là **hợp lệ**, câu nào vẫn cần siết thêm?

---

## 0. BẢNG ĐỐI CHIẾU VÁ LỖ HỔNG (ROUND 4D → ROUND 5)

| # | Điểm yếu Reviewer chỉ ra ở Round 4D (`6.8/10`) | Biện pháp vá đã thực thi ở Phase 2C + Round 5 (Xác minh 100% từ đĩa & Colab) | Trạng thái |
|---|---|---|---|
| **1** | **Thiếu blind prospective external holdout** (mọi thử nghiệm Round 4D đều hậu kiểm trên `test 18,575` đã quan sát từ Round 3) | Khóa giao thức trước suy luận bằng SHA-256 (`lock_content_sha256 = a68fa62e...`) và đánh giá **2 tập thực tế bên ngoài xuất bản tháng 10–11/2026 chưa từng chạm tới**: `PhishPLENS` (`755` `.eml` đại học thật, `600` cụm) + `PhishVal v3` (`2,000` EN), **`0` trùng SHA-256** với toàn bộ `134,853` dòng V2.5+unseen. | **ĐÃ VÁ XONG** |
| **2** | **Độ trễ là ước lượng ghép chắp vá** (`3.04 ms` L4 + `67.7 ms` T4 + batch A100), thiếu đo `batch=1` đồng nhất trên 1 GPU | Đo thực tế trên **cùng 1 GPU `NVIDIA L4` (`batch=1`, `torch.cuda.synchronize()`)**: `C1+G4` (`1,000` email), `Tier-1 XAI` (`100` email), `Qwen3.5-9B` (`50` open), `Gemma-4-12B-it` (`50` open), và **E2E 1,000 email phân tầng `0.9%` esc** (`mean / p50 / p95 / p99 / max`). | **ĐÃ VÁ XONG** |
| **3** | **Chưa kiểm toán trùng seed-cluster giữa `unseen_8llm_ham` / `masked_8llm` với `{train, val_dev, val_cal_c1}`** | Đối soát trực tiếp với **đủ cả 5 vai trò Track A** (`train_full 74,646`, `val_dev 11,632`, `val_cal_c1 11,971`, `val_c2_tune 6,827`, `test 18,575`): **`0` dòng / `0` cụm trùng với `train`, `val_dev`, `val_cal_c1`** cho cả `unseen_8llm_ham` lẫn `masked_8llm_zeroshot`! | **ĐÃ VÁ XONG** |
| **4** | **Chưa mổ xẻ lỗi `private_manual` (`29/182 = 15.93%` FP) & `modern_bec_2llm` (`8/155`)** | Hoàn tất phân loại lỗi tất định + phân rã nhánh + độ lệch `tab16`: `29/182` tập trung ở `10/25` cụm (`40%`), **`22/29` (`75.9%`) nằm ở nhánh CLOSED** (`15` thông báo bảo mật tài khoản, `f_cta_credential +1.093`), còn trên `7` FP nhánh OPEN thì `Qwen Dec` cứu `6/7` và `Gemma Dec` cứu `7/7`. | **ĐÃ VÁ XONG** |
| **5** | **Mâu thuẫn hình thức giữa `Cluster-FPR` vs `Row-FPR`, thiếu đối chứng `Two-Thr C1` 0-LLM, và bootstrap `B=1,000` 1 seed** | Hòa giải toán học đầy đủ (`Cluster-CP95` giữ Cluster-FPR `0.744–0.857% ≤ 1%`, còn Row-FPR vượt `1%` vì cụm chứa FP có `9.53` dòng/cụm vs `1.33` trung bình); thêm đối chứng `Two-Thr C1` 0-LLM; nâng toàn bộ bootstrap lên **`B = 5,000 × 3 seeds {42, 123, 2026}`**; xuất 2 file CSV xác minh không chứa text (`test_18575` & `phishplens_755`) + script kiểm định độc lập stdlib. | **ĐÃ VÁ XONG** |
| **6** | **Loãng 5 đóng góp, thiếu 4 hình Q1 camera-ready** | Tái cấu trúc gọn vào 1 trục nhân quả duy nhất (*"When Does an LLM Change the Verdict?..."*, đẩy `C3`, `C5`, `Track B` xuống Appendices A–C) và xuất **4 hình Q1 300 DPI PNG + vector PDF** đã kiểm tra trực quan không đè nhãn. | **ĐÃ VÁ XONG** |
| **7** | **2 bảng chấm tay bởi con người (`c5_blind_rater_sheet_30` `0/30` & `manual_audit_eval_250` rater 2)** | **GIỮ NGUYÊN CHƯA GIẢ MẠO:** tuyệt đối không tự điền nhãn thay người chấm. Đã tách rõ điều kiện sử dụng (chỉ bắt buộc nếu giữ Appendix B C5 hoặc muốn đưa hiệu chuẩn nhãn kiểm tay vào Main Body). | **CÒN CHỜ NGƯỜI CHẤM** |

---

## 1. BỐI CẢNH, ĐỀ XUẤT TIÊU ĐỀ & TRỤC BÀI BÁO MỚI

- **Tiêu đề đề xuất:** *When Does an LLM Change the Verdict? Auditing Selective Phishing Email Detection Under a False-Positive Budget*
- **Cấu trúc bản thảo mới:**
  - **Main Body (§1–§7):** `C4` (làm sạch & kiểm toán chống rò rỉ 5 vai trò) → `C1` (Stage-1 zero-metadata dual-view encoder) → `C2` (kiểm toán quyết định cuối dưới ngân sách FP `≤ 1%`: cơ chế Platt collapse, hòa giải Row vs Cluster FPR, sàn nhánh đóng `unseen_8llm_ham`, taxonomy lỗi `private_manual`, **tái lập tiên nghiệm trên 2 tập blind holdout thực tế 2026**, và hồ sơ độ trễ đồng nhất 1 GPU `NVIDIA L4` `batch=1`).
  - **Appendices A–D:** `A`: Grounded XAI (`C3`); `B`: Prompt Injection & Adaptive Gate-Evasion (`C5`, chờ `30` cặp chấm tay); `C`: Track B 3 lớp (`<YEAR>/<EMAIL>`) & `A3`; `D`: Sổ cái SHA-256 & 2 file CSV xác minh không chứa văn bản email (`test_18575_verification_flags.csv`, `phishplens_verification_flags.csv`).

---

## 2. DỮ LIỆU, KIỂM TOÁN 5 VAI TRÒ & ZERO-OVERLAP (C4 — V2.5.1 + ROUND 5)

- **5 tập Track A StrictPhish 100% cluster-disjoint (123,651 dòng):**
  `train_full = 74,646` (`49,855` cụm; `train_balanced = 36,769`), `val_dev = 11,632` (`8,402` cụm), `val_cal_c1 = 11,971` (`8,395` cụm), `val_c2_tune = 6,827` (`4,214` cụm → loại 3 cụm few-shot còn `6,818` / `4,211` cụm, tách 50/50 thành `val_c2_dev 3,256` & `val_c2_thr 3,562`), `test = 18,575` (`12,614` cụm: `3,412` phish, `15,163` neg; `11,431` cụm thuần âm tính; `651` naturally URL-less phishing).
- **Kiểm toán đủ 5 vai trò (`round5_5role_provenance_audit.json`):**
  - `unseen_8llm_ham` (`11,202` dòng / `10,459` cụm): **`0` trùng `train`**, **`0` trùng `val_dev`**, **`0` trùng `val_cal_c1`**; `284` dòng (`192` cụm) trùng `val_c2_tune`, `883` dòng (`571` cụm) trùng `test` → tập sạch hoàn toàn khỏi cả 5 vai trò là **`10,035` dòng (`9,696` cụm)**.
  - `masked_8llm_zeroshot` (`25,252` dòng / `19,623` cụm): **`0` trùng `train` / `val_dev` / `val_cal_c1`**; `396` dòng trùng `val_c2_tune`, `1,208` dòng trùng `test` → tập sạch cả 5 vai trò là **`23,648` dòng (`18,660` cụm)**.
  - **2 tập External Prospective Holdout đối soát với toàn bộ `134,853` dòng (`Track A 5 roles + unseen`):**
    1. **`PhishPLENS` (`10.5281/zenodo.23579138`, xuất bản `2026-10-22`):** `755` file `.eml` thật (`university`: `495`, `private`: `149`, `crafted`: `111`; `377` phishing, `246` ham, `132` spam; `461` tiếng Ba Lan, `274` tiếng Anh, `20` ngôn ngữ khác; `132` naturally URL-less phishing; `600` cụm). **`0` trùng `text_sha256`**, **`0` trùng `body_sha256`**, `p99 TF-IDF cosine = 0.7361`, chỉ `1/755` (`0.13%`) dòng boilerplate ngắn có `cos ≥ 0.85`.
    2. **`Phishing Validation Emails v3` (`10.5281/zenodo.23954793`, xuất bản `2026-11-04`):** `2,000` email tiếng Anh (`1,000` Safe, `1,000` Phishing; gồm `100` thư hộp thư thật `original_v1` trên `20` cụm và `1,900` mẫu `generated_v3` trên `52` template). **`0` trùng `text_sha256`**, **`0` trùng `body_sha256`**, `max TF-IDF cosine = 0.4790`, **`0/2,000` dòng `cos ≥ 0.70`**.
- **Đính chính kỹ thuật từ đĩa (đã thống nhất):** `Anti-PLUTO` lọc `41` phish + `5` benign = `46` mẫu refusal (`+ 4` mẫu quá ngắn = `50/34,000`); `Track B` test `3,345` dòng (`380` cụm) = `471` template đủ 7 dòng + `8` template mất seed còn 6 biến thể.

---

## 3. KẾT QUẢ THỰC NGHIỆM NỘI BỘ (STAGE-1 C1 & KIỂM TOÁN HẬU KIỂM C2)

### 3.1. Stage-1 `C1` (`XLM-R + Tab16` Zero-Metadata, `3,447` steps)
| Mô hình Stage-1 | Test `@0.5` MF1 (TP/FP) | Test `@val1%` MF1 / Rec / FPR (`TP/FP`) | URL-less (`651`) | `unseen` (`11,202`) `@val1%` | `masked_8llm` (`25,252`) AUC | `masked_8llm` `@val1%` Rec / FPR / MF1 |
|---|---|---|---:|---:|---:|---|
| `M1 TextOnly CE` | `0.9821` (`3337/126`) | `0.9828` / `97.66%` / `0.74%` (`3332/112`) | `96.31%` | `6.70%` | `0.7118` | `75.77%` / `43.59%` / `0.6619` |
| `M2 TextTab SingleView` | `0.9808` (`3335/138`) | `0.9809` / `97.48%` / `0.84%` (`3326/128`) | `96.47%` | `5.19%` | `0.7610` | `71.81%` / `34.16%` / `0.6880` |
| `M2b DualView AugOnly` | `0.9808` (`3328/131`) | `0.9806` / `97.57%` / `0.88%` (`3329/134`) | `96.47%` | `3.45%` | `0.8868` | **`67.43%`** / `9.28%` / **`0.7774`** |
| **`M3 Full C1 Invariant`** | `0.9812` (`3340/139`) | `0.9811` / **`98.07%`** / `0.97%` (`3346/147`) | **`96.93%`** (`p=0.189` vs M2b) | **`2.57%`** | **`0.9159`** | **`62.65%`** / **`4.85%`** / `0.7694` |

- **Trung thực về đánh đổi `M3 vs M2b`:** Trên `masked_8llm_zeroshot`, `M3` tăng AUC (`0.8868 → 0.9159`) và giảm FPR `-4.43 pp` (`9.28% → 4.85%`), nhưng đánh đổi **`-4.78 pp` Recall** (`67.43% → 62.65%`) và `-0.80 pp` Macro-F1 tại ngưỡng `val_cal_c1`. Primary endpoint `naturally_urlless` (`+0.46 pp, p = 0.189`) **không đạt ý nghĩa thống kê 5%**.
- **Tổng quát hóa & kiểm toán shortcut:** Source-only đạt `0.9663` gộp nhưng sụp `0.5000` trên 3 tập cân bằng nội nguồn (trong khi `C1` đạt `0.9877 / 0.8909 / 0.9975`); 8-LLM LOLO đạt `0.9842` Macro-F1; BEC zero-shot đạt `51.4% / 58.0%` Rec@1%; dịch chuyển phức hợp `Legacy -> StrictZeroLegacy (n=4,021 = modern_bec_2llm + phishfuzzer_private_manual)` chịu `35.45%` FPR.

### 3.2. Kiểm toán Quyết định C2 trên Track A Test (`18,575`, `163` open = `0.878%`, `FP ≤ 151`)
| Chính sách (`test = 18,575`) | Nhãn giao thức | `TP` | `FP` | `TN` | `FN` | Lỗi | Row FPR | Cluster FPR (`11,431`) | Recall | Macro-F1 | `FP ≤ 151` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `C1 @ 0.072410` | Locked control | `3,358` | `169` | `14,994` | `54` | `223` | `1.115%` | `0.761%` (`87`) | `98.417%` | `0.98024` | FAIL |
| `C1 @ 0.080839` | Locked control | `3,356` | `166` | `14,997` | `56` | `222` | `1.095%` | `0.744%` (`85`) | `98.359%` | `0.98032` | FAIL |
| `Rule A` (`open -> 1`, **0 LLM**) | Locked 0-LLM | `3,363` | `185` | `14,978` | `49` | `234` | `1.220%` | `0.857%` (`98`) | `98.564%` | `0.97931` | FAIL |
| **`Qwen3.5-9B` Locked** (`13` FB) | Locked primary | `3,363` | `184` | `14,979` | `49` | `233` | `1.213%` | `0.857%` (`98`) | `98.564%` | `0.97940` | FAIL |
| **`Gemma-4-12B-it` Locked** (`2` FB) | Locked cross-fam | `3,363` | `185` | `14,978` | `49` | `234` | `1.220%` | `0.857%` (`98`) | `98.564%` | `0.97931` | FAIL |
| `Two-Thr C1` (`0.081 / 0.5`, **0 LLM**) | *Post-hoc replay* | `3,340` | **`142`** | `15,021` | `72` | `214` | **`0.936%`** | `0.639%` (`73`) | `97.890%` | `0.98094` | **PASS** |
| `Qwen` open `logit > 0` (closed `0.081`) | *Post-hoc replay* | `3,338` | **`115`** | `15,048` | `74` | **`189`** | **`0.758%`** | `0.551%` (`63`) | `97.831%` | `0.98311` | **PASS** |
| `Gemma` open `logit > 0` (closed `0.081`) | *Post-hoc replay* | `3,325` | **`95`** | `15,068` | `87` | **`182`** | **`0.627%`** | `0.464%` (`53`) | `97.450%` | `0.98368` | **PASS** |

- **Hòa giải Cluster-FPR vs Row-FPR:** `Cluster-CP95` **thành công đúng đơn vị thiết kế** (`Cluster-FPR = 0.744–0.857% ≤ 1%`), còn Row-FPR vượt `1%` vì các cụm chứa FP có trung bình **`9.53` dòng/cụm** (gấp `7.2×` mức `1.33` chung).
- **Chứng minh Platt collapse & `149` mẫu mở chung:** Platt fit trên `n=33` cho `a = 0.0297` (Qwen, `ℓ* = -93.12`) và `a = 0.0078` (Gemma, `ℓ* = -354.33`) → `min(p₂) = 0.4558 / 0.5455 >> τ_sys = 0.080839` (`0` dòng hợp lệ bị lật về benign). Trên `149` mẫu mở chung (`67` pos / `82` neg), raw AUC là `C1 0.6282` vs **`Qwen 0.8210 (+0.1928, p = 0.0054–0.0078 ở B=5,000 × 3 seeds)`** và `Gemma 0.7248 (p = 0.1638–0.1734)`.
- **So sánh replay `B = 5,000 × 3 seeds`:** `Qwen logit>0 − Two-Thr C1` giảm `-27` FP (`ΔFPR -0.178 pp, p = 0.0012–0.0016`) và tăng Macro-F1 `+0.217 pp` (`p = 0.0082–0.0120`, chỉ tăng `+2` FN). `Gemma Locked − C1@0.07241` `ΔMF1 = -0.093 pp` dao động quanh ngưỡng `0.05` (`p = 0.0492–0.0546`, ghi nhận borderline).
- **Sàn nhánh đóng trên `unseen_8llm_ham` (`disjoint_all_5_roles = 10,035` dòng / `9,696` cụm, `229` open):** Riêng nhánh CLOSED đã tạo **`123` FP (`1.226%` Row / `1.238%` Cluster)** — vượt trần `1%` bất chấp mọi LLM nhánh mở (tổng FP: Locked `352 [3.51%]`, `Two-Thr C1` `205 [2.04%]`, `Qwen Dec` `189 [1.88%]`, `Gemma Dec` `147 [1.46%]`).
- **Taxonomy lỗi `private_manual` (`29/182 = 15.93%` FP, `10/25` cụm):** **`22/29` (`75.9%`) nằm ở nhánh CLOSED** (`security_account_notification: 15/68`, `hr_corporate_internal_ops: 5/39`, `other: 5/8`, `billing: 3/16`, `promo: 1/51`; dịch chuyển `tab16` lớn nhất: `f_cta_credential +1.093`, `f_cta_urgency +0.600`). Trên `7` FP nhánh OPEN, `Qwen Dec` cứu **`6/7` (`85.7%`)** và `Gemma Dec` cứu **`7/7` (`100%`)**. Với `modern_bec_2llm` (`8/155` FP, `8/154` cụm): `3` closed / `5` open (`Qwen` cứu `4/5`, `Gemma` cứu `5/5`, `7/8` thuộc `hr_corporate_internal_ops`).

---

## 4. KẾT QUẢ MỚI ROUND 5 — KIỂM ĐỊNH TIÊN NGHIỆM MÙ (BLIND PROSPECTIVE HOLDOUTS) & ĐỘ TRỄ ĐỒNG NHẤT 1 GPU

> **Giao thức tiền đăng ký tuyệt đối:** Khóa toàn bộ trọng số `C1`, `G4 OODGate_1pct`, prompt 6-shot, hệ số Platt, và 12 chính sách trong `round5_prospective_protocol_lock.json` (`lock_content_sha256 = a68fa62ec14a0dc3...`) **trước mọi lượt chạy GPU**. Kiểm định tái lập trên 64 dòng test nội bộ trước khi suy luận holdout đạt **`max|Δp| = 0.001088`**, **`gate_match = 64/64`**. Tỷ lệ trả về hợp lệ Stage-2 trên cả 2 holdout = **`100.0%` (`0` fallback)**.

### 4.1. Holdout Thực tế Chính: `PhishPLENS` (`755` `.eml` thật, Oct 2026, `600` cụm, `80/755 = 10.60%` open)
- **Bất biến URL ngoài miền của `C1`:** `C1 ROC-AUC = 0.9224` vs `URL-dropped ROC-AUC = 0.9222` (`mean|Δp| = 0.00398`, `flip@0.5 = 0.397%`).
- **Trên `80` email mở cổng (`46` phish / `34` neg; `80/80` valid cho cả 2 LLM):** **`C1 ROC-AUC = 0.4600`** (`C1@0.5`: `33 TP, 24 FP, 10 TN, 13 FN`) trong khi **`Qwen3.5-9B = 0.7970`** (`40 TP, 14 FP, 20 TN, 6 FN`) và **`Gemma-4-12B-it = 0.8667`** (`28 TP, 1 FP, 33 TN, 18 FN`).

| Chính sách tiền đăng ký (`PhishPLENS = 755`) | `TP` | `FP` | `TN` | `FN` | Row FPR | Cl-FPR (`288`) | Recall | Macro-F1 | Closed / Open FP | Bất đồng `Rule A` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1 @ 0.080839` | `322` | `58` | `320` | `55` | `15.34%` | `17.71%` | `85.41%` | `85.03%` | `29 / 29` | — |
| `Rule A` (`open -> 1`, 0 LLM) | `324` | `63` | `315` | `53` | `16.67%` | `19.10%` | `85.94%` | `84.63%` | `29 / 34` | `0` |
| **`Qwen Locked`** (`min p₂ = 0.4752`) | `324` | `63` | `315` | `53` | `16.67%` | `19.10%` | `85.94%` | `84.63%` | `29 / 34` | **`0 / 755`** |
| **`Gemma Locked`** (`min p₂ = 0.5455`) | `324` | `63` | `315` | `53` | `16.67%` | `19.10%` | `85.94%` | `84.63%` | `29 / 34` | **`0 / 755`** |
| `Two-Thr C1` (`0.081 / 0.5`, **0 LLM**) | `311` | `53` | `325` | `66` | `14.02%` | `16.32%` | `82.49%` | `84.23%` | `29 / 24` | — |
| **`Decoupled Qwen` (`0.081 / logit>0`)** | **`318`** | **`43`** | `335` | `59` | **`11.38%`** | **`13.19%`** | **`84.35%`** | **`86.48%`** | `29 / 14` | — |
| **`Decoupled Gemma` (`0.081 / logit>0`)** | `306` | **`30`** | `348` | `71` | **`7.94%`** | **`8.33%`** | `81.17%` | **`86.58%`** | `29 / 1` | — |

- **Stratified Cluster Bootstrap (`B = 5,000 × 3 seeds {42, 123, 2026}`, `600` cụm):**
  - `Qwen/Gemma Locked − C1@0.081`: **`ΔFPR = +1.32 pp` (`p = 0.0288–0.0322`)** → tái lập tiên nghiệm tác hại fail-open!
  - `Decoupled Qwen − Qwen Locked`: **`ΔFPR = -5.29 pp` (`p = 0.0002`)**, **`ΔMF1 = +1.85 pp` (`p = 0.0068–0.0072`)**.
  - **`Decoupled Qwen − Two-Thr C1` (0 LLM):** **`ΔFPR = -2.65 pp` (`p = 0.0026–0.0042`)**, **`ΔRec = +1.86 pp`**, **`ΔMF1 = +2.25 pp` (`p = 0.0014–0.0022`)** → thắng trội Pareto tuyệt đối so với đối chứng 0-LLM!
  - **`Decoupled Gemma − Two-Thr C1` (0 LLM):** **`ΔFPR = -6.08 pp` (`p = 0.0002`)**, **`ΔMF1 = +2.35 pp` (`p = 0.0096–0.0106`)** (open FP giảm `34 -> 1`, giảm `97.1%`!).
- **Phân nhóm `PhishPLENS`:** `ham` thuần (`246`): `Locked 11.79% → Qwen Dec 7.72% → Gemma Dec 7.32%`; `spam` thuần (`132`): `Locked 25.76% → Qwen Dec 18.18% → Gemma Dec 9.09%`; tiếng Ba Lan zero-shot (`461`): `TwoThr MF1 84.46% → Qwen Dec 87.55% → Gemma Dec 88.04%`; naturally URL-less phishing (`132`): `TwoThr 77.27% → Qwen Dec 80.30%`.
- **Giới hạn trung thực:** Sàn FP nhánh đóng trên tập OOD đa ngữ thực tế này là `29/378` (`7.67%`) — tái lập tiên nghiệm luận điểm rằng Stage-2 chỉ cắt được FP nhánh mở (`34 -> 1`), không thể tự kéo tổng FPR xuống `≤ 1%` khi Stage-1 lệch phân phối mạnh ở nhánh đóng.

### 4.2. Holdout Tiếng Anh Thứ cấp: `PhishVal v3` (`2,000` EN, Nov 2026, `72` cụm, `168/2,000 = 8.40%` open)
- **Trên `168` email mở cổng (`150` pos / `18` neg):** `C1 AUC = 0.6019` (`73 TP, 8 FP`) vs **`Qwen AUC = 0.9902`** (`147 TP, 0 FP`) và **`Gemma AUC = 1.0000`** (`138 TP, 0 FP`).
- **Toàn tập `2,000`:** `Locked` khớp `Rule A` `2,000/2,000` (`FPR 2.60%, MF1 75.43%`); `Two-Thr C1` (`FPR 1.60%, Rec 47.90%, MF1 71.32%`); **`Decoupled Qwen` đưa Row-FPR về `0.80% ≤ 1%` (`0/18` open FP, `Rec 55.30%`, `MF1 76.10%`, `ΔMF1 vs Two-Thr +4.78 pp, p = 0.0002–0.0004`)**; **`Decoupled Gemma` đạt `FPR 0.80% ≤ 1%`, `MF1 75.57%` (`+4.25 pp, p = 0.0002–0.0006`)**.
- **Nhánh thư hộp thư thật `original_v1` (`100` mẫu, `20` cụm):** `C1@081 MF1 84.1% (FPR 15.6%)` → `Locked 82.0% (18.2%)` → `Two-Thr C1 87.0% (10.4%)` → **`Decoupled Qwen & Gemma đều đạt MF1 93.2% (FPR 5.2%, Rec 95.7%)`**.

### 4.3. Độ trễ Wall-Clock Đồng nhất 1 GPU (`NVIDIA L4`, `batch = 1`, `torch.cuda.synchronize()`)
| Thành phần / Cascade E2E (`NVIDIA L4`, `batch = 1`) | `n` | Mean (ms) | `p50` (ms) | `p95` (ms) | `p99` (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Stage-1 `C1 + G4 Gate` | `1,000` | **`20.10`** | `18.33` | `33.48` | `42.97` | `63.12` |
| Tier-1 Span-Occlusion XAI (`≤16` spans) | `100` | **`38.25`** | `40.84` | `61.76` | `67.46` | `77.47` |
| Stage-2 `Qwen3.5-9B` (`nf4_4bit`, open) | `50` | **`5,939.78`** | `5,595.54` | `7,852.27` | `10,121.84` | `11,521.24` |
| Stage-2 `Gemma-4-12B-it` (`nf4_4bit`, open) | `50` | **`8,776.18`** | `8,343.15` | `10,429.70` | `14,698.01` | `18,630.40` |
| **E2E `Qwen` Classify-Only** (`0.9%` esc) | `1,000` | **`71.69`** | `18.35` | `35.41` | **`59.04`** | `8,122.70` |
| **E2E `Qwen` + XAI** (`0.9%` esc) | `1,000` | **`109.70`** | `61.58` | `84.11` | **`108.14`** | `8,122.70` |
| **E2E `Gemma-4` Classify-Only** (`0.9%` esc) | `1,000` | **`99.74`** | `18.35` | `35.41` | **`59.04`** | `10,176.58` |
| **E2E `Gemma-4` + XAI** (`0.9%` esc) | `1,000` | **`137.75`** | `61.58` | `84.11` | **`108.14`** | `10,176.58` |

---

## 5. PHỤ LỤC (APPENDICES A–C) & 2 CỔNG CHẤM TAY CÒN MỞ

- **Appendix A (`C3` XAI):** Tier-1 occlusion `24.45×` Comprehensiveness (`0.0526` vs `0.0022`, gain `+0.0505`; `67.71 ms` T4 cũ / `38.25 ms` L4 mới); Tier-2 Gemma-4 `370/374` (`98.93%`) exact substring, `100` cặp đối chứng `|Δlogit| +1.9210 (2.973×, p=0.019)`, chiều có dấu `+1.4100 (p=0.0779 — không đạt 5%)`, `0%` flip sau Platt.
- **Appendix B (`C5` Prompt Injection & Evasion):** Pre-4D Hardened Prompt giảm 5-family ASR `36.00% -> 2.33%` (`p < 0.001`, benign `12 -> 11`); Round 4D E2E (`300` cụm × 3 đòn) khớp `Rule A` `300/300`, mọi FN nằm ở nhánh đóng (`40/49/30`), bất đồng `28/45` trên đột biến (`3/11` đảo thực sự từ sạch); **còn chờ người chấm `c5_blind_rater_sheet_30_NO_LABELS.csv` (`0/30`)**.
- **Appendix C (`Track B` & `A3`):** `<YEAR>/<EMAIL>` tách trên `3,345` dòng (`+0.7844 pp` đơn seed T4, không suy sang Track A); `A3` (`n=4 < 10`, chỉ bảng thô).
- **2 cổng chấm tay còn mở (chưa giả mạo):** (1) `c5_blind_rater_sheet_30_NO_LABELS.csv` (`0/30`, chỉ bắt buộc nếu giữ Appendix B C5); (2) `manual_audit_eval_250.csv` rater 2 (tùy chọn nếu Main Body giới hạn trên nhãn gốc nguồn).
- **Tái lập & Hình ảnh Q1:** Đã hoàn tất 4 hình Q1 300 DPI PNG + vector PDF (`fig1`–`fig4`), 2 file CSV xác minh 0-text (`test_18575_verification_flags.csv`, `phishplens_verification_flags.csv`), và script kiểm định độc lập `kiem_tra_so_lieu_Nhom16.py`.

---

## 6. TRỤC TUYÊN BỐ MỚI CỦA PAPER 1 (ĐỀ NGHỊ REVIEWER PHẢN BIỆN & CHẤM ĐIỂM LẠI)

> 1. **Cơ chế phương pháp luận (Mechanism):** Trong cascade phát hiện phishing dưới ngân sách `FPR ≤ 1%`, việc khớp Platt scaling trên tập mở nhỏ (`n=33`) rồi áp chung một ngưỡng `τ_sys` (`Cluster-CP95`) làm sập hệ số góc (`ℓ* = -93.1 / -354.3`), biến cả hai LLM lớn (`Qwen3.5-9B`, `Gemma-4-12B-it`) thành luật hằng `Rule A` (0 LLM) ở cả tập nội bộ (`18,574–18,575/18,575`) lẫn hai tập thực tế bên ngoài (`755/755` và `2,000/2,000`), bất chấp năng lực phân biệt thô vượt trội trên tập mở.
> 2. **Hòa giải đơn vị đánh giá & trần nhánh đóng:** `Cluster-CP95` giữ chặt Cluster-FPR `≤ 1%` (`0.744–0.857%`) nhưng bội số cụm (`9.53` dòng/cụm FP) làm vỡ Row-FPR; trên cả `unseen_8llm_ham` (`10,035` dòng sạch tuyệt đối 5 vai trò: `1.226%` closed FP), `private_manual` (`22/29` closed FP), và `PhishPLENS` (`7.67%` closed FP), **nhánh đóng của Stage-1 thiết lập một sàn FP mà không LLM Stage-2 nào có thể hạ thấp**.
> 3. **Khắc phục đã chứng minh tiên nghiệm (Prospective Validation):** Việc tách ngưỡng `(τ_closed, τ_open = logit > 0)` được tiền đăng ký bằng SHA-256 trước suy luận giúp cả hai LLM **thắng trội có ý nghĩa thống kê so với đối chứng 0-LLM `Two-Thr C1`** trên hai tập blind 2026 (`PhishPLENS`: Qwen `ΔFPR -2.65 pp, ΔRec +1.86 pp, ΔMF1 +2.25 pp, p=0.0014–0.0022`; Gemma `ΔFPR -6.08 pp, ΔMF1 +2.35 pp, p=0.0096–0.0106`, cắt open FP `34 -> 1`; `PhishVal v3`: kéo Row-FPR về `0.80% ≤ 1%`, `ΔMF1 +4.78 / +4.25 pp, p=0.0002–0.0006`).
> 4. **Tính khả thi hệ thống thực tế (`NVIDIA L4`, `batch=1`):** Ở tỷ lệ mở cổng `0.9%`, độ trễ E2E `p99` vẫn giữ ở mức Stage-1 (`59.0 ms` phân loại / `108.1 ms` kèm XAI), trung bình thực `71.7 ms` (Qwen) / `99.7 ms` (Gemma-4), dù mỗi ca mở cổng đơn lẻ tốn `5.94 s` / `8.78 s`.

Hãy chấm điểm lại chi tiết theo 2 thang (Q1 và Đồ án), đối chiếu từng lỗ hổng đã vá so với mốc `6.8/10` trước đây, và chỉ ra những gì còn cần hoàn thiện trước khi nộp bản thảo.
