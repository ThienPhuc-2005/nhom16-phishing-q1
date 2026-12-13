# HANDOFF_V2_5 — Trạng thái dự án, Quyết định đã khóa & Quy trình phản biện bắt buộc

> **Cập nhật tiến độ tổng hợp:** `2026-12-07` (đồng bộ từ 4 phiên làm việc `7ffe9742`, `50ebb2dc`, `87ba448f`, `b1d6e67d`).
> **Mục đích file này:** Nạp lại toàn bộ ngữ cảnh cho phiên làm việc mới mà không mất bất kỳ phát hiện kiểm toán hay quyết định phản biện nào.
> **Quy tắc làm việc bắt buộc của phiên mới:**
> 1. **KHÔNG chạy full Data Pipeline V2.5 (~24 phút trên Kaggle CPU) trên máy cục bộ.** Trên máy chỉ sửa code + chạy **smoke test ~15 giây** (mẫu nhỏ + unit test assert/schema). Chạy full V2.5 và CPU diagnostics (`M0a..M0d`) trên **Kaggle CPU** (hoặc tải parquet V2.5.1 về chạy `M0a..M0d` ~60s), train C1.2.1 trên **Kaggle GPU T4**.
> 2. **BẮT BUỘC duy trì cổng phản biện chéo (External Model Critique Gate):** Không tự tin mù quáng vào self-check. Phải xuất gói bằng chứng thật (kèm số liệu JSON thực tế / trích đoạn code thật, không chỉ mô tả bằng lời) cho He gửi model phản biện độc lập duyệt trước mỗi bước tốn công/GPU lớn.
> 3. **KHÔNG push lên Kaggle khi He chưa duyệt lệnh push.**
> 4. **KHÔNG gửi file `manual_audit_eval_250_key_PRIVATE.parquet` cho bạn cùng nhóm** (giữ mù 100% cho bước chấm độc lập tính Cohen's $\kappa$).

---

## 0. Bảng Tiến Độ Thực Tế (Cập nhật `2026-12-07`)

| Hạng mục | Trạng thái | Kết quả thật / Sản phẩm đã có | Việc còn lại |
|---|---|---|---|
| **Data Pipeline V2.5.1 (C4 + Nửa đầu C5)** | **HOÀN TẤT (Kaggle CPU `COMPLETE`, v2)** | Chạy `24,2 phút` (`1.451,8s`), peak RAM `4,18 GB / 30 GB`, xuất `50` file (`892,07 MB`), `all_hard_assertions_passed: true`, 0 lỗi. URL: https://www.kaggle.com/code/thienphucnguyenvan/phishing-q1-data-audit-and-leakage-free-splits. Đã tải về cục bộ: `kaggle_out_v2_5/processed_q1/audit_report_v2_5.json`, `lolo_generator_breakdown.csv`, `manual_audit/manual_audit_dev_50.csv`, `manual_audit/manual_audit_eval_250.csv` (+ khóa mật `*_key_PRIVATE.parquet`). | Đóng **Cổng phản biện #2**: chạy `M0a..M0d` (`SESSION_0A_CPU_ONLY_OFFLINE`) trên parquet V2.5.1 và xử lý/báo cáo 2 điểm soi thật (bên dưới) trước khi đốt GPU T4. |
| **C1.2.1 (`XLM-RoBERTa-base` Dual-View Encoder)** | **ĐÃ CODE & SMOKE TEST (CHƯA PUSH GPU T4)** | `kaggle_notebook/c1_invariant_encoder/phishing-q1-c1-invariant-encoder.ipynb` đã vá đủ lỗi vòng 3B (gold hook `one_to_one`, Tong95 cluster threshold, LOLO/URL-diff, `x_num_2` đồng bộ View 2). | Chờ qua Gate #2 (hoặc He duyệt push thẳng) → chạy `SESSION_0` → `SESSION_1` (`M2b` vs `M3`) → `SESSION_2` → `SESSION_3` trên Kaggle T4 → xuất 3 file thật 17 cột cho C2/C3. |
| **C2 (Cascade 2 tầng + Calibrated Fusion)** | **ĐÃ CHẠY THẬT 2 VÒNG TRÊN COLAB T4 (dùng Stage-1 `M0`)** | **Stage-1 `M0`** (`TF-IDF + 16 features + LR`, `T=0,541`, ECE `0,0342 → 0,0029`, test ECE `0,0031`; top `4,76%` entropy gom vùng lỗi gấp `34,3×`). **Vòng 1** (`colab_c2_c3_demo/`, `Qwen3.5-4B` Zero-Shot + Fusion `α=0,70`): `Macro-F1 0,9108`, `ROC-AUC 0,9714` (`18%`: `0,9717`). **Vòng 2** (`colab_c2_c3_strong/`, `Qwen3-8B` 4-Shot rời cụm + Analysis-Before-Verdict + Exact Logit): Cascade 15% vượt Stage-1 (`Macro-F1 0,9122 → 0,9212`, `Non-Qwen 0,8855 → 0,8985`, `Private/Manual OOD 0,7172 → 0,7948`, `Unseen 8-LLM Ham FPR 12% → 2%`, `492,79 ms/email` = nhanh `6,67×` chạy 100% LLM). Đã đóng gói `Nhom16_C2_C3_Qwen3_8B_Colab.ipynb` (6 cells, nhúng sẵn 4 biểu đồ) & `Nhom16_BaoCao_C2_C3_Visual.docx`. | 1) Tăng lên **6-shot** (thêm 2 ca BEC rời cụm từ `val_c2_tune`) để kéo nhánh `modern_bec_2llm` (`59,68%`); 2) Tune lại `α` và `thr@FPR≤1%` trên `val_c2_tune` đầy đủ (`6.827` dòng / `4.214` cụm) sau khi cắm **C1.2.1**; 3) Chạy đối chứng khác họ (`Llama-3.1-8B-Instruct` 4-bit). |
| **C3 (Two-Tier Grounded & Counterfactual XAI)** | **ĐÃ CHẠY THẬT 2 VÒNG TRÊN COLAB T4 (dùng Stage-1 `M0`)** | **Tier-1 (`n=300`, `2,25 ms/email`):** `Comprehensiveness 0,1377` vs `0,0065` ngẫu nhiên (`21,2×`), `Flip 15,67%` vs `2,33%` (`6,7×`), `Sufficiency -0,0382`. **Tier-2 (`Qwen3.5-4B`):** `Exact Grounding 98,00%`, `Counterfactual Causal Gain +0,1326` `[+0,0669, +0,2055]` (`4,03×`), bắt sống lỗi `<ENT>`. **Tier-2 (`Qwen3-8B`):** `Exact Grounding 97,00%`, `Counterfactual Δp 0,2802` vs `0,1634` (`Causal Gain +0,1168`, `95% CI [+0,0258, +0,2416]`, `Flip 40,00%` vs `22,86%`). | Nâng Tier-1 XAI sang `XLM-RoBERTa` (`Captum` IG / Span Occlusion) và chạy lại Tier-2 Counterfactual trên `150–300` ca vùng xám của **C1.2.1**. |
| **Đồng kiểm nhãn mù (`50 dev / 250 eval`)** | **ĐÃ XUẤT FILE — CHỜ 2 NGƯỜI CHẤM** | Đã có `manual_audit_dev_50.csv` (từ `val_c2_tune`) và `manual_audit_eval_250.csv` (mù 100% từ `StrictPhish test`, `99` cụm `naturally_urlless` dương, `0%` trùng `train/val/cal`). | He + bạn cùng nhóm chấm độc lập 4 lớp → đối chiếu tính **Cohen's $\kappa$** & ước lượng Horvitz-Thompson. |
| **Nửa sau C5 (Adaptive Attacks: Gating-Bypass & Indirect Prompt Injection)** | **CHƯA CODE** | Nửa đầu C5 (`Input Sanitizer V2.5.1`) đã chạy xong (`unicode_c5_exact_recovery_rate = 0,97`, `residual_evasion_500` `recovery = 0,0`). | Bạn cùng nhóm dựng `c5_adaptive_attacks.ipynb` chạy trên `300–500` email phishing test (Baseline vs Hardened Prompt & Gating-Bypass) khi ghép C1.2.1 + C2. |

### Số liệu thật V2.5.1 (`audit_report_v2_5.json`) & 2 điểm soi Gate #2
- **Tổng sạch sau accounting (`raw - dropped == kept`):** `233.676` dòng (`Legacy 82.452`, `Anti-PLUTO LLM 33.950`, `Anti-PLUTO Human 94.177`, `PhishFuzzer 23.097`). Refusal thật: `41` phish + `5` benign (+ `4` phish `too_short`). `Anti-PLUTO LLM` `naturally_urlless` thật: `4.960 / 16.955`.
- **Track A `StrictPhish` (`123.651` dòng / `83.480` cụm, 5 vai tách cụm 100%):** `train 74.646` (`49.855` cụm; `train_balanced 36.769`) | `val_dev 11.632` (`8.402` cụm; `val_dev_balanced 6.023`) | `val_cal_c1 11.971` (`8.395` cụm; `9.809` âm / `2.162` dương) | `val_c2_tune 6.827` (`4.214` cụm) | `test 18.575` (`12.614` cụm: `15.163` âm / `3.412` dương).
- **Track A `WithWeak8LLM`:** `+28.842` dòng 8-LLM (`train_balanced = 65.611`), 0 dịch chuyển `StrictPhish`.
- **Track B 3-Class (`PhishFuzzer`):** `train 13.792` / `val_dev 2.598` / `val_cal_c1 2.373` / `val_c2_tune 907` / `test 3.427`; `Pub→Priv`: `train 16.941` / `val_dev 2.035` / `val_cal 1.928` / `test_private_manual 2.097`.
- **Stress sets:** `unseen_8llm_ham_fpr = 11.202`, `masked_8llm_zeroshot = 25.252`, `naturally_urlless_modern = 240`, `naturally_urlless_all = 651`, `att_reply = 98`, `fabricated = 1.437`, `unicode_obf_500 = 500`, `residual_evasion_500 = 500`.
- **2 điểm soi cần đưa vào Gate #2 trước khi train GPU T4:**
  1. **Cosine audit `test` vs `train`:** `anti_pluto_llm` siêu sạch (`p95 = 0,572`, `0/350 ≥ 0,65` trên 30k), nhưng còn cặp `cos = 1,0` trên `legacy` (`1.956/6.443 ≥ 0,65`) & `anti_pluto_human` (`1.439/8.168`) do Tier 3 không nối `Human↔Human` (chỉ dựa MinHash), kèm `90/3.614` `phishfuzzer_rephrased` + `493` cặp bị `anchor_gate` từ chối nối xuyên split.
  2. **Feature leakage nhẹ còn sót trong TF-IDF `StrictPhish`:** token `"utf"` (#12 phish, `+3,56`) và `"713"` (#4 benign, `-3,01`, mã vùng Houston của Enron — đã có LODO & test strata riêng để kiểm soát).

---

## 1. Tài nguyên, Đường dẫn & Tài khoản Kaggle

- **Workspace:** `c:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat`
- **Tài khoản Kaggle:** `thienphucnguyenvan` (`Kaggle CLI 2.2.5`, token tại `C:\Users\atlan\.kaggle\access_token`)
- **3 Dataset đã upload public (`ready`):**
  1. `thienphucnguyenvan/legacy-multi-source-phishing-email-dataset` (cục bộ: `datasets/01-legacy-phishing-emails/`)
  2. `thienphucnguyenvan/anti-pluto-multi-llm-phishing-email-corpus` (cục bộ: `datasets/02-anti-pluto-multi-llm-emails/`)
  3. `thienphucnguyenvan/phishfuzzer-machine-wars-email-dataset-2026` (cục bộ: `datasets/03-phishfuzzer-machine-wars-2026/`)
- **2 Kernel Kaggle (đã khớp `kernel-metadata.json`):**
  1. Data Pipeline V2.5.1 (CPU, `enable_internet: false`, **ĐÃ PUSH & COMPLETE v2**): `thienphucnguyenvan/phishing-q1-data-audit-and-leakage-free-splits` → `kaggle_notebook/phishing-q1-data-pipeline.ipynb`
  2. C1 Encoder C1.2.1 (GPU T4, `enable_internet: true`, `kernel_sources` trỏ đúng kernel #1, **CHƯA PUSH — đợi Gate #2**): `thienphucnguyenvan/phishing-q1-c1-invariant-encoder` → `kaggle_notebook/c1_invariant_encoder/phishing-q1-c1-invariant-encoder.ipynb`
- **Tài liệu & bản bàn giao hiện có trong workspace:**
  - `DE_XUAT_Q1.md` — Bản đề xuất 5 Contribution (đã đồng bộ V2.5/C1.2).
  - `PEER_REVIEW_PACKET.md`, `REVIEWER_REBUTTAL_V2_5_PLAN.md`, `PEER_REVIEW_PACKET_ROUND3_V2_5_CODE.md`, `PEER_REVIEW_PACKET_ROUND3B_FIXES_VERIFIED.md` — Hồ sơ phản biện vòng 1 → vòng 3B.
  - `TEAM_HANDOFF_C2_C3.md` — Hướng dẫn bàn giao & việc tiếp theo cho bạn cùng nhóm (đã cập nhật `2026-12-07`).
  - `colab_c2_c3_strong/BAO_CAO_CHUAN_C2_C3.md`, `colab_c2_c3_strong/Nhom16_BaoCao_C2_C3_Visual.docx`, `colab_c2_c3_strong/Nhom16_C2_C3_Qwen3_8B_Colab.ipynb` — Báo cáo & notebook Colab C2/C3 bản mạnh (`Qwen3-8B`).
  - `ban-giao-ban-cung-nhom/` & `nhom16-phishing-q1-ban-giao-2026-12-07.zip` — Gói bàn giao source code sạch gửi bạn cùng nhóm (đã loại `*_key_PRIVATE.parquet`, `datasets/` thô, và file tạm).
- **Script generator & kiểm toán ở phiên trước (đường dẫn tuyệt đối có thể đọc lại trực tiếp):**
  - `C:\Users\atlan\.gemini\antigravity\brain\50ebb2dc-99ae-4f7e-975c-a3dae14fc062\scratch\build_v2_pipeline_nb.py` (V2.4 generator, 74.7 KB)
  - `C:\Users\atlan\.gemini\antigravity\brain\50ebb2dc-99ae-4f7e-975c-a3dae14fc062\scratch\build_c1_notebook.py` (C1.1 generator, 53.0 KB)
  - `C:\Users\atlan\.gemini\antigravity\brain\50ebb2dc-99ae-4f7e-975c-a3dae14fc062\scratch\red_team_gate.py` (Red-Team Gate 20 kiểm định cho V2.4)
  - `C:\Users\atlan\.gemini\antigravity\brain\50ebb2dc-99ae-4f7e-975c-a3dae14fc062\scratch\kaggle_out_v2\audit_report_v2.json` (báo cáo thực tế V2.4)

---

## 2. Sự thật kiểm toán đã xác minh trên 3 bộ dữ liệu (`400.604` bản ghi thô)

1. **Legacy (`82.486` dòng, 6 CSV):** `Nazario` (`1.565`) & `Nigerian_Fraud` (`3.332`) có `0` ham; cột `urls` ở 4 CSV là cờ nhị phân `{0,1}`; `Enron`/`Ling` bị tách khoảng trắng quanh dấu câu & URL (`20,8%` Enron / `40,2%` Ling); `2` email IMAP `FOLDER INTERNAL DATA` gán `label=1`; `Nazario` row 0 dài `4,6 MB`.
2. **Anti-PLUTO (`261.018` human + `34.000` LLM `preprocessed/` + `32.000` LLM `masked/` + `261.018` human `masked/`):**
   - `seed_idx` là bộ đếm cục bộ theo `(source, label, seed_idx)` nối 1-1 `preprocessed↔masked` (`16.000` benign + `16.000` phishing cho 8 LLM; `100%` human cũng có `masked/`).
   - LLM gồm **2 sub-corpus:** `8 LLM × 2.000/lớp = 32.000` (viết lại từ seed legacy: 91% benign là Enron, ~62% phishing từ `trec07` spam, có `11.295` `[ACTION_LINK]`, có `masked/`) vs `2 LLM × 500/lớp = 2.000` (`deepseek/deepseek-v4-flash`, `qwen/qwen3-30b-a3b-instruct-2507`, kịch bản BEC doanh nghiệp tổng hợp, không có `masked/`, dùng `[URL]` `439` lần).
   - **Refusals:** `46` mẫu = **`45` phishing + `1` benign** → lớp dương còn `17.000 - 45 = 16.955`. Phishing không chứa URL/placeholder = `4.999` (`29,5%`), loại luôn bare domain = `4.591` (`27,1%`).
3. **PhishFuzzer (*CYBERSEC 2026* / bản v1 nộp `26/11/2025`, `23.100` dòng = `3.300` seed + `19.800` rephrased, 3 lớp `Valid/Phishing/Spam`):**
   - Confounding nguồn/năm gần 1-1: `Valid` 90,7% `CEAS_08`+`SA`; `Phishing` 90,1% `Nazario` (`63,5%` Mojibake, `27,7%` `monkey.org`); `Spam` 89,7% newsletter (`73,2%` `unsubscribe`).
   - File JSON gốc trên đĩa (`PhishFuzzer_emails_original_seed_v1.json`) có **`103 Phishing / 102 Valid / 95 Spam = 300`** seed `Manual/Private` (lệch nhẹ so với mô tả `100/100/100` trong paper gốc — phải ghi phiên bản & danh sách `Original_ID`).
   - `2.004/3.300` seed (`60,7%`) trùng Legacy qua MinHash `J≥0,70`; cột `File` chứa nhầm URL `http://` ở `14,3%` seed; baseline TF-IDF+LR tụt từ `0,9175` (Standard) xuống `0,4374` (`Public → Private/Manual`).

---

## 3. Các lỗi thật phát hiện qua 2 vòng phản biện độc lập (BẮT BUỘC SỬA TRONG V2.5 & C1.2)

### A. Lỗi dữ liệu & giao thức (V2.5)
1. **Bẫy mâu thuẫn Spam & bẫy 8-LLM Benign Shortcut trong `Track A-StrictPhish` (CRITICAL):**
   - Vòng 1 phát hiện: `Legacy` + `trec07` + `legacy_seeded_8llm` gán spam thương mại = `1`, trong khi `PhishFuzzer Spam` chấm như `0`.
   - Vòng 2 phát hiện thêm: nếu `Track A-StrictPhish` giữ benign của `legacy_seeded_8llm` (`11.416`) ở lớp `0` nhưng bỏ phishing của `legacy_seeded_8llm` ở lớp `1` → mô hình học shortcut **"văn phong 8-LLM = Benign"** và mẫu số recall 8-LLM = `0`!
   - **Giải pháp đã khóa cho V2.5:**
     - **`Track A-StrictPhish` (nhánh chính — gọi đúng là `source-labeled phishing`, chỉ gọi `verified phishing` cho phần đã qua người kiểm):** Train CHỈ gồm các nguồn có đủ cả 2 lớp sạch: `PhishFuzzer` (`Phishing=1` vs `Valid+Spam=0`, cả seed + rephrased), `modern_bec_2llm` (`deepseek-v4-flash` + `qwen3-30b`, 50/50), và `Legacy/Human` (`Nazario + Nigerian_Fraud = 1` vs Ham `= 0`). **Loại CẢ 2 LỚP của `legacy_seeded_8llm` khỏi tập train StrictPhish** (dùng `legacy_seeded_8llm` benign làm tập Zero-Shot Unseen-LLM Ham FPR Audit độc lập).
     - **`Track A-WithWeak8LLM` (nhánh đối chứng cố định, bỏ chữ "và/hoặc"):** Đúng `StrictPhish` + **CẢ 2 LỚP** của `legacy_seeded_8llm`, huấn luyện với **cùng số bước optimizer**, chấm trên **cùng tập test sạch**, ghi rõ tỷ lệ lấy mẫu 2 lớp.
2. **Chia 5 vai trò độc lập theo `cluster_group_id` (0% giao cụm giữa mọi vai trò):**
   - `train` | `val_dev` (chọn checkpoint/early stopping) | `val_cal_c1` (fit Temperature `T` & ngưỡng `thr@FPR≤1%` của C1) | `val_c2_tune` (bàn giao cho bạn cùng nhóm tune gate `τ/δ` & fusion `α` của C2 — hoặc tạo OOF trong train) | `test` (khóa chết, chỉ chấm 1 lần).
   - **LOLO:** Cố định tập đích `held_out_generator` (giữ 100% mẫu làm mẫu số) và loại mọi `cluster_group_id` họ hàng với nó khỏi **CẢ `train`, `val_dev`, VÀ `val_cal`** (vòng 2 chỉ ra sót `val_cal` là rò rỉ!). Xuất bảng đầy đủ `generator × nguồn seed × nhãn cuối × trạng thái URL` kèm đủ cả 2 cột `n_rows` và `n_clusters`.
3. **Xung đột nhãn sau cả 3 tầng (đã xác minh còn sót `1` cụm ở Track A & `1` cụm ở Track B ở V2.4):**
   - Tách rõ 2 điều kiện: (i) **bản sao exact (`text_sha256` / `body_sha256`) trái nhãn → purge bắt buộc (`assert == 0`)**, (ii) **cặp near-similar (`J≥0,70` hoặc `cos≥0,68`) khác nhãn** (vd hóa đơn thật vs giả mạo) → **giữ chung 1 split + gắn cờ `has_cross_label_neighbor`**, không xóa mù; assert `0` cụm cắt ngang biên split.
   - Kiểm tra cụm lớn (`grp_195049 = 1.283 = 772 human + 424 llm + 61 fuzzer + 26 legacy`, trong đó `772 = 751 nazario + 21` nguồn human khác) & xuất rõ cả 2 điểm cosine (bộ lọc 35k `train_full` vs hậu kiểm 30k `train_balanced`) cho 2 ca biên `1/4.117`.
4. **Cờ URL độc lập & giữ `text_pre_ent`:**
   - Tính trên bản sớm nhất TRƯỚC cắt `20.000` ký tự & trước strip HTML: lưu 6 cột riêng `raw_has_http_or_href`, `raw_has_spaced_url`, `raw_has_bare_domain`, `raw_has_placeholder`, `raw_meta_url_flag`, `raw_provenance_trust` (tránh gộp thành 1 nhãn mất trường hợp vừa có URL thật vừa có placeholder; giữ `unknown` khi nguồn thiếu bằng chứng).
   - Lưu thêm cột `text_pre_ent` (trước khi gộp `<YEAR>`/`<EMAIL>` thành `<ENT>`) cho Track B để sau M3 chạy ablation `<ENT>` vs `<YEAR>/<EMAIL>` trong 10 giây.
5. **Bỏ `imbalance_1:10/1:20` trùng 99,98% mẫu âm (`15.517/15.520`):**
   - Thay bằng Precision chuẩn hóa theo `π` ($\frac{\pi \cdot \text{TPR}}{\pi \cdot \text{TPR} + (1-\pi)\cdot \text{FPR}}$ cho `π=1/11, 1/21`) tính riêng theo từng quần thể âm độc lập.
6. **Manual Audit `300` cụm tách đôi `50 dev / 250 eval`:**
   - Xuất `manual_audit_dev_50.csv` (chỉnh rubric + kiểm tra 50 cặp View 1 / View 2 xem cắt 384 token hay span-mask có làm mất bằng chứng không) và `manual_audit_eval_250.csv` (mù hoàn toàn, lưu đủ `p_cluster` và `p_row_given_cluster` để tính ước lượng trọng số Horvitz-Thompson — không truyền nhãn 1 email cho cả cụm MinHash).
7. **Tách C5 Recovery vs C1 Residual Robustness:**
   - `491/500 = 98,2%` là công của C5 Sanitizer; tách riêng báo cáo trên `9` ca không khôi phục + thêm tập `residual_evasion_500` (chèn khoảng trắng nội từ / leetspeak nhẹ không bị NFKC gỡ, bảo toàn `<URL>/<ENT>`, tính lại 16 đặc trưng số).

### B. Lỗi code & thước đo (C1.2)
1. **Bug `x_num_2` lệch text ở `build_c1_notebook.py` dòng 331–333:** View 2 trên `Legacy`/`modern_bec_2llm` chạy `stochastic_span_mask(p=0.15)` nhưng truyền lại `self.X_num[idx]` chưa che → bắt buộc tính lại `extract_16_features_vec(v2_txt)` cho mọi nhánh View 2 + viết unit test kiểm tra bằng ví dụ tường minh (biết trước đặc trưng nào phải đổi).
2. **Bug đặt tên `M2` dòng 836:** `M2_DualView_CE` đặt `use_dual_view=False` → đổi tên chuẩn `M2_TextTab_SingleView_CE` để phân biệt rành mạch `M1 (TextOnly)` → `M2 (Text+Tab 1-view)` → `M2b (DualView AugOnly: λ=0)` → `M3 (Full C1 Invariant)` (và ghi rõ chi phí 2 lượt forward khi so M2b với M2).
3. **Khóa 1 Primary Endpoint duy nhất (không dùng "hoặc"):**
   - **Primary:** `ΔRecall = Recall(M3) − Recall(M2b)` trên `naturally_urlless` phishing ở ngưỡng `val_cal_c1` (`FPR ≤ 1%`) riêng của từng model, kèm báo FPR thực đạt + cận trên Clopper-Pearson 95% (lưu ý: `0 FP` cần `n ≥ 299`, `1 FP` cần `n ≥ 473` mẫu âm độc lập) tách riêng 5 tầng âm (`Enron Ham`, `Non-Enron Legacy/Human Ham`, `Modern BEC Ham`, `PhishFuzzer Valid`, `PhishFuzzer Spam`).
   - **Secondary:** `Paired Flip Rate` (`text_canonical` vs `text_url_dropped` sau khi tính lại 16 đặc trưng), `mean |p_can - p_drop|`, `Recall` tổng, `Macro-F1`, `NLL / Brier / ECE`.
   - **Thống kê:** Paired Cluster Bootstrap (`1.000` lần gom theo `cluster_group_id`, giữ cặp M2b/M3 cùng nhau; phân tầng khi dùng trên tập kiểm tay).
4. **Phân phiên Kaggle T4 an toàn dưới 12h:**
   - `SESSION_0_CPU_AND_T4_BENCH`: chạy 4 diagnostic CPU (`M0a_SourceOnly`, `M0b_Tabular16`, `M0c_TFIDF_WordChar`, `M0d_4Source_LODO`) + benchmark đúng **200 bước optimizer trên T4** (đo `s/step`, peak VRAM).
   - `SESSION_1_STRICT_M2B_M3`: chạy cặp ghép **`M2b` vs `M3` trên `Track A-StrictPhish`** (cùng seed, cặp, bước, ngân sách token) → xuất checkpoint + `val_c2_tune` + `test` preds cho bạn cùng nhóm.
   - `SESSION_2_ABLATIONS_WEAK`: chạy `M1`, `M2_TextTab_SingleView`, và `Track A-WithWeak8LLM` (cùng số bước cập nhật).
   - `SESSION_3_TRACK_B_LOLO_DRIFT`: chạy `Track B` (báo tách `Seed` vs `Rephrased` cho cả Standard và `Pub→Priv`), `LOLO` (lọc họ hàng khỏi `train + val_dev + val_cal`, báo tách từng generator), và `Synthetic BEC Domain Shift`.

---

## 4. Phối hợp với bạn cùng nhóm (C2, C3, Đồng kiểm mù, C5 Adaptive)

- Đã đóng gói bàn giao source code hoàn chỉnh tại `ban-giao-ban-cung-nhom/` và `nhom16-phishing-q1-ban-giao-2026-12-07.zip` (kèm `README_BAN_GIAO.md`, `TEAM_HANDOFF_C2_C3.md` bản mới, toàn bộ notebook/script V2.5.1 + C1.2.1 + C2/C3 `Qwen3.5-4B` & `Qwen3-8B`, 2 file parquet pilot `1,9 MB` để chạy lại ngay trên Colab T4, và 2 file chấm mù `manual_audit_dev_50.csv` + `manual_audit_eval_250.csv`). **Tuyệt đối không gửi `manual_audit_eval_250_key_PRIVATE.parquet`.**
- **Quy tắc ghép nối bản chốt Q1:** Hiện các số C2/C3 chạy trên `Stage-1 M0` (`TF-IDF + 16 features + LR`) là số thật để báo cáo & giữ khung. Khi bên He train xong `SESSION_1` C1.2.1 (`XLM-RoBERTa-base`) trên T4 sẽ gửi bổ sung 3 file thật (`c1_track_a_best.pt`, `c1_track_a_val_c2_tune_preds_for_c2.parquet`, `c1_track_a_test_preds_for_c2.parquet`) để chạy lại C2/C3/C5 ra số chốt đăng báo.

---

## 5. Lộ trình thực thi tiếp theo (Cập nhật `2026-12-07`)

1. **[ĐÃ XONG]** Chốt vòng phản biện 3 & 3B → Code V2.5.1 + C1.2.1 → smoke test cục bộ → push & chạy xong **V2.5.1 (v2)** trên Kaggle CPU (`COMPLETE`, `24,2 phút`, `50` file, `all_hard_assertions_passed: true`).
2. **[ĐÃ XONG]** Chạy thật 2 vòng **C2/C3** trên Colab T4 (`Qwen3.5-4B` Zero-Shot + Fusion và `Qwen3-8B` 4-Shot + CoT + Exact Logit), xuất báo cáo Word & notebook Colab nộp thầy (`Nhom16_C2_C3_Qwen3_8B_Colab.ipynb`, `Nhom16_BaoCao_C2_C3_Visual.docx`).
3. **[ĐÃ XONG]** Đóng gói bàn giao sạch cho bạn cùng nhóm (`ban-giao-ban-cung-nhom/` + `nhom16-phishing-q1-ban-giao-2026-12-07.zip`).
4. **[TIẾP THEO — Cổng phản biện #2 trước khi đốt GPU T4]** Tải riêng `track_a_strict_phish/*.parquet` + `lodo_legacy_4dual/*.parquet` từ output Kaggle V2.5.1 về chạy `SESSION_0A_CPU_ONLY_OFFLINE` (`M0a..M0d`, ~60s) → xuất `PEER_REVIEW_PACKET_GATE2_V2_5_REAL_DATA.md` (kèm 2 điểm soi cosine Human↔Human & token `"utf"/"713"`) cho model ngoài duyệt — hoặc He duyệt push thẳng `C1.2.1` lên Kaggle GPU T4.
5. **[TIẾP THEO — GPU T4 `C1.2.1` + Ghép C2/C3/C5 cuối]** Chạy `SESSION_0..3` của `C1.2.1` → gửi 3 file thật 17 cột sang C2/C3/C5 → hoàn thiện 6-shot BEC + đối chứng `Llama-3.1-8B` + Tier-1 XAI trên `XLM-RoBERTa` + C5 Adaptive Attacks + ghép điểm chấm mù 250 cụm (Cohen's $\kappa$).
