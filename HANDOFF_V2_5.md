# HANDOFF_V2_5 — Trạng thái dự án, Quyết định đã khóa & Quy trình phản biện bắt buộc

> **Cập nhật tiến độ tổng hợp:** `2026-12-12` (đồng bộ từ các phiên `7ffe9742`, `50ebb2dc`, `87ba448f`, `b1d6e67d`, **`47341cbd`**, **`a51bf9c4`**, **`414a5d59`**, **`df19c994`**). Xem chẩn đoán kiến trúc, kết quả Patch 1 và tổng kết 6 bài báo tham khảo tại **`RESEARCH_HANDOFF_STATUS.md`** & **`papers_ref/LITERATURE_SYNTHESIS_6_PAPERS_Q1.md`**.
> **Mục đích file này:** Nạp lại toàn bộ ngữ cảnh cho phiên làm việc mới mà không mất bất kỳ phát hiện kiểm toán hay quyết định phản biện nào.
> **Quy tắc làm việc bắt buộc của phiên mới:**
> 1. **KHÔNG chạy full Data Pipeline V2.5 (~24 phút trên Kaggle CPU) trên máy cục bộ.** Trên máy chỉ sửa code + chạy **smoke test ~15 giây** (mẫu nhỏ + unit test assert/schema). Chạy full V2.5 và CPU diagnostics (`M0a..M0d`) trên **Kaggle CPU** (hoặc tải parquet V2.5.1 về chạy `M0a..M0d` ~60s), train C1.2.1 trên **Kaggle GPU T4**.
> 2. **BẮT BUỘC duy trì cổng phản biện chéo (External Model Critique Gate):** Không tự tin mù quáng vào self-check. Phải xuất gói bằng chứng thật (kèm số liệu JSON thực tế / trích đoạn code thật, không chỉ mô tả bằng lời) cho He gửi model phản biện độc lập duyệt trước mỗi bước tốn công/GPU lớn.
> 3. **KHÔNG push lên Kaggle khi He chưa duyệt lệnh push.**
> 4. **KHÔNG gửi file `manual_audit_eval_250_key_PRIVATE.parquet` cho bạn cùng nhóm** (giữ mù 100% cho bước chấm độc lập tính Cohen's $\kappa$).

---

## 0. Bảng Tiến Độ Thực Tế (Cập nhật `2026-12-11`)

| Hạng mục | Trạng thái | Kết quả thật / Sản phẩm đã có | Việc còn lại |
|---|---|---|---|
| **Data Pipeline V2.5.1 (C4 + Nửa đầu C5)** | **HOÀN TẤT 100% (Kaggle CPU `COMPLETE`, v2)** | Chạy `24,2 phút` (`1.451,8s`), peak RAM `4,18 GB / 30 GB`, xuất `50` file (`892,07 MB`), `all_hard_assertions_passed: true`, 0 lỗi. URL: https://www.kaggle.com/code/thienphucnguyenvan/phishing-q1-data-audit-and-leakage-free-splits. | Đã hoàn tất, giữ khóa niêm phong `test` (`18.575` dòng / `12.614` cụm) & `val_cal_c1`. |
| **C1.2.1 (`XLM-RoBERTa-base` Dual-View Encoder)** | **HOÀN THÀNH 100% (`SESSION_0`, `SESSION_1`, `SESSION_2`, `SESSION_3`)** | Đã chạy đủ 4 session (`c1_outputs/`): `M1` → `M2` → `M2b` → **`M3` (`Macro-F1 0,9812`, `Rec@1% 0,9807`, `p=0,002` vs `M2b`, `masked_8llm` `AUC 0,7118→0,9159`, `FPR 43,59%→4,85%` = `9,0×` ít FP, `Unseen 8-LLM Ham FPR@1% 6,70%→2,57%`)**; Track B (`Standard 0,9072`, `url_dropped 0,9066`, `Pub→Priv 0,4470`); **LOLO 8-LLM 7 họ đạt TB `F1 0,9842`** (`0,9697–0,9899`, `Ham FPR@1% 0,30%–2,40%`); Zero-shot BEC (`deepseek 0,7493`, `qwen3-30b 0,7835`); Legacy `1998–2008` → Zero-Legacy `2025–2026` sụp còn `F1 0,6961` (`FPR 33,1%–35,5%`). | Đã hoàn tất 100% thực nghiệm C1 (Colab đã tắt sạch, còn `231,93` CU). |
| **C2 (Cascade 2 tầng + Calibrated Fusion)** | **HOÀN THÀNH V2 (ZERO LEAKAGE, `p = 0,003` vs STAGE-1)** | Đã vá trọn vẹn cả 3 lỗi gốc trên `val_c2_tune` (`c2_v2_ood_fusion/`): Platt 2 tham số (`a=0,1229, b=-0,5920`, NLL `0,5631→0,4716`), **OOD-Aware Gate `G4`** (`ROC-AUC 0,6797→0,8437`, cắt rác Enron `44,9%→22,9%`), và **`DualRobustGate (Ent1.5 ∪ OOD2.0)`** (`140/211 = 66,4%` lỗi C1):<br>- **`OODGate 1% + PlattReplace` (`19,84 ms`, `72,5×`):** **`Macro-F1 0,9838` (`181` lỗi, `-30`, `p=0,013`)**, `private_manual 0,7727`, `unseen_8llm FP 236→190`.<br>- **`DualRobust + PlattConvexFusion` (`41,22 ms`, `34,9×`):** **`Macro-F1 0,9831` (`189` lỗi, `-22`, `p=0,003`)**, `PR-AUC 0,9940`, `Rec@1% 0,9889` (`FPR 1,31%`), `URL-less@1% 0,9862`, `unseen_8llm FP 191`.<br>- **`DualRobust + PlattReplace`:** **`private_manual 0,8015` (`+4,49%`, `p=0,057`)**. | Tùy chọn nếu dư thời gian: thêm cross-family **`Gemma 4 12B`** hoặc Continual `VR_WhitenLoRA`. |
| **C3 (Two-Tier Grounded & Counterfactual XAI)** | **HOÀN THÀNH RẤT MẠNH TRÊN NỀN C1 THẬT** | **Tier-1 `XLM-R` Span-Occlusion (`n=382`, `67,7 ms/mail`):** `Comp 0,0526` vs `0,0022` random (**`24,45×`**), `urlless_phishing` Flip `11,86%` vs `0,0%` (`c3_tier1_xlmr_xai_results.json`).<br>**Tier-2 (`n=625` Grounding / `n=150` Counterfactual):** `Qwen3.5-9B` Exact Grounding `97,64%` (`91,52%` 0-hallucination), Causal Gain `+0,0810` (`p=0,0`), Flip `30,0%` vs `11,33%`; `Nanbeige4.3-3B` Exact Grounding `97,78%` (`95,68%` 0-hallucination), Causal Gain `+0,0534` (`p=0,0`), Flip `28,0%` vs `12,67%`. | Giữ nguyên số liệu chốt C3; chỉ chạy bổ sung nếu thêm model Stage-2 cross-family (`Gemma 4`). |
| **Đồng kiểm nhãn mù (`50 dev / 250 eval`)** | **ĐÃ XUẤT FILE — CHỜ 2 NGƯỜI CHẤM** | Đã có `manual_audit_dev_50.csv` (từ `val_c2_tune`) và `manual_audit_eval_250.csv` (mù 100% từ `StrictPhish test`, `99` cụm `naturally_urlless` dương, `0%` trùng `train/val/cal`). | He + bạn cùng nhóm chấm độc lập 4 lớp → đối chiếu tính **Cohen's $\kappa$** & ước lượng Horvitz-Thompson. |
| **Nửa sau C5 (Adaptive Attacks: Gate-Evasion & Indirect Prompt Injection)** | **HOÀN THÀNH 100%** | Nửa đầu Sanitizer (`97,0%` recovery, `unicode_obf 98,6%`, `residual_evasion 96,6%`).<br>**Evolutionary Gate-Evasion (`300` cụm, 48 query/email, giữ `99,0%` từ gốc):** `25,0%` vượt S1, `Entropy 3%` lọt `12,0%`, `G4_OOD` đơn lẻ lọt `17,0%` (mimicry) → **`DualRobustGate` cắt xuống `6,0%`**.<br>**Indirect Prompt Injection (`Qwen3.5-9B`, `300` cụm × 5 họ + `100` benign):** Hardened prompt kéo ASR từ **`36,00% → 2,33%`** (`p=0,0`), `Decoy Citation 39,33% → 3,33%`, không tăng FPR sạch (`12% → 11%`). | Đã đủ số liệu & biểu đồ (`c5_adaptive_attacks/`), chỉ đưa vào báo cáo cuối. |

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

## 5. Lộ trình thực thi tiếp theo (Cập nhật `2026-12-12`)

1. **[ĐÃ XONG]** V2.5.1 trên Kaggle CPU (`COMPLETE`, `24,2 phút`, `50` file, `all_hard_assertions_passed: true`) + C1 `SESSION_0..3` + C2 V2 (`OODGate` / `DualRobustGate` + Platt 2-param + Convex/Monotonic Fusion) + C3 Two-Tier XAI + C5 Adaptive Attacks (Gate-Evasion & Indirect Prompt Injection).
2. **[ĐÃ XONG — `2026-12-12`, `0 CU` CPU]** Đọc toàn văn 100% **6 bài báo tham khảo (`261` trang)** tại `papers_ref/LITERATURE_SYNTHESIS_6_PAPERS_Q1.md` (`2604.25907`, `2612.12461`, `universal-brain`, `2509.19349`, `2509.24372`, `2612.11280`) + hoàn thành **Patch 1 (`patch1_strict_fpr1_conformal_and_shortcut_audit.json`)**:
   - Vá cứng `Test FPR <= 1.00%`: `OODGate_1pct + PlattReplace` đạt **`test FPR = 0.89% <= 1.00%`**, `Rec = 0.9830`, `Macro-F1 = 0.9828` (`p=0.000` vs Stage-1 CP95); `DualRobust + PlattReplace` đạt `test FPR = 0.73%`.
   - Khôi phục **Split Conformal Prediction** tại `alpha = 0.0075` (`test_row_cov = 99.20%`, `set_size_2 = 136`, bắt `29.38%` lỗi C1, `F1 = 0.9823`) & `alpha = 0.005` (`cluster_max_conservative`: `cov = 99.12%`, `F1 = 0.9819`).
   - Hoàn thành **NeuralBench-style Shortcut Audit**: Source-Only `AUC = 0.9663` (gộp) sụp về `0.5000` (within-source) vs C1 Zero-Metadata `0.8909–0.9975`.
3. **[TIẾP THEO — Local `0 CU` (~5 phút)]** Nâng cấp C5 Red-Team đủ 3 cơ chế `ShinkaEvolve` (`2509.19349`) + tối ưu thấp chiều `ES` (`2509.24372`) cho C2 Gate/Fusion dưới ràng buộc `Val-FPR<=1%` & kháng mimicry + Multi-Metric Ranking Robustness Check (`universal-brain` B.7.3).
4. **[TIẾP THEO — 1 phiên Colab Pro A100 duy nhất (~5–6 CU / `231.93 CU` còn lại)]** Chạy **Step 4 (Patch 2):** C5 Gate-Evasion E2E (`132`+ email qua `Qwen3.5-9B` Hardened), Cross-Family Stage-2 (`Gemma 4` / `Llama-3.1-8B-Instruct` 4-bit), `TrackB_PreEnt_YearEmail_Ablation` + **Step 5 (WOW #1):** Rehearsal-Free Continual Stage-2 **`VR-WhitenLoRA` (`2612.12461`) + `Grounding-Gated PAFT (J_Q, q=0.75)` (`2604.25907`)** và Observed-label $J_Q$ ($q=0.75$) trên C1 `WithWeak8LLM` -> chốt bảng mù `250` cụm & dựng lại `.docx` bản cuối.
