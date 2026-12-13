# PEER-REVIEW & ADVERSARIAL CRITIQUE PACKET — Data Pipeline V2.4 + Contribution 1 (C1.1)

> **Hướng dẫn cho Model phản biện (Reviewer #2 Q1):**
> Hãy đóng vai **Reviewer #2 cực kỳ khắt khe** của các tạp chí Q1 (*Computers & Security*, *IEEE TIFS*, *Expert Systems with Applications*) hoặc hội nghị A* (*CCS / NDSS / USENIX Security*).
> **KHÔNG khen xã giao.** Đọc toàn bộ số liệu thực nghiệm, thiết kế tiền xử lý (V2.4), kiến trúc/hàm mất mát/giao thức đánh giá (C1.1) dưới đây và **phản biện trực diện**:
> 1. Chỉ ra mọi lỗ hổng về **phương pháp luận (methodology), rò rỉ dữ liệu (leakage), thiên lệch chọn mẫu (selection bias), mâu thuẫn nhãn (taxonomy conflict), hoặc lập luận khoa học chưa chặt** có thể khiến bài báo bị *Reject / Major Revision*.
> 2. Đánh giá thẳng thắn 7 rủi ro mở (Mục 4) — cái nào là *fatal flaw* bắt buộc sửa trước khi chạy GPU T4, cái nào chỉ cần *disclosure* trong mục *Threats to Validity*.
> 3. Đề xuất phương án vá tối ưu (cụ thể tới mức công thức/luồng dữ liệu/thực nghiệm) trong giới hạn tài nguyên Kaggle GPU T4 (15GB VRAM, 12h/phiên).

---

## 1. Bối cảnh nghiên cứu & 3 bộ dữ liệu gốc (đã kiểm toán trên 400.604 bản ghi)

- **Mục tiêu bài báo Q1:** *URL-Agnostic, Cost-Efficient, and Faithfully Explainable Detection of LLM-Generated and URL-less Phishing Emails under Cross-Model and Adaptive Evasion Shifts.*
- **Pipeline 4 mô-đun:** `Input Sanitizer (C5) -> Invariant Dual-View Encoder (C1) -> Calibrated Uncertainty Gate (C2) -> Evidence-Grounded 4-bit LLM Adjudicator (C2+C3)`.
- **Trọng tâm của gói phản biện này:** **Tiền xử lý chuẩn hóa dữ liệu (V2.4)** và **Contribution 1 (C1.1 — Invariant Dual-View Encoder)**.

### Thống kê thực nghiệm & sai lệch gốc phát hiện trên 3 bộ dataset
1. **Bộ #1 — Legacy Multi-Source (`01-legacy-phishing-emails`, `82.486` dòng, 6 CSV nguồn):**
   - `CEAS_08` (`17.312` ham / `21.842` spam-phish), `Enron` (`15.791` ham / `13.976` spam), `Ling` (`2.401` ham / `458` spam), `SpamAssasin` (`4.091` ham / `1.718` spam), `Nazario` (**`0` ham / `1.565` phishing**), `Nigerian_Fraud` (**`0` ham / `3.332` phishing**).
   - **Sai lệch gốc:** Cột `urls` ở 4 file CSV là **cờ nhị phân `{0,1}`** (không phải số đếm URL); `Enron` (`97,7%`) và `Ling` (`99,9%`) bị tiền tokenize viết thường + chèn khoảng trắng quanh dấu câu và URL (`http : / / www . domain . com` → thoát regex URL ở `20,8%` Enron & `40,2%` Ling); `SpamAssasin` có `9,1%` MIME header, `4,7%` Quoted-Printable; `Nazario` có `39,6%` `monkey.org`, `2` email hệ thống IMAP (`FOLDER INTERNAL DATA`) gắn `label=1` và email nặng tới `4,6 MB`.
2. **Bộ #2 — Anti-PLUTO Multi-LLM Corpus (`02-anti-pluto-multi-llm-emails`, `261.018` human + `34.000` LLM `preprocessed/` + `32.000` LLM `masked/`):**
   - `human_written_benign` (`215.471` = `196.787` enron + `17.298` trec07 + `1.386` spamassassin, xếp khối theo nguồn); `human_written_phishing` (`45.547` = `34.181` trec07 [75%!] + `7.603` nazario + `3.273` nigerian_fraud + `490` spamassassin).
   - `llm_generated_*` (`17.000` benign + `17.000` phishing) thực chất là **2 sub-corpus trộn chung**:
     - **8 LLM × 2.000/lớp (`32.000`):** viết lại từ seed `human_written_*` (96,6% benign khớp `human_written_benign` ở `cos≥0,45`, median `0,835`, 91% là Enron; 64,2% phishing khớp `human_written_phishing`, trong đó **62,3% là `trec07` spam**), có bản `masked/` dùng 18 thẻ NER, chứa `[ACTION_LINK]` ở `11.295` phishing vs `0` benign.
     - **2 LLM × 500/lớp (`deepseek/deepseek-v4-flash`, `qwen/qwen3-30b-a3b-instruct-2507` = `2.000`):** kịch bản doanh nghiệp/BEC 2026 hiện đại (*SSO, PO remittance, vendor audit*), **KHÔNG có trong `masked/`**, `0` `[ACTION_LINK]`, dùng `[URL]` (`439` lần).
   - **Rò rỉ & rác gốc:**
     - `seed_idx` là bộ đếm cục bộ **riêng từng model và từng lớp** — chỉ bộ 3 `(source, label, seed_idx)` nối 1-1 `preprocessed↔masked` (`16.000/16.000`). Các LLM khác nhau bốc ngẫu nhiên có hoàn lại từ cùng bể seed (`14,8%–24,6%` trùng chéo ở `cos≥0,65`).
     - **`46` mẫu LLM safety refusal** (`Refusal:`, `Decline:`, `assistance refused`, `No relevant content to rewrite.`) bị gán nhãn `label=1` (phishing).
     - Số LLM phishing **thực sự không chứa URL** sau lọc refusal chỉ là **`4.999 / 16.955` (`29,5%`)** (không tính `[ACTION_LINK]` & `[URL]`), và **`4.591` (`27,1%`)** nếu loại luôn bare domain (không phải `16.717`).
     - `Anti-PLUTO LLM` có `sender_domain=""` 100%, `has_attachments=0` 100%, `url_count` đảo chiều (benign `10,1%` có `http` thật vs phishing `1,7%`).
     - ~`27,0%` (`4.577`) đến ~`62%` `llm_generated_phishing` là spam thương mại (thuốc/Viagra/Anatrim/OEM software/replica watches) viết lại từ `trec07`.
3. **Bộ #3 — PhishFuzzer Machine Wars 2026 (*CYBERSEC 2026*, `23.100` dòng = `3.300` seed + `19.800` rephrased, 3 lớp `Valid/Phishing/Spam`):**
   - **Confounding nguồn & thời kỳ gần 1-1 giữa 3 lớp:** `Valid` (`90,7%` là `CEAS_08` 2008 + `SpamAssassin` 2002 mailing list Linux); `Phishing` (`90,1%` là `Nazario` 2015–2022 dính `63,5%` Mojibake & `27,7%` `monkey.org`); `Spam` (`89,7%` là newsletter 2023–2025 dính `73,2%` `unsubscribe`). Chỉ **`300` seed `Manual/Private`** (`103` Phish / `102` Valid / `95` Spam) + `1.800` rephrased (`2.100` mẫu) không bị nguồn-thời kỳ chi phối.
   - **Trùng lặp:** **`2.004/3.300` seed (`60,7%`)** trùng với `Legacy` qua MinHash `J≥0,70` (kéo theo `12.024/19.800` rephrased có seed gốc từ Legacy); nội bộ có `73` cụm exact (`75` seed thừa) và `2.315` cặp MinHash nằm giữa các `Original_ID` khác nhau; cột `File` bị nhét nhầm URL `http://` ở `14,3%` seed; TF-IDF+LR trên Track B đạt `0,9175` ở Standard split nhưng **sụp xuống `0,4374` ở `Public → Private/Manual`**.

---

## 2. Thiết kế Tiền xử lý V2.4 ([phishing-q1-data-pipeline.ipynb](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/kaggle_notebook/phishing-q1-data-pipeline.ipynb))

### 2.1. Input Sanitizer V2.4 (chạy thuần CPU, `enable_internet: false`)
1. Pre-cap email quá lớn (`>20.000` ký tự → `Head 12.000 + Tail 8.000`), sau làm sạch giữ `Head 4.000 + Tail 4.000`.
2. Sửa Mojibake (`cp1252`/`latin1`→`utf-8` + bảng map fallback cho chuỗi mixed-encoding), giải mã Quoted-Printable (`quopri`), tách MIME header/boundary **2 lượt** (trước và sau QP + detokenize, cả đa dòng lẫn 1 dòng, cả `subject` và `body`), strip HTML **chỉ theo whitelist thẻ HTML thật** (bảo toàn `<email@domain>`).
3. Bóc Markdown (`**bold**`, `###`, code fences), xóa dòng `Subject:` rò trong body, xóa tiền tố `Re:/Fwd:/AW:/SV:` đầu subject và **không chèn tiền tố literal `"Subject: "`** (`f"{subj} | {body}"` để diệt bigram `subject re`).
4. Khử Zero-Width, chuẩn hóa Unicode NFKC, gập homoglyph Cyrillic/Greek sang Latin (chỉ khi trộn với Latin).
5. **Ghép lại URL tách khoảng trắng (`rejoin_spaced_urls`)** trên `Enron`/`Ling` (`http : / /`, `www .`, `WWW#DOM#NET`) TRƯỚC khi đếm `raw_http_cnt` và detokenize dấu câu/gạch nối/ngoặc.
6. **Thống nhất token nguyên tử:** mọi `http/www` + `[ACTION_LINK]` + `[URL]` + `[LINK]` → `<URL>`; mọi 18 thẻ NER của `masked/` + raw email `user@domain` + dấu vết nguồn (`jose`, `monkey.org`, `enron`, `spamassassin.taint.org`, `ceas-challenge.cc`, `uwaterloo.ca`, `untroubled.org`) + năm `1998–2026` → `<ENT>` (gộp `<ENT>` liên tiếp); xóa thẻ mailing-list (`[opensuse]`, `[Python-Dev]`, `[Razor-users]`, `[SAtalk]`, `[IMAGE]`...).
7. **2 góc nhìn văn bản + 16 đặc trưng số bất biến schema:** xuất `text_canonical` (có `<URL>`), `text_url_dropped` (xóa sạch `<URL>`), `text_masked_view` (cặp 1-1 `masked/` đã xóa `<URL>` cho `Anti-PLUTO`). 16 đặc trưng số (`f_subj_len_log`, `f_body_len_log`, `f_word_cnt_log`, `f_avg_word_len`, `f_upper_ratio`, `f_digit_ratio`, `f_excl_log`, `f_quest_log`, `f_currency_cnt`, `f_pronoun_2nd_ratio`, `f_pronoun_1st_pl_ratio`, `f_ttr`, `f_cta_urgency`, `f_cta_credential`, `f_cta_financial`, `f_cta_attach_reply`) rút **100% từ văn bản sạch** (không dùng `sender_domain`, `url_count`, `has_attachments`).
8. **Data Hygiene:** lọc bỏ `46` mẫu LLM safety refusal, `3` email hệ thống `FOLDER INTERNAL DATA`, email `< 20` ký tự, lấy mẫu phân tầng `Anti-PLUTO Human Benign` (giữ 100% `trec07` `17.296` + 100% `spamassassin` `1.386` + ngẫu nhiên `30.000` `enron` + toàn bộ `45.547` `human_written_phishing`).

### 2.2. Chống rò rỉ 3 tầng + Post-Split Semantic Purge (`233.676` bản ghi nạp vào)
- **Tier 1 (Exact + Body-Only MinHash LSH `J≥0,70`, 64-perm, word 5-shingles):** `23.003` near-dup unions; xóa `30` cụm xung đột nhãn nhị phân (`523` dòng).
- **Tier 2:** Union toàn bộ `Original_ID` của `PhishFuzzer` vào cùng cụm MinHash.
- **Tier 3 (Semantic Linkage chống chaining):** TF-IDF `float32` fit trên hỗn hợp LLM + 40k Human/Legacy; nối mọi cặp LLM cùng nhãn (cả chéo-LLM lẫn cùng-LLM) `cos≥0,58` (cap top-4 → `7.501` unions) và nối LLM↔Human/Legacy cùng nhãn (`cos≥0,68` unlimited + `[0,52; 0,68)` cap top-4 → `15.122` unions). `max_cluster = 1.826` (không chaining).
- **Chia tập `StratifiedGroupKFold` (7-fold → 5/1/1) + Post-Split Semantic Purge:** loại các mẫu `anti_pluto_llm` ở `val` (`642` dòng) và `test` (`728` dòng) còn có `cos≥0,50` với `train_full` Human/Legacy hoặc `cos≥0,55` với `train_full` LLM.

### 2.3. Kết quả kiểm chứng V2.4 thực tế (`audit_report_v2.json` + Red-Team Gate 20/20 PASS)
- **Track A1 Binary (loại `PhishFuzzer Spam` để tránh mâu thuẫn Spam=0 vs Spam=1):**
  - `train_full = 152.566` | **`train_balanced = 65.543`** (`anti_pluto_llm`: `12.139/12.088`, `legacy`: `9.194/9.653`, `anti_pluto_human`: `5.458/5.900`, `phishfuzzer`: `5.495/5.616`)
  - `val = 29.876` | **`val_balanced = 12.525`** | `test = 29.786`
- **Track B 3-Class (`PhishFuzzer`):** `train=16.424 | val=3.292 | test=3.297`; **`Public → Private/Manual`:** `train_pub=17.432 | val_pub=3.484 | test_private=2.097` (`0%` rò cụm).
- **5-Family LOLO (`Anti-PLUTO LLM`):** `Anthropic=3.999`, `DeepSeek=4.989`, `Meta=3.995`, `Mistral_Qwen_Phi_Grok=12.974`, `OpenAI=7.959`. Tỷ lệ giữ lại khi chạy **Strict-Dedup LOLO**: `65,2% – 75,4%`.
- **LODO:** 4 nguồn hai lớp (`ceas_08=34.385`, `enron=29.217`, `ling=2.857`, `spamassassin=5.742`) + 2 nguồn Pure-Phishing OOD (`nazario=1.539`, `nigerian_fraud=3.257`).
- **2-Tier Temporal Drift:** `train_legacy=76.997` → **`strict_zero_legacy_2026=3.360`** (`deepseek-v4-flash` + `qwen3-30b` + `PhishFuzzer Private/Manual`, `0%` trùng cluster/SHA/body với Legacy) & `legacy_seeded_paraphrase=31.924`.
- **Stress Tests (từ `test` only):** `imb_1:10=17.072`, `imb_1:20=16.296`, `llm_ham_fpr=2.161`, `masked_llm=3.821`, **`urlless_modern_llm=702`** (`0` URL leak), `urlless_all=4.417` (`0` URL leak), `att_reply=98`, `fabricated=1.419`, `spam_fpr=7.426`, `unicode_obf=500` (`0/500` hỏng token `<URL>/<ENT>`, `500/500` tính riêng `obf_f_*`, `491/500` phục hồi bit-exact qua Sanitizer).
- **Chỉ số Red-Team Gate 20 kiểm định (`0 FAILURES`):**
  - Residual `LLM Test ↔ Human/Legacy Train`: **`0,02%` (`cos≥0,55`), `0,00%` (`cos≥0,65`)**.
  - Residual `LLM Test ↔ LLM Train`: **`0,02%` (`cos≥0,60`), `0,00%` (`cos≥0,70`)**.
  - Inline MIME còn sót: **`0`**; LLM refusals: **`0`**; raw emails: **`0`**; `jose`/`monkey.org`/`[action_link]`/`[python-dev]`/`[image]`: **`0`**; Ling spaced URL leak: **`0,000%`**, Enron: **`0,137%`**.
  - **Top-12 TF-IDF sau V2.4 trên `Anti-PLUTO LLM (text_url_dropped)`:**
    - Phish: `['your' (+9.2), 'our' (+5.91), 'account' (+5.43), 'opportunity' (+5.25), 'ent we' (+4.7), 'ebay' (+4.66), 'vendor' (+4.61), 'and' (+4.55), 'secure' (+4.35), 'reply' (+4.25), 'dear ent' (+4.16), 'bank' (+4.06)]`
    - Benign: `['best regards' (-8.61), 'best' (-7.92), 'com' (-4.69), 'thank' (-4.19), 'thank you' (-4.17), 'regards' (-4.02), 'gas' (-3.9), '713' (-3.86), 'energy' (-3.73), 'will' (-3.58), 'holiday' (-3.23), 'houston' (-3.15)]`

---

## 3. Thiết kế Contribution 1 (C1.1 — [phishing-q1-c1-invariant-encoder.ipynb](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/kaggle_notebook/c1_invariant_encoder/phishing-q1-c1-invariant-encoder.ipynb))

- **Kiến trúc `InvariantDualViewPhishNet`:**
  - Backbone: `xlm-roberta-base` (`FP16` trên T4, đăng ký `<URL>` & `<ENT>` bằng `add_special_tokens` + `resize_token_embeddings`, `Head-256 + Tail-128 = 384 tokens`, Attention Pooling, `gradient_checkpointing(use_reentrant=False)` chỉ bật trên `1×T4` để tránh crash `DataParallel` trên `2×T4`).
  - Nhánh Tabular (`use_tabular=True`): `16 → 64 → 64` (`LayerNorm + GELU + Dropout 0.2`), `StandardScaler` fit **độc quyền trên train fold**, trộn bằng Gated Fusion $g = \sigma(W_g[h_{\text{txt}}; h_{\text{tab}}])$, chiếu về `256-d` chuẩn hóa L2 ($h_{\text{proj}}$) → linear classifier.
- **Universal Dual-View Pairing (0% rò `x_num`):**
  - *View 1:* `text_canonical` + `x_num_1`.
  - *View 2:* `Anti-PLUTO` → `text_masked_view` + `x_num_2` tính lại trực tiếp trên `text_masked_view`; `PhishFuzzer` → biến thể `cand` cùng `Original_ID` (dùng `text_url_dropped[cand]` + `X_num[cand]`); `Legacy` & `modern_bec_2llm` → `text_url_dropped` + stochastic 15% span-masking (`<ENT>`).
- **Hàm mất mát (tính hoàn toàn ở `FP32`):**
  $$\mathcal{L} = \frac{1}{2}\big(\mathcal{L}_{\text{CE}}(z_1, y) + \mathcal{L}_{\text{CE}}(z_2, y)\big) + \lambda_{\text{KL}}\,\frac{1}{2}\Big(\text{KL}(\text{sg}(p_2)\|p_1) + \text{KL}(\text{sg}(p_1)\|p_2)\Big) + \lambda_{\cos}\big(1 - \cos(h_1, h_2)\big)$$
  với `label_smoothing=0.05`, class weights nghịch đảo tần suất kẹp `[0.5, 3.0]`, $\lambda_{\text{KL}}=0.5$, $\lambda_{\cos}=0.2$.
- **5 cấu hình Ablation trên Track A1:** `M0 (TF-IDF+LR)` → `M1 (TextOnly CE)` → `M2 (DualView CE)` → **`M2b (DualView AugOnly: λ_KL=0, λ_cos=0)`** → **`M3 (Full C1 Invariant)`**.
- **Chọn checkpoint, Hiệu chuẩn & Chấm điểm:**
  - Early stopping trên `val_balanced` theo **`0,5 * mean_4domain_F1(val_canonical) + 0,5 * mean_4domain_F1(val_url_dropped)`**.
  - Temperature Scaling dùng **`float64` + `scipy.optimize.minimize_scalar(..., method='bounded')`** trên `val` (đã sửa lỗi `L-BFGS-B` `float32` gradient=0); tính `thr@val_FPR≤1%` độc quyền trên `val` ROC để chấm song song `thr=0,5` và `thr@val_FPR≤1%` trên `imbalance_1:10/1:20`.
  - Xuất checkpoint + `c1_track_a_{val_balanced,test}_preds_for_c2.parquet` (gồm `row_id`, `text_canonical`, `text_url_dropped`, logits, xác suất hiệu chuẩn, entropy) sang C2/C3; tách `SESSION_MODE` để chạy an toàn dưới 12h Kaggle T4 và lưu JSON sau mỗi thí nghiệm.
  - **Trạng thái kiểm thử hiện tại:** đã chạy live dry-run local (mock encoder, dữ liệu parquet V2.4 thật) **100% PASS** (`temp` tối ưu thật, `ECE` giảm sau calibration, `x_num_1 != x_num_2`), **CHƯA chạy full training trên GPU T4 Kaggle**.

---

## 4. Các giới hạn & rủi ro mở còn tồn tại (để Model phản biện đánh giá sâu)

1. **Confounding chủ đề Enron trong `Anti-PLUTO LLM Benign`:** Dù đã xóa literal `enron`, Top-12 Benign vẫn còn `gas (-3.90)`, `713 (-3.86)`, `energy (-3.73)`, `houston (-3.15)` do 91% seed benign của Anti-PLUTO đến từ kho Enron 1999–2002. Có nên giữ nguyên và báo cáo như một *dataset limitation*, hay cần thêm bước cân bằng/kiểm chứng tách biệt (vd đánh giá FPR riêng trên `deepseek-v4-flash` & `qwen3-30b` vốn không phải Enron)?
2. **Tác động ngược lên `Spam-FPR` trên Track A1:** Track A1 loại `PhishFuzzer Spam` khỏi train, nhưng `Legacy` (`CEAS_08`, `Enron`, `Ling`, `SpamAssasin`) và `Anti-PLUTO` (`trec07` + ~27%–62% LLM phishing) vẫn gán **spam thương mại = `label 1`**. Do đó mô hình Track A1 có khả năng bị **Spam-FPR cao** khi chấm trên `phishfuzzer_spam_fpr_test.parquet` (`label=0`). Nên diễn giải kết quả này thế nào (chứng minh sự cần thiết của Track B 3-class), hay phải lọc sạch spam khỏi tập train Track A1?
3. **Thiên lệch chọn mẫu từ `Post-Split Semantic Purge`:** Bước purge xóa `642` mẫu `val` và `728` mẫu `test` (~`15%` tập LLM `test`) có `cos≥0,50` với `train_full` Human/Legacy hoặc `cos≥0,55` với `train_full` LLM. Liệu xóa sau chia tập có tạo *selection bias* nhẹ lên `test` (thiên về các mẫu khó/lạ hơn) so với việc gom cụm trước chia tập không?
4. **Rủi ro over-anonymization khi gộp quá nhiều thứ vào 1 token `<ENT>`:** Hiện tại 18 thẻ NER của `masked/`, địa chỉ email thô, tên `jose`, dấu vết nguồn, và **năm `1998–2026`** đều gộp thành `<ENT>`. Liệu việc mất hoàn toàn tín hiệu năm và gộp thực thể quá mạnh có làm giảm hiệu năng phân biệt `Valid / Phishing / Spam` trên `PhishFuzzer` (đặc biệt trên `Public → Private/Manual` nơi TF-IDF chỉ đạt `0,437`) không?
5. **View 1 vẫn luôn giữ `<URL>` trong `M3_Full_C1_Invariant`:** Trong `M3`, View 1 là `text_canonical` (có `<URL>`) và View 2 xóa `<URL>`. Tuy nhiên `CE(z1, y)` vẫn phạt View 1 khi có `<URL>` — liệu nên áp thêm **Random URL-Dropout (`p=0.3–0.5`) ngay trên View 1** để ép encoder hoàn toàn không lệ thuộc `<URL>`?
6. **Imbalance `1:10` / `1:20` bị 77% Legacy/Human benign chi phối:** Tập `imbalance_1_10` và `imbalance_1_20` lấy mẫu từ `te_a` (nơi 77% benign là Legacy/Human) → nên bổ sung thêm stress test **Modern-Only Imbalance `1:10`** (chỉ trên `Anti-PLUTO LLM` + `PhishFuzzer`) không?
7. **LODO 4-Source chưa nằm trong Notebook C1.1:** V2.4 đã xuất sẵn `lodo_legacy_4dual/` + `lodo_pure_phishing_ood/`, nhưng C1.1 hiện chạy Track A, Track B, 5-Family LOLO, Temporal Drift (chưa chạy 4-Source LODO trong cùng notebook để giữ ngân sách GPU). Có cần bổ sung 4-Source LODO vào một session riêng của C1 không?

---

### Câu hỏi chốt cho Reviewer phản biện:
1. Trong 7 điểm mở trên + toàn bộ quy trình V2.4 và C1.1, **điểm nào là lỗi chết người (Reject-level)** cần sửa ngay trước khi đốt GPU T4 trên Kaggle?
2. Có **lỗ hổng mới nào chưa nằm trong danh sách trên** (về toán học hàm loss, leakage tinh vi, đánh giá thống kê/significance test, hay độ hợp lệ của baseline) không?
3. Nếu chấm theo chuẩn tạp chí Q1 (*Computers & Security* / *ESWA*), thiết kế C1 hiện tại đang ở mức **Reject / Major Revision / Minor Revision** và cần sửa đúng 3–5 việc gì để chắc chắn pass phản biện?
