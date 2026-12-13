# REBUTTAL & ĐỀ XUẤT THIẾT KẾ V2.5 + C1.2 (TRÌNH REVIEWER #2 DUYỆT TRƯỚC KHI CODE & CHẠY T4)

> **Hướng dẫn cho Model phản biện (Reviewer #2 — Vòng 2):**
> Dưới đây là (1) kết quả đối chiếu số liệu trực tiếp trên code & parquet V2.4 cho toàn bộ 6 điểm bạn nghi vấn, và (2) bản thiết kế chỉnh sửa **V2.5 (Data Pipeline)** + **C1.2 (Contribution 1)** đề xuất vá toàn bộ lỗi bạn đã chỉ ra **TRƯỚC KHI** chúng tôi viết code mới và đốt GPU T4 Kaggle.
>
> **Yêu cầu phản biện thẳng thắn (không xã giao):**
> 1. Trong bản đề xuất V2.5 + C1.2 bên dưới, **lỗi mức Reject / Major Revision nào đã được giải quyết dứt điểm, lỗi nào vẫn còn hở?**
> 2. Có **bẫy rò rỉ, sai lệch thống kê, hoặc mâu thuẫn mới nào phát sinh** từ chính các sửa đổi này không?
> 3. Với ràng buộc thực tế (nhóm nhỏ có thể kiểm nhãn tay `250–300` cụm mẫu; tài nguyên Kaggle `1×T4 15GB`, tối đa `12h/phiên`), kế hoạch này đã đủ điều kiện **Go (triển khai V2.5 + C1.2)** hay cần sửa thêm đúng điểm nào trước?

---

## 1. Đối chiếu trực tiếp trên dữ liệu & code cho 6 điểm số liệu bạn yêu cầu

Chúng tôi đã chạy script kiểm chứng lại trực tiếp trên các file parquet V2.4, JSONL gốc và mã nguồn C1.1. Kết quả cụ thể (kèm thừa nhận thẳng các lỗi thật vừa phát hiện thêm):

1. **Chênh lệch ngưỡng lọc `0,50 / 0,55` vs còn sót `0,02%` ở `≥0,55 / ≥0,60`:**
   - **Thực tế đo được:** Đúng **`1 / 4.117`** mẫu ở HL (`cos = 0,579`, `Phi-4` vs `enron`, cùng `label = 0`) và **`1 / 4.117`** mẫu ở LL (`cos = 0,607`, `mistral-small-2503` vs `mistral-small-2503`, cùng `label = 1`).
   - **Nguyên nhân:** Bước `purge_residual_llm_leakage` fit `TfidfVectorizer(max_features=35000)` trên `train_full`, còn `red_team_gate.py` fit độc lập `TfidfVectorizer(max_features=30000)` trên `train_balanced` → trọng số IDF lệch nhẹ làm 2 mẫu biên vượt ngưỡng trên không gian IDF thứ hai.
   - **Cách xử lý ở V2.5:** Không dùng chung `train` để tuning danh sách luật/ngưỡng trên `test` nữa; trình bày tường minh hai phép đo độc lập (clustering trước chia + kiểm tra hậu kiểm bằng vectorizer riêng) và công bố bảng chẩn đoán phân bố cosine + kết quả giữ/loại thay vì "im lặng xóa trên test".

2. **`spam_fpr = 7.426` vs Track B test `3.297`:**
   - **Thực tế đo được:** `phishfuzzer_spam_fpr_test.parquet` gồm `7.426` dòng (`841` cụm `cluster_group_id`, `1.071` `Original_ID`) là toàn bộ phần `PhishFuzzer Spam` (trừ trùng SHA và trừ bất kỳ cụm nào giao `train_full` Track A1).
   - **Kiểm tra giao cụm:** giao `Track A1 train_full = 0`, giao `A1 val = 0`, giao `A1 test = 0`. Nó có giao `Track B train = 5.293` và `Track B test = 1.065` vì **chỉ dùng chấm cho Track A1**, không bao giờ chấm Track B. Câu chữ `"từ test only"` trong gói trước là viết thiếu chính xác.
   - **Cách xử lý ở V2.5:** Do tái cấu trúc Track A thành nhánh `Track A-StrictPhish` (đưa `PhishFuzzer Spam` vào lớp `0`), toàn bộ `PhishFuzzer Spam` sẽ được chia đúng 4 phần (`train / val_dev / val_cal / test`) theo `cluster_group_id`, loại bỏ hoàn toàn tình trạng file holdout đứng ngoài split.

3. **Toán học `17.000 - 46 = 16.954` nhưng ghi `16.955` & cặp `masked/`:**
   - **Thực tế đo được:** Biến `dropped['llm_safety_refusal'] = 46` trong code V2.4 cộng gộp cả 2 file: **`45` mẫu trong `llm_generated_phishing.jsonl`** + **`1` mẫu trong `llm_generated_benign.jsonl`** → `17.000 - 45 = 16.955`.
   - Về `masked/`: bản gốc có **`16.000` dòng benign + `16.000` dòng phishing** (`32.000` tổng cho 8 LLM) và **`215.471` human benign + `45.547` human phishing** (tức **100%** `11.358` dòng `Anti-PLUTO Human` trong `train_balanced` thực tế ĐÃ có `text_masked_view` thật từ thư mục `masked/human_written_*.jsonl`, gói trước mô tả thiếu).
   - **Cách xử lý ở V2.5:** Tách riêng bộ đếm drop theo `(dataset, label, reason)` trong `audit_report_v2_5.json`.

4. **`imbalance_1:10 (17.072)` và `1:20 (16.296)` trùng tập âm:**
   - **Bạn đoán trúng 100%:** `te_a` có tổng `15.523` mẫu âm (`label=0`). `imb10` lấy `15.520` âm + `1.552` dương; `imb20` lấy `15.520` âm + `776` dương → **trùng `15.517 / 15.520` (`99,98%`) mẫu âm**, nên FPR ở cùng ngưỡng gần như y hệt nhau!
   - **Cách xử lý ở V2.5 / C1.2:** Bỏ kiểu tạo 2 file trùng 99,98% âm này. Báo trực tiếp `TP/P`, `FP/N`, `Recall`, `FPR` (kèm cận trên nhị thức 95% Clopper-Pearson) trên từng tầng mẫu âm độc lập, rồi tính **Precision chuẩn hóa theo `π`** (`π = 1/11` cho 1:10, `π = 1/21` cho 1:20) bằng công thức $\frac{\pi \cdot \text{TPR}}{\pi \cdot \text{TPR} + (1-\pi)\cdot \text{FPR}}$ cho từng quần thể nguồn cụ thể (ghi rõ giả định phân bố nguồn).

5. **`491 / 500` Unicode phục hồi bit-exact (tối đa lệch `1,8%`):**
   - **Chấp nhận hoàn toàn.** Ở V2.5 / C1.2 tách rõ:
     - Báo **`491/500 = 98,2%` Exact Recovery Rate** là kết quả của **Input Sanitizer (C5)**, không tính công cho encoder C1.
     - Chấm C1 ở 3 góc độ riêng: (a) `Raw Unicode Obfuscated` (khi bỏ qua C5), (b) **`9` ca residual không khôi phục bit-exact**, và (c) bổ sung 1 tập stress test mới **Residual Evasion không bị NFKC khử** (chèn khoảng trắng nội từ, leetspeak nhẹ, tách dấu câu trên từ khóa CTA — bảo toàn `<URL>/<ENT>`, tính lại 16 đặc trưng số) để kiểm tra độ bền thật của C1.

6. **3 lỗi thật khác phát hiện thêm khi soi lại code theo gợi ý của bạn:**
   - **Xung đột nhãn sau cả 3 tầng:** Code V2.4 chỉ chạy `Label Conflict Purge` *sau Tier 1*, trước Tier 2 (`Original_ID`) và Tier 3! Kiểm tra lại ngay sau Tier 3 phát hiện **còn sót `1` cụm xung đột nhãn nhị phân ở Track A và `1` cụm xung đột 3 lớp ở Track B**.
   - **Bug `x_num_2` lệch text ở C1.1:** Dòng `333` trong C1.1 áp `stochastic_span_mask(p=0.15)` lên `Legacy`/`modern_bec_2llm` ở View 2 nhưng lại tái dùng `self.X_num[idx]` của văn bản gốc chưa che!
   - **Bug đặt tên `M2` ở C1.1:** Dòng `836` đặt tên `M2_DualView_CE` trong khi tham số code là `use_tabular=True, use_dual_view=False` (thực chất là Single-View Text+Tabular).
   - **PhishFuzzer `Private/Manual` `103/102/95` vs `100/100/100`:** File JSON gốc tác giả phát hành (`PhishFuzzer_emails_original_seed_v1.json`) trên đĩa chứa đúng `103 Phishing / 102 Valid / 95 Spam = 300` seed mang nhãn `Manual/Private` trong cột `Source` (sẽ ghi rõ lệch so với mô tả văn bản của paper gốc kèm danh sách `Original_ID`).
   - **Cụm lớn nhất (`grp_230031 = 1.826`, `grp_113000 = 1.445`, `grp_195049 = 1.283`):** Kiểm tra thực tế cho thấy `grp_230031` gồm `1.266 trec07 + 547 LLM + 13 legacy` (100% label 1), `grp_113000` gồm `1.204 enron + 241 LLM` (100% label 0), `grp_195049` gồm `751 nazario + 424 LLM + 61 phishfuzzer + 26 legacy` (100% label 1) — có dấu hiệu chaining một phần qua bậc bắc cầu dù đã cap top-4.

---

## 2. Đề xuất nâng cấp Data Pipeline V2.5

### 2.1. Cố định ngữ nghĩa nhãn & Dual-Branch Track A (giải quyết lỗi mức Reject)
- **Định nghĩa 4 trạng thái nhãn tường minh:** `phishing (1)`, `commercial_spam (0 trong bài toán phát hiện phishing; 2 trong Track B 3 lớp)`, `legitimate_ham (0)`, `ambiguous / insufficient_evidence (loại khỏi tập đánh giá chính, ghi log riêng)`.
- **Tách Track A thành 2 nhánh huấn luyện so sánh trên CÙNG tập Test sạch (chấm độc lập):**
  1. **`Track A-StrictPhish` (Nhánh chính bảo vệ kết luận phishing):**
     - **Lớp dương (`1` = Verified/Pure Phishing):** `PhishFuzzer Phishing` (`5.616` train / `~1.125` test) + `Anti-PLUTO modern_bec_2llm Phishing` (`692` / `154`) + `Legacy & Human Pure Phishing` (`Nazario` + `Nigerian_Fraud`: `9.161` / `1.685`). **Tổng ~`15.469` mẫu dương sạch ở train, `0%` `trec07`/`CEAS`/`Enron`/`Ling`/`SA` spam gắn nhãn `1`.**
     - **Lớp âm (`0` = Benign Ham + Commercial Spam):** Toàn bộ Ham của `Legacy`, `Anti-PLUTO Human`, `Anti-PLUTO LLM` (cả 8 LLM lẫn 2 BEC), `PhishFuzzer Valid`, **VÀ `PhishFuzzer Spam`** (chia chuẩn theo `cluster_group_id` vào `train / val_dev / val_cal / test`, 0% rò cụm).
  2. **`Track A-WithWeakLLM` (Nhánh đối chứng đo tác động nhãn yếu):**
     - Bổ sung `Anti-PLUTO legacy_seeded_8llm` phishing (`~11.396`) và/hoặc `Legacy/Human spam_mixed` (`label=1`) vào tập **train**, nhưng **chấm trên đúng tập Test của `Track A-StrictPhish` + Tập Audit kiểm tay 250 cụm**.
     - Mục đích: định lượng trực tiếp bằng số liệu liệu hàng chục nghìn thư nhãn yếu (`spam=1`) giúp tăng Recall phishing hay phá hủy `Commercial Spam FPR`.
- **Giao thức kiểm nhãn thủ công `Verified Gold Audit` (`250–300` cụm):**
  - V2.5 xuất sẵn bảng mù `manual_audit_sample_250.csv` (ẩn nguồn, nhãn gốc, dự đoán), lấy mẫu phân tầng theo `(nguồn, nhãn gốc, human/LLM, có/không URL)` với trọng số xác suất lấy mẫu `sampling_weight` để suy ngược tỷ lệ nhãn sai của toàn corpus có khoảng tin cậy.
  - Hai người chấm độc lập theo rubric 4 lớp (`phishing / spam / legitimate / insufficient_evidence`), giải quyết bất đồng, báo Cohen's $\kappa$, bảng chuyển đổi `Old Label → Verified Label`, và dùng tập các cụm đã xác minh (tách hẳn khỏi train) làm **tập đánh giá xác nhận (Verified Gold Evaluation)** trong paper. *(Lưu ý tiến độ: V2.5 xuất file mù ngay để nhóm chấm song song; C1.2 có hook nạp file nhãn đã xác minh để chấm lại mà không phải train lại checkpoint.)*

### 2.2. Khóa Provenance, Clustering chống chaining & Split 4 phần
- **Bảng Provenance đầy đủ theo `row_id` toàn cục:** lưu `row_id`, `dataset`, `source`, `sub_corpus`, `generator`, `orig_id`, `pluto_pair_key`, `cluster_group_id`, `raw_label`, `verified_label`, `split_track_a`, `split_track_b`, `url_status_4way`, `drop_reason`, `rule_version`.
- **Sửa 3 lỗ hổng gom cụm & xung đột:**
  1. Chạy **Tier-3 tìm ứng viên KHÔNG dùng nhãn** (label-agnostic) ở ngưỡng cao (`cos ≥ 0,68`) trước để phát hiện mọi cặp trùng ngữ nghĩa giữa hai lớp trái nhau.
  2. Chuyển **Label Conflict Purge** xuống chạy **SAU CẢ 3 TẦNG** (Tier 1 + Tier 2 + Tier 3) và khẳng định bằng hard `assert` còn đúng **`0` cụm xung đột** ở cả Track A và Track B.
  3. Kiểm toán chất lượng cụm lớn (`size > 100`): đo phân bố độ giống tối thiểu/trung vị nội cụm và tỷ lệ recall trên các cặp có `Original_ID` gốc; siết kiểm soát chaining bằng kiểm tra độ giống với *medoid/anchor* của cụm trước khi merge thành phần liên thông lớn (`size > 50`).
- **Tách vai trò tập dữ liệu thành 4 phần độc lập theo `cluster_group_id`:**
  - `train` (~65–70%) | `val_dev` (~10%, chỉ dùng chọn checkpoint/early stopping) | `val_cal` (~10%, chỉ dùng fit Temperature `T`, chọn ngưỡng mục tiêu `FPR ≤ 1%`, và dùng làm dữ liệu độc lập cho gate C2 — hoặc dùng OOF từ train cho C2) | `test` (~15%, khóa chết, chỉ chấm 1 lần).
  - **Không dùng thống kê trên `test` để sửa quy tắc sanitizer:** mọi quy tắc regex/whitelist ở V2.5 được khóa dựa trên audit `train + val_dev` (hoặc giữ 1 tập cụm độc lập chưa chạm vào ở bước audit làm confirmatory test).
  - **Minh bạch Post-Split Purge:** thay vì lặng lẽ loại mẫu trên `test`, ưu tiên gom cụm sạch trước chia; nếu chạy kiểm tra hậu kiểm bằng vectorizer độc lập, **giữ bản gốc đầy đủ của `test` kèm cột cờ `is_near_train_cos50`** và báo song song cả 3 nhóm: (i) toàn bộ `test`, (ii) nhóm sạch hoàn toàn (`clean_test`), và (iii) nhóm họ hàng gần (`near_train_diagnostic`) kèm phân bố theo nhãn, nguồn, generator, độ dài.

### 2.3. Định nghĩa 4 trạng thái URL rõ ràng (trước cắt Head/Tail & trước strip HTML)
- Xác định ngay trên văn bản thô sớm nhất có thể kiểm chứng (trước cắt `20.000` ký tự, trước bỏ HTML `href`, trước xóa token):
  1. **`naturally_urlless`**: `0` `http/www/href`, `0` URL tách khoảng trắng (`Enron/Ling`), `0` bare domain, `0` placeholder (`[ACTION_LINK]/[URL]/[LINK]`), `meta_url_flag == 0`.
  2. **`placeholder_present`**: có `[ACTION_LINK]` / `[URL]` / `[LINK]` trong bản nguồn.
  3. **`has_url_raw`**: có URL thực (`http/www/href` hoặc bare domain) — khi đưa vào `text_url_dropped` thì gọi đúng là **`artificially_url_stripped`**.
  4. **`unknown`**: nguồn đã tiền xử lý từ trước làm không thể xác minh bản gốc.
- Công bố chi tiết `urlless_modern_llm` theo từng nguồn/generator, số dương/âm, số cụm độc lập (hiện tại `702` mẫu trong V2.4 có `520` cụm, `100%` dương, gồm `77` mẫu từ 2 BEC models + `98` `PhishFuzzer` + `527` 8-LLM).

### 2.4. Sửa phân nhóm LOLO & mô tả Temporal / Domain Shift
- **LOLO:** Không gộp mù `Mistral_Qwen_Phi_Grok` vào 1 con số duy nhất — báo kết quả **riêng từng generator** bên trong, tách biệt rõ:
  - **Cross-Generator (8 LLM viết lại từ seed cũ):** cố định tập đích `held_out_generator` (giữ 100% mẫu của generator đích làm mẫu số cố định), **loại các cụm họ hàng khỏi `train` và `val_dev`** thay vì cắt bớt tập `test`!
  - **Synthetic BEC Domain Shift (`deepseek-v4-flash` & `qwen3-30b`):** báo riêng từng model và gọi đúng bản chất là **chuyển sang miền BEC doanh nghiệp tổng hợp**, không gộp chung với temporal drift thuần túy.
- **Temporal Drift & PhishFuzzer provenance:** Ghi đúng mốc thu thập `PhishFuzzer` là tiền công bố **26/11/2025** (`Private/Manual` là phân loại theo nguồn thu thập, không đồng nhất với nhãn năm 2026); tách báo cáo riêng `300` seed gốc `Private/Manual` khỏi `1.800` bản viết lại (và báo rõ `macro-F1` 3 lớp kèm 95% CI cho mức sụt baseline `0,9175 → 0,4374`).

---

## 3. Đề xuất nâng cấp Contribution 1 (C1.2)

### 3.1. Sửa triệt để Dual-View Pairing & Đồng bộ `x_num_2`
- **Bắt buộc `x_num_2 = scaler.transform(extract_16_features_vec(v2_txt))` cho MỌI nhánh View 2** (kể cả `Anti-PLUTO masked/`, `PhishFuzzer` biến thể `cand` sau khi dùng `text_url_dropped[cand]`, và `Legacy`/`modern_bec_2llm` **ngay sau** `stochastic_span_mask(p=0.15)`), kèm unit test khẳng định `max_abs_diff(x_num_2, recomputed_from_v2_txt) < 1e-5` trên toàn bộ cả 4 nguồn.
- **Thống kê pairing minh bạch trước khi train:** in rõ số lượng và tỷ lệ mẫu dùng (a) cặp `masked/` thật (`Anti-PLUTO LLM 8-model` + `Anti-PLUTO Human`), (b) cặp `Original_ID` thật (`PhishFuzzer`), (c) cặp `URL-drop + span-mask` tổng hợp (`Legacy` + `2 BEC models`), số ca `v1 == v2`, và số mẫu từng nguồn.
- **Kiểm định bất biến metadata lúc inference:** unit test khẳng định hàm `infer_single_email(raw_subject, raw_body)` chỉ nhận đúng 1 email thô (không biết nhãn, nguồn, `Original_ID`, hay email họ hàng) và cho output bit-exact khi hoán đổi/xóa metadata.
- **Kiểm định bảo toàn ý nghĩa của View 2:** lấy ngẫu nhiên `50` cặp View 1 / View 2 (kèm cắt 384 token và span-mask) để kiểm tra định tính tỷ lệ cặp bị mất bằng chứng quyết định; xem xét áp **Random URL-Dropout (`p=0.3`) trên View 1** như một biến thể đối chứng trên `val_dev` nếu `M3` vẫn còn lệ thuộc `<URL>` (Flip Rate cao).

### 3.2. Bảng Ablation sạch & kiểm định CPU chẩn đoán
Mọi cấu hình neural dùng **cùng backbone (`xlm-roberta-base`), cùng tokenizer, cùng lịch lấy dữ liệu/cặp, cùng số bước optimizer, cùng `val_dev` chọn checkpoint, cùng `val_cal` hiệu chuẩn**:

| Cấu hình | Mô tả chính xác | Mục đích định lượng |
|---|---|---|
| `M0a_SourceOnly_LR` (CPU) | Logistic Regression chỉ từ one-hot `source` | Đo mức độ nhãn bị nguồn/Enron chi phối (chẩn đoán) |
| `M0b_Tabular16_LR` (CPU) | Logistic Regression chỉ từ 16 đặc trưng số | Đo sức mạnh thuần của đặc trưng phong cách/CTA |
| `M0c_TFIDF_WordChar_LR` (CPU) | TF-IDF từ + char n-gram + LR (fit trong train fold) | Baseline tuyến tính mạnh |
| `M0d_LODO_4Source_CPU` (CPU) | Leave-One-Dataset-Out tuyến tính trên 4 nguồn Legacy | Chẩn đoán chuyển miền Legacy trước khi tiêu GPU |
| `M1_TextOnly_CE` (T4) | 1 view (`text_canonical`), không tabular, CE | Baseline Transformer chuẩn |
| `M2_TextTab_SingleView_CE` (T4) | 1 view (`text_canonical`) + 16 đặc trưng số, CE | Cô lập đóng góp của nhánh Tabular Gated Fusion |
| `M2b_DualView_AugOnly_CE` (T4) | 2 view + 16 đặc trưng số, `0.5*(CE1 + CE2)`, `λ_KL=0, λ_cos=0` | Cô lập đóng góp thuần của Dual-View Data Augmentation |
| `M3_Full_C1_Invariant` (T4) | Đúng cặp & ngân sách như `M2b`, thêm `λ_KL=0.5` (stop-grad 2 chiều) + `λ_cos=0.2` | Cô lập đóng góp thuần của Consistency Loss (`M3 − M2b`) |

*(Nếu `M3 > M2b` có ý nghĩa thống kê, bước mở rộng tiếp theo mới tách thêm `M3_KL_only` vs `M3_Cos_only`.)*

### 3.3. Thước đo đăng ký trước (Pre-Registered Metrics), Thống kê & Cận tin cậy
1. **Thước đo chính cho Track A-StrictPhish (khóa ngưỡng trên `val_cal` ở mục tiêu `FPR ≤ 1%`, kèm kiểm tra quy tắc thống kê thứ tự trên tập âm độc lập):**
   - **Primary Metric:** `Recall@val_cal_FPR<=1%` trên nhóm **`naturally_urlless` phishing** và trên **tập phishing tổng sạch**, báo kèm `TP/P`, `FP/N` và **FPR thực đạt** (với cận trên nhị thức 95% Clopper-Pearson `1 − 0.05^(1/n)` khi `FP=0`) **tách riêng cho 5 nhóm âm độc lập**:
     1. `Enron Ham`
     2. `Non-Enron Legacy/Human Ham` (`CEAS_08`, `Ling`, `SpamAssassin`, `TREC07` ham — đủ `n ≫ 300` cụm để chứng nhận cận trên `FPR < 1%`)
     3. `Modern Synthetic BEC Ham` (`deepseek-v4-flash`, `qwen3-30b` — ghi rõ `n` cụm và cận trên nhị thức)
     4. `PhishFuzzer Valid` (tách riêng `Public` vs `Private/Manual`, tách `Seed` vs `Rephrased`)
     5. `PhishFuzzer Commercial Spam` (**Commercial Spam FPR** tách riêng khỏi Ham FPR)
2. **Thước đo bắt buộc chứng minh URL-Invariance (thay cho chỉ so F1 gộp):**
   - Trên cùng tập email có URL gốc: tính **Paired Flip Rate** (`%` email đổi quyết định giữa `text_canonical` và `text_url_dropped` sau khi tính lại 16 đặc trưng số) và **`mean |p(can) - p(drop)|`**, báo song song với `Recall` và `FPR` (tránh mô hình đoán hằng số đạt Flip Rate = 0).
3. **Thống kê suy luận ghép cặp theo cụm:**
   - **Paired Cluster Bootstrap (1.000 lần theo `cluster_group_id`)** tính 95% CI cho hiệu ghép cặp $\Delta = \text{Metric}(M3) - \text{Metric}(M2b)$ trên `Recall@FPR1%`, `Macro-F1`, và `Flip Rate`. Quy định trước tiêu chí bảo vệ giả thuyết: cận dưới 95% CI của `ΔRecall` dương (hoặc giảm `Flip Rate` rõ rệt trong khi `ΔRecall` không tụt quá ngưỡng biên `-0,5%`).
4. **Hiệu chuẩn xác suất (trên `val_cal` → chấm trên `test`):**
   - Báo đầy đủ **NLL, Brier Score, ECE** trước và sau Temperature Scaling (`float64` Brent) kèm tỷ lệ lớp của `val_cal`; ghi rõ Temperature Scaling (`T > 0`) không làm thay đổi ROC nhị phân mà nhằm hiệu chuẩn xác suất & entropy cho tầng gate C2.
5. **Track B 3 lớp (`PhishFuzzer`):**
   - Báo `Macro-F1`, ma trận nhầm lẫn `3×3`, `Conf@7 / TFS@7`, và **tách riêng kết quả trên `Seed` gốc vs `Rephrased`** cho cả Standard split và `Public → Private/Manual`.
6. **Ngân sách & đo chi phí thực tế trên Kaggle 1×T4 (15GB, 12h/phiên):**
   - Bước chạy đầu tiên trên T4 là **benchmark 200 bước optimizer sau warm-up** để đo thực tế `s/step`, VRAM đỉnh, suy ra thời gian/epoch chính xác trước khi chạy toàn bộ bảng ablation.
   - Đo độ trễ suy luận `p50 / p95` (ms/email), throughput (`emails/s`), và peak GPU/RAM cho bài toán chi phí.
   - **Ưu tiên chạy cặp ghép `M2b` vs `M3` cùng seed trước** trên `Track A-StrictPhish` + `Track A-WithWeakLLM`, rồi mới mở rộng sang `M1/M2`, `Track B`, `LOLO`, và thêm seed phụ nếu còn quota T4.

---

## 4. Điều chỉnh tiêu đề & phạm vi tuyên bố (khớp đúng những gì C1 chứng minh được)

- **Bỏ tuyên bố quá đà ở giai đoạn C1:**
  - Không khẳng định "URL-Agnostic" tuyệt đối cho tới khi `Flip Rate`, `mean |p_can - p_drop|`, và `Recall` trên `naturally_urlless` vượt ngưỡng đăng ký trước.
  - Không gọi kết quả trên `deepseek-v4-flash` / `qwen3-30b` là "Temporal Drift thuần 2026" — gọi đúng là **Cross-Generator & Synthetic BEC Domain Shift**.
  - Không gộp công khôi phục Unicode (`491/500`) của Sanitizer C5 vào độ bền của encoder C1, và không gọi các phép biến đổi cố định là "Adaptive Evasion" tổng quát (chỉ tuyên bố **robustness against tested surface obfuscation & entity/URL perturbation**).
  - Các tuyên bố về **Cost-Efficient Cascade** và **Faithfully Explainable** thuộc phạm vi kiểm định riêng của C2 và C3, không dùng kết quả C1 để suy diễn thay.

---

### Câu hỏi chốt cho Reviewer #2 (Vòng 2):
1. Bản thiết kế **V2.5 + C1.2** ở trên đã gỡ được toàn bộ điểm **Reject / Major Revision** bạn nêu ở vòng 1 chưa?
2. Còn **lỗ hổng ẩn nào** trong: (a) cách xây `Track A-StrictPhish` vs `Track A-WithWeakLLM`, (b) cách tách 4 phần `train / val_dev / val_cal / test`, (c) cách đổi hướng LOLO giữ cố định `test` & lọc cụm khỏi `train/val`, hoặc (d) bộ thước đo & bootstrap?
3. Về **Ablation `<ENT>` vs `<YEAR>/<EMAIL>`** (Mục 4 vòng 1): nên để lại làm 1 ablation nhanh trên `Track B` sau khi có kết quả `M3` hay cần làm ngay trong V2.5?
4. Chốt phán quyết cho kế hoạch triển khai này: **GO (code V2.5 + C1.2 và chạy benchmark T4)** hay **FIX FIRST (nêu đúng 1–3 điểm phải sửa trước)**?
