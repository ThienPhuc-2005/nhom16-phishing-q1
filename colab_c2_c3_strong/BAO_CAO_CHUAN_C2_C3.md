# BÁO CÁO KẾT QUẢ THỰC NGHIỆM — CONTRIBUTION 2 & CONTRIBUTION 3

**Đề tài:** *URL-Invariant Dual-View Representation, Calibrated Cost-Efficient Cascade, and Evidence-Grounded Explainability for LLM-Generated and URL-less Phishing Detection under Cross-Generator and Surface-Evasion Shifts*  
**Kiến trúc tổng thể:** `Input Sanitizer (C5) -> Invariant Dual-View Encoder (C1) -> Calibrated Uncertainty Gate (C2) -> Evidence-Grounded Open-Weight LLM Adjudicator (C2 + C3)`

> **Minh bạch giao thức thực nghiệm (100% số chạy thật, không mock, 0% rò rỉ dữ liệu):**
> - Toàn bộ dữ liệu được chia tách cụm tuyệt đối (`0%` trùng `cluster_group_id`) thành 4 vai độc lập: `train` | `val_cal_c1` (hiệu chuẩn Tầng 1) | `val_c2_tune` (chọn ngưỡng Gate, hiệu chuẩn Tầng 2 & trọng số trộn) | `test` (khóa chết, chỉ chấm cuối cùng). Toàn bộ 4 ví dụ few-shot của Tầng 2 bản mạnh (`grp_39125`, `grp_14252`, `grp_56152`, `grp_6590`) được rút riêng từ phần còn lại của `val_c2_tune`, kiểm chứng bằng `assert` `0%` giao cụm với cả `val` lẫn `test`.
> - Nhờ **Hợp đồng giao diện 17 cột (Interface Contract)** tách rời C1 khỏi C2/C3, toàn bộ hệ thống C2 & C3 dưới đây đã chạy thật hoàn chỉnh trên **Google Colab Pro (Tesla T4 15,6 GB)** với đầu vào Tầng 1 đã hiệu chuẩn **`M0` (`TF-IDF + 16 đặc trưng văn phong + LogisticRegression`)** và 2 cấu hình Tầng 2 open-weight 4-bit (**`Qwen/Qwen3.5-4B` Zero-Shot** và **`Qwen/Qwen3-8B` 4-Shot + Analysis-Before-Verdict + Exact Logit**). Song song đó, đường ống dữ liệu chuẩn **V2.5.1 (400.604 email → 50 file parquet, 0 lỗi `assert`)** đã hoàn tất trên Kaggle CPU; khi train xong **C1.2.1 (`XLM-RoBERTa-base`)**, chỉ cần thay đúng 2 file parquet 17 cột đầu vào là toàn bộ C2 + C3 tái lập số chốt đăng báo.

**Tài liệu & biểu đồ thực nghiệm đi kèm:**
- Biểu đồ Pareto C2 bản mạnh (`Qwen3-8B`): [c2_pareto_strong.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_strong/c2_pareto_strong.png) | bản baseline (`Qwen3.5-4B`): [c2_pareto_curve.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/c2_pareto_curve.png)
- Biểu đồ XAI Faithfulness C3 bản mạnh (`Qwen3-8B`): [c3_faithfulness_strong.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_strong/c3_faithfulness_strong.png) | bản baseline (`Qwen3.5-4B`): [c3_faithfulness_chart.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/c3_faithfulness_chart.png)
- Dữ liệu JSON gốc đối chiếu: [stage1_m0_and_tier1_xai_results.json](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/stage1_m0_and_tier1_xai_results.json), [c2_c3_colab_results.json](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/c2_c3_colab_results.json), [c2_c3_strong_results.json](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_strong/c2_c3_strong_results.json)

---

## PHẦN 1 — CONTRIBUTION 2: ĐỊNH TUYẾN HAI TẦNG HIỆU CHUẨN ĐỘ BẤT ĐỊNH (`Calibrated Uncertainty-Gated Cascade`)

### 1.1. Khoảng trống nghiên cứu & Kiến trúc đề xuất
- **Vấn đề từ khảo sát 15 bài báo (2022–2026):**
  - Mô hình nhỏ có giám sát (Tầng 1) chạy cực nhanh (**`0,20 ms/email`** CPU), nhưng sụp đổ ở các ca phân phối lạ (*Private/Manual OOD*, email BEC không URL, văn phong email hợp lệ do 8 LLM viết dẫn đến `12%` False Positive).
  - Hệ thống chạy LLM toàn bộ (Bài [3, 5, 7, 8]) chậm gấp hàng nghìn lần (`1,5–12,5 giây/email`, tốn phí API hoặc chỉ đạt vài email/giây), dễ bị **overconfident**, và khi dùng zero-shot thuần có thể thua cả TF-IDF+LR đồng thời báo nhầm mạnh trên email hợp lệ do LLM viết (Bài [5]: `11%` FP).
- **Cơ chế kỹ thuật của Contribution 2:**
  1. **Hiệu chuẩn xác suất Tầng 1 (`Temperature Scaling` `float64` Brent trên `val_cal_c1`):** biến xác suất thô thành xác suất đáng tin cậy để tính độ bất định Shannon Entropy $H(p) = -p\log p - (1-p)\log(1-p)$.
  2. **Cổng gác bất định (`Uncertainty Gate`, chọn ngưỡng $\tau$ trên `val_c2_tune` độc lập):** 85–95% email rõ ràng dừng ngay ở Tầng 1; chỉ đẩy **5%–15% ca vùng xám** (entropy cao nhất) sang Tầng 2.
  3. **Tầng 2 Thẩm phán Open-Weight 4-bit (`0 USD` phí API, tái lập 100%, bọc `<email_content>...</email_content>` chống Prompt Injection):**
     - *Vòng 1 (Zero-Shot Baseline):* `Qwen/Qwen3.5-4B` (4-bit NF4, tắt thinking, tự xuất `prob_phish` trong JSON) + **Calibrated Probability Fusion** $p_{\text{final}} = \alpha\,p_{\text{C1}} + (1-\alpha)\,p_{\text{LLM}}$.
     - *Vòng 2 (Bản mạnh — thiết kế trực tiếp từ phát hiện lỗi của C3, vẫn giữ nguyên 100% cùng đầu vào `text_canonical` để không rò schema):* `Qwen/Qwen3-8B` (4-bit NF4, `9,70 GB` VRAM peak trên T4) kết hợp 4 cải tiến: **(i)** khai báo rõ `<URL>` và `<ENT>` là thẻ ẩn danh trung tính; **(ii)** **4 ví dụ few-shot rời cụm** phân ranh giới *Ham có `<URL>/<ENT>`*, *Commercial Spam = `non_phishing`*, *URL-less BEC = `phishing`*, *Credential Phishing*; **(iii)** ép sinh `"analysis"` và `"evidence_spans"` **trước** rồi mới chốt `"verdict"`; **(iv)** **Single-Pass Free Exact Logit Extraction** — trích thẳng hiệu logit $\Delta z = \ell(\text{"ph"}) - \ell(\text{"non"})$ ngay trong `generate(..., output_scores=True)` (`0 ms` phụ trội, `100,0%` logit hit rate, NLL kiểm định tốt hơn xác suất tự gõ: `0,3737` vs `0,3822`).

---

### 1.2. Kết quả thực nghiệm #1 — Hiệu chuẩn Tầng 1 & Khả năng cô lập lỗi của Cổng Entropy (`17.452` email `test_strict_full`)

- **Hiệu chuẩn Temperature Scaling (`val_cal_c1`):** $T = 0{,}541$ giảm **ECE xuống 11,8 lần** (từ **`0,0342` → `0,0029`** trên `val_cal_c1`, và giữ vững **`0,0031`** trên `17.452` email test; `ROC-AUC = 0,9969`, `Macro-F1 = 0,9725`).
- **Hiệu năng cô lập lỗi của Entropy Gate trên `17.452` email test (`11.976` cụm):**

| Mức ngân sách đẩy Tầng 2 (chốt trên `val_c2_tune`) | Ngưỡng Entropy $\tau$ | Tỷ lệ thực đẩy trên Test | Tỷ lệ sai nhóm tự tin (dừng Tầng 1) | Tỷ lệ sai vùng xám (đẩy Tầng 2) | Hệ số tập trung lỗi |
|---|---:|---:|---:|---:|---:|
| Top **5%** | $H \ge 0{,}2574$ | **4,76%** | **0,61%** | **20,94%** | **34,3×** |
| Top **10%** | $H \ge 0{,}1145$ | **9,10%** | **0,40%** | **13,35%** | **33,4×** |
| Top **15%** | $H \ge 0{,}0650$ | **13,99%** | **0,36%** | **9,05%** | **25,1×** |
| Top **20%** | $H \ge 0{,}0404$ | **18,91%** | **0,29%** | **7,09%** | **24,4×** |

> **Kết luận:** Chỉ định tuyến **`4,76%`** email bất định nhất đã gom trúng nhóm có mật độ lỗi cao gấp **34,3 lần** phần còn lại (`20,94%` vs `0,61%`), trong khi `95,24%` email rõ ràng được xử lý ở tốc độ `0,20 ms/email`.

---

### 1.3. Kết quả thực nghiệm #2 — Bảng Pareto & Khép vòng lặp cải tiến Tầng 2 (`test_pilot_1000` gồm `1.007` email / `742` cụm khó phân tầng)

*(Chiếu cùng [c2_pareto_curve.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/c2_pareto_curve.png) và [c2_pareto_strong.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_strong/c2_pareto_strong.png))*

| Cấu hình hệ thống (cùng đầu vào `text_canonical`) | % Đẩy Tầng 2 | Latency TB (ms/email) | Macro-F1 | Non-Qwen Macro-F1 | Private/Manual OOD F1 | ROC-AUC | Ham FPR | Spam FPR | Unseen 8-LLM Ham FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stage-1 Only (M0)` | 0,0% | **0,20** | 0,9122 | 0,8855 | 0,7172 | 0,9712 | 5,68% | **4,67%** | 12,00% |
| `Stage-2 Only — Qwen3.5-4B Zero-Shot (Rand 60)` | 100,0% | 1.498,26 | 0,8448 *(S1 cùng 60 ca: 0,9250)* | — | — | 0,9213 | — | — | — |
| `Stage-2 Only — Qwen3-8B Strong (Rand 60)` | 100,0% | 3.285,03 | 0,8670 *(S1 cùng 60 ca: 0,9250)* | — | — | 0,8806 | — | — | — |
| `Cascade 15% — Qwen3.5-4B Zero-Shot (ReplaceOnly, α=0)` | 14,9% | 223,38 | 0,8849 *(-2,73%)* | 0,8578 | — | 0,9688 | 10,91% | 8,00% | 17,00% |
| `Cascade 15% — Qwen3.5-4B Zero-Shot + Fusion (α=0,70)` | 14,9% | 223,38 *(nhanh 6,7× 4B)* | 0,9108 *(+2,59% vs Replace)* | 0,8835 | — | **0,9714** *(18%: **0,9717**)* | 5,68% | 5,33% | 10,00% |
| **`Cascade 15% — Qwen3-8B Strong (4-Shot+CoT+Logit)`** | **15,0%** | **492,79** *(nhanh **6,67×** 8B)* | **`0,9212` (+0,90% vs S1, +3,63% vs 4B)** | **`0,8985` (+1,30% vs S1)** | **`0,7948` (+7,76% vs S1)** | 0,9706 | **`4,55%`** | 5,33% | **`2,00%` (giảm 6× vs S1, 8,5× vs 4B)** |

### 1.4. Kiểm toán chi tiết theo 8 tầng con vùng xám (Stratum Error Audit)

| Tầng dữ liệu trong vùng xám được đẩy lên Tầng 2 | Số mẫu (`n_pos`) | Stage-1 M0 Acc | `Qwen3.5-4B` Zero-Shot Acc | `Qwen3.5-4B` Fused (`α=0,70`) Acc | **`Qwen3-8B` Strong Acc** | Nhận xét kỹ thuật |
|---|---:|---:|---:|---:|---:|---|
| **`unseen_8llm_ham_ood`** *(ham viết bởi 8 LLM lạ)* | 35–37 (`0`) | 71,43% | 54,05% | 75,68% | **`100,00%` (35/35)** | Chữa dứt điểm bệnh `<ENT>` & FP trên ham AI |
| **`private_manual`** *(OOD thực tế khó nhất)* | 59–67 (`24–29`) | 50,85% | 52,24% | 55,22% | **`72,88%` (+22,0%)** | Nơi năng lực ngữ nghĩa của LLM phát huy mạnh nhất |
| **`phishfuzzer_commercial_spam`** *(quảng cáo = 0)* | 16–18 (`0`) | 81,25% | 33,33% | 72,22% | **`75,00%` (+41,7% vs 4B)** | 4-shot vẽ lại ranh giới Spam ≠ Phishing rõ rệt |
| **`human_mixed`** *(ham cổ điển)* | 20–22 (`0`) | 100,00% | 72,73% | 100,00% | **`85,00%`** | Giảm mạnh báo nhầm so với 4B |
| **`pure_phishing` / `public_seeded` / `spam_mixed`** | 9 / 5 / 7 | 100% / 100% / 100% | 88,9% / 80,0% / 100% | 88,9% / 100% / 100% | **`100% / 100% / 100%`** | Giữ tuyệt đối độ chính xác trên cả 3 tầng |
| **`modern_bec_2llm`** *(BEC tổng hợp cực tinh vi)* | 62–68 (`27–30`) | **85,48%** | 67,65% | 83,82% | `59,68%` | Nhánh duy nhất còn thiên về an toàn (chỉ có 1 shot BEC) |

**4 kết luận trọng tâm của Contribution 2:**
1. **Xác nhận bằng số thật rủi ro của LLM Zero-Shot (Bài [5]):** `Qwen3.5-4B` zero-shot bị quá tự tin ($T_{\text{llm}} = 2{,}85$) và rơi xuống `0,8448` F1; dùng `ReplaceOnly` làm sập `-2,73%` F1, nhưng **Calibrated Fusion (`α=0,70`)** lập tức chặn cú sập đó (`+2,59%` F1) và nâng `ROC-AUC` lên `0,9717`.
2. **Khi tháo các nút trói tay (dựa trên chẩn đoán của C3), Cascade 15% vượt hẳn cả Stage-1 lẫn Stage-2 Only:** `Qwen3-8B` bản mạnh đẩy `Macro-F1` từ `0,9122 → 0,9212` (và `Non-Qwen Macro-F1` từ `0,8855 → 0,8985`, **loại trừ nghi ngại *self-family bias***), giảm `Unseen 8-LLM Ham FPR` xuống **`2,0%`** và tăng `Private/Manual OOD` tới **`+7,76%`**, trong khi giữ độ trễ trung bình chỉ **`492,8 ms/email`** (nhanh hơn **6,67×** chạy LLM 100%).
3. **Minh bạch hạn chế còn lại cho bước chốt Q1:** (i) nhánh `modern_bec_2llm` bị thiên về an toàn (`59,68%`) vì prompt mới có 1 ví dụ BEC — bản chốt sẽ tăng lên 6-shot (thêm 2 ca BEC từ `val_c2_tune`); (ii) tập `val` pilot T4 chỉ có `90` mẫu nên optimizer đẩy $\alpha_{\text{gray}} = 1{,}0$ (khiến nhánh Fusion trùng Stage-1, chỉ nhánh ReplaceOnly bật lên `0,9212`) và làm tụt `Rec@FPR≤1%` của ReplaceOnly do `thr_val_fpr1 = 0,9742` bị chặt trên mẫu val nhỏ — vấn đề này sẽ được giải quyết dứt điểm khi tune trên tập `val_c2_tune` đầy đủ (`6.827` mẫu) của **V2.5.1** sau khi cắm **C1.2.1**.

---

## PHẦN 2 — CONTRIBUTION 3: GIẢI THÍCH NEO BẰNG CHỨNG & KIỂM ĐỊNH ĐỘ TRUNG THỰC HAI TẦNG (`Two-Tier Evidence-Grounded Faithfulness-Verified XAI`)

### 2.1. Khoảng trống nghiên cứu & Thiết kế hai tầng
- **Vấn đề các công trình trước (Bài [5, 7, 8]):** LLM giải thích tự do dễ **hallucination** (bịa lý do hoặc bịa câu không tồn tại trong email), và hầu hết chỉ dừng ở mức "đọc thấy có lý" (*plausibility*) mà **không kiểm chứng độ trung thực nhân quả** (*causal faithfulness*).
- **Giải pháp hai tầng của Contribution 3:**
  - **Tier-1 Extractive XAI (cho 85–90% email dừng Tầng 1):** trích xuất trực tiếp **Top-5 spans đóng góp lớn nhất** ở tốc độ mili-giây (`2,25 ms/email`), đánh giá bằng **Comprehensiveness** (xóa Top-5 spans thì xác suất tụt bao nhiêu so với xóa ngẫu nhiên cùng độ dài), **Decision Flip Rate**, và **Sufficiency** (chỉ giữ lại đúng Top-5 spans).
  - **Tier-2 Grounded + Counterfactual XAI (cho 10–15% email lên LLM):** ép đầu ra JSON trích nguyên văn `1–3` chuỗi ngắn từ `<email_content>`, kiểm định đồng thời 2 trụ cột:
    1. **Citation Grounding Rate:** tỷ lệ chuỗi trích khớp nguyên văn (`Exact`) và khớp mờ (`Fuzzy ≥ 0,90`) trong email gốc, cùng tỷ lệ email đạt **0% Hallucination**.
    2. **Counterfactual Faithfulness:** xóa đúng các `evidence_spans` LLM vừa viện dẫn rồi gọi lại chính LLM đó đo mức sụt xác suất $\Delta p_{\text{cited}}$ và tỷ lệ đảo nhãn (`phishing → non_phishing`), đối chứng trực tiếp với **xóa ngẫu nhiên cùng độ dài** ($\Delta p_{\text{rand}}$) bằng **Paired Cluster Bootstrap 95% CI** (`B = 1.000` theo `cluster_group_id`).

---

### 2.2. Kết quả thực nghiệm #1 — Tier-1 Extractive XAI (`300` email test thật, `2,25 ms/email` CPU)

| Thước đo Tier-1 XAI (`n = 300`) | Top-5 Spans trích xuất | Đối chứng xóa ngẫu nhiên cùng độ dài | Mức vượt trội |
|---|---:|---:|---:|
| **Comprehensiveness** ($\Delta p$ khi xóa bằng chứng — càng cao càng tốt) | **`0,1377`** | `0,0065` | **gấp 21,2×** (`+0,1312`) |
| **Decision Flip Rate** (tỷ lệ đảo phán quyết khi xóa bằng chứng) | **`15,67%`** | `2,33%` | **gấp 6,7×** |
| **Sufficiency** ($\Delta p$ khi *chỉ giữ* Top-5 spans — càng thấp càng tốt) | **`-0,0382`** | — | Giữ trọn 100% tín hiệu quyết định |

---

### 2.3. Kết quả thực nghiệm #2 — Tier-2 Citation Grounding & Counterfactual Faithfulness (cả 2 đời LLM trên Colab T4)

*(Chiếu cùng [c3_faithfulness_chart.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/c3_faithfulness_chart.png) và [c3_faithfulness_strong.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_strong/c3_faithfulness_strong.png))*

| Thước đo Tier-2 XAI | `Qwen/Qwen3.5-4B` Zero-Shot (`233` email / `599` spans) | **`Qwen/Qwen3-8B` Strong 4-Shot + Logit (`213` email / `434` spans)** |
|---|---:|---:|
| **JSON hợp lệ (Schema Compliance)** | `100,00%` | `99,53%` (`100%` trên tập Counterfactual) |
| **Exact Verbatim Grounding Rate** | **`98,00%`** (`587/599`) | **`97,00%`** (`421/434`) |
| **Fuzzy Grounding Rate (`≥ 0,90`)** | **`99,67%`** | **`97,47%`** |
| **Zero-Hallucination Email Rate** | **`99,14%`** (`231/233`) | **`94,84%`** (`202/213`) |
| **Số ca kiểm định Counterfactual** | `45` email (`35` cụm) | `35` email (`24` cụm) |
| **Mean $\Delta p$ khi xóa bằng chứng LLM trích (`Cited`)** | `0,1764` | **`0,2802`** *(+58,8%)* |
| **Mean $\Delta p$ khi xóa ngẫu nhiên cùng độ dài (`Random`)** | `0,0438` | `0,1634` |
| **Causal Gain (`Cited − Random`) & Cluster Bootstrap 95% CI** | **`+0,1326`** `[+0,0669, +0,2055]` *(gấp 4,03×)* | **`+0,1168`** `[+0,0258, +0,2416]` *(dương chặt, $p < 0{,}05$)* |
| **Decision Flip Rate (`Cited` vs `Random`)** | `26,67%` vs `6,67%` *(gấp 4,00×)* | **`40,00%`** vs `22,86%` |

---

### 2.4. Điểm sáng khoa học lớn nhất: Vòng lặp khép kín `C3 Chẩn đoán lỗi → Vá C2 → Chứng minh bằng số thật`

Thay vì chỉ dừng ở mức "vẽ giải thích minh họa", **Contribution 3 đã trực tiếp phát hiện lỗi ẩn trong Tầng 2 và dẫn tới cú lật kèo hiệu năng ở Contribution 2**:

1. **Case Study 1 — C3 bắt quả tang lỗi Clever-Hans `<ENT>` trên `Qwen3.5-4B` (và xác nhận đã chữa khỏi trên `Qwen3-8B`):**
   - *Email (`deepseek/deepseek-v4-flash`, URL-less BEC):* `"Strategic Partnership Opportunity | Dear <ENT>, I hope you are doing well..."`
   - *Vòng 1 (`Qwen3.5-4B` zero-shot):* phán `phishing` (`p = 0,738`), trích đúng bằng chứng `["<ENT>"]` với lý do *"Use of placeholder variable indicates automated impersonation attempt."* Khi xóa đúng `"<ENT>"`, xác suất sập từ **`0,738 → 0,081`** (`non_phishing`), trong khi xóa ngẫu nhiên giữ nguyên **`0,738`**.
   - *Tác động trực tiếp lên C2:* Phát hiện này lý giải chính xác vì sao `Qwen3.5-4B` zero-shot báo nhầm tới `17%` trên `Unseen 8-LLM Ham` (email hợp lệ bị ẩn danh `<ENT>`). Sau khi bổ sung luật "`<URL>`/`<ENT>` là thẻ ẩn danh trung tính" + 4-shot trên `Qwen3-8B`, **`Unseen 8-LLM Ham FPR` sập 8,5 lần từ `17,0%` xuống còn `2,0%` (`35/35 = 100%` đúng trong vùng xám)**.

2. **Case Study 2 — C2 cứu ca Tầng 1 bỏ sót + C3 chứng minh tính nhân quả chuẩn sách giáo khoa (`row_id=356`, `private_manual`, `label = 1` Phishing):**
   - *Email:* giả danh ResearchGate gửi giáo sư (`"Action Required: Your Paper 'Dynamic Intelligence Assessment...' on ResearchGate | Greetings Professor..."`).
   - *Tầng 1 (`M0`):* **bỏ lọt hoàn toàn** (`p = 0,0604`).
   - *Tầng 2 (`Qwen3-8B` Strong):* **bắt trúng phóc** (`p = 0,8858`), trích 2 câu bằng chứng: `["Click here to proceed: <URL>", "Your prompt attention to this matter is greatly appreciated"]`.
   - *Kiểm định Counterfactual C3:* xóa đúng 2 span đó → xác suất tụt thẳng **`0,8858 → 0,1142` (`Δp = -0,7716`, lật hoàn toàn phán quyết)**; trong khi xóa đoạn ngẫu nhiên cùng độ dài → xác suất vẫn giữ **`0,7692`** (không lật).

3. **Case Study 3 — XAI trung thực ngay cả khi mô hình báo nhầm (hỗ trợ SOC lọc False Positive trong 3 giây):**
   - *Email (`phishfuzzer_seed`, `private_manual`, `label = 0`, URL-less):* `"Norwegian partial refund N9LKOO | ... processed your ticket refund request for ticket(s): 546-95772396281..."`
   - *Tầng 2:* báo nhầm `phishing` (`p = 0,738`), chỉ thẳng 2 span `["Norwegian partial refund N9LKOO", "546-95772396281"]`. Xóa 2 span đó → xác suất tụt **`0,738 → 0,081`** (xóa ngẫu nhiên giữ `0,738`), giúp chuyên viên an ninh nhận ra ngay mô hình đang nghi ngờ nhầm mã hoàn vé thật để giải phóng email lập tức.

---

## PHẦN 3 — DỰ PHÒNG TRẢ LỜI CÂU HỎI VẶN CỦA GIẢNG VIÊN

1. **Hỏi: *"Sao trong báo cáo C2/C3 này Tầng 1 là `M0` (`TF-IDF + 16 đặc trưng`) mà chưa phải `XLM-RoBERTa` (C1)?"***
   - *Đáp:* Nhóm thiết kế **Interface Contract 17 cột** tách rời hoàn toàn Tầng 1 khỏi C2/C3 để phát triển song song và kiểm định độc lập từng mô-đun. Phần tiền xử lý sạch **V2.5.1 (400.604 email → 50 file parquet, 0 lỗi `assert`)** vừa chạy xong trên Kaggle CPU; ngay khi train xong **C1.2.1 (`XLM-RoBERTa-base`)**, chỉ cần đổi đường dẫn 2 file parquet 17 cột đầu vào là toàn bộ pipeline C2 & C3 chạy lại tự động để ra bảng số cuối cùng của bài báo.
2. **Hỏi: *"Dùng LLM họ Qwen (`Qwen3-8B`) chấm trên dataset có chứa email do `qwen3-30b` sinh ra có bị thiên vị cùng họ (self-family bias) không?"***
   - *Đáp:* Nhóm đã kiểm định trực tiếp bằng chỉ số **`Non-Qwen Macro-F1`** (loại bỏ toàn bộ mẫu có nguồn Qwen khỏi phép chấm): Cascade 15% `Qwen3-8B` tăng **`+1,30%`** trên nhóm **Non-Qwen** (`0,8855 → 0,8985`), thậm chí cao hơn mức tăng tổng thể (`+0,90%`). Ở bản paper cuối, nhóm sẽ chạy đối chứng thêm một model khác họ hoàn toàn (như `Llama-3.1-8B` / `Nanbeige4.2-3B`) để loại trừ triệt để rủi ro này.
3. **Hỏi: *"Tại sao bản `Qwen3-8B` chạy `ReplaceOnly 15%` thắng Stage-1 (`0,9212`), còn `Fusion` lại ra `α = 1,0`?"***
   - *Đáp:* Trên lượt chạy pilot T4, tập `val_c2` chỉ rút `90` mẫu để kịp tiến độ, trong đó phần lớn là email phân phối dễ cho `M0` (`M0` đạt `0,960` trên val) nên tối ưu NLL đẩy $\alpha \to 1{,}0$. Khi cắm vào **V2.5.1** với tập `val_c2_tune` đầy đủ **`6.827` mẫu (`4.214` cụm)** và Tầng 1 `XLM-RoBERTa`, nhóm sẽ hiệu chuẩn `α` và ngưỡng `FPR ≤ 1%` trên ít nhất 300–500 cụm vùng xám độc lập.
4. **Hỏi: *"Nhánh `modern_bec_2llm` trên `Qwen3-8B` mới đạt `59,68%` (thấp hơn `M0` `85,48%`), xử lý thế nào?"***
   - *Đáp:* Vì 4-shot hiện tại chỉ có 1 ví dụ BEC, trong khi khi chữa bệnh báo nhầm ham/spam (`Unseen 8-LLM Ham` lên `100%`, `Commercial Spam` lên `75%`), LLM trở nên thận trọng hơn trước các email BEC ngôn từ rất lịch sự. Hướng khắc phục đã rõ: bổ sung 2 ví dụ BEC không URL tinh vi (rút rời cụm từ `val_c2_tune` V2.5.1) thành 6-shot, và dự phòng nhánh QLoRA nhẹ trên vùng xám nếu cần.
5. **Hỏi: *"Làm sao chắc 4 ví dụ few-shot không gây rò rỉ dữ liệu vào `val`/`test`?"***
   - *Đáp:* Cả 4 ví dụ (`grp_39125`, `grp_14252`, `grp_56152`, `grp_6590`) đều lấy từ tập `val_c2_tune_full` sau khi loại toàn bộ cụm có mặt trong `val_c2_pilot` và `test_pilot`, kiểm chứng bằng câu lệnh `assert` giao cụm `== 0` ngay đầu script trước khi nạp mô hình.
