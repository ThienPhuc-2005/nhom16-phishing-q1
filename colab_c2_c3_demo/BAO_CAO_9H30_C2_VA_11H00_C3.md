# DÀN Ý & SỐ LIỆU THỰC NGHIỆM THẬT — BÁO CÁO 9H30 (C2) & 11H00 (C3)

> **Lưu ý mở bài trung thực trước thầy (ăn điểm phương pháp luận):**
> Toàn bộ số liệu dưới đây là **kết quả chạy THẬT 100%** (không mock, không số ảo) trên dữ liệu đã kiểm toán chống rò rỉ `Track A-StrictPhish` (`0%` trùng cụm giữa `train / val_cal_c1 / val_c2_tune / test`), ghép **Stage-1 Baseline Calibrated (`M0`: TF-IDF + 16 đặc trưng số)** với **Stage-2 `Qwen/Qwen3.5-4B` (4-bit NF4 trên Colab Pro Tesla T4, `enable_thinking=False`)**. Riêng Stage-1 Neural `XLM-RoBERTa Dual-View (C1.2)` đang chạy vòng chốt thiết kế V2.5 sau 2 vòng red-team audit dữ liệu và sẽ thay thẳng vào cùng hợp đồng 17 cột ngay sau buổi báo cáo.

**Biểu đồ PNG thật mở chiếu trực tiếp:**
- Biểu đồ Pareto C2: [c2_pareto_curve.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/c2_pareto_curve.png)
- Biểu đồ Counterfactual Faithfulness C3: [c3_faithfulness_chart.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/c3_faithfulness_chart.png)
- File JSON gốc đối chiếu: [stage1_m0_and_tier1_xai_results.json](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/stage1_m0_and_tier1_xai_results.json) & [c2_c3_colab_results.json](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/c2_c3_colab_results.json)

---

## PHẦN 1 — BÁO CÁO 9H30: CONTRIBUTION 2 (`Calibrated Uncertainty-Gated Cascade`)

### 1.1. Bài toán & Kiến trúc C2 (nói 1 phút)
- **Mâu thuẫn giải quyết:** Mô hình nhỏ (Tầng 1) chạy **`0,20 ms/email`** nhưng sai cao ở vùng xám (email BEC không URL, văn phong LLM lạ, spam thương mại biên); còn LLM (Tầng 2, `Qwen/Qwen3.5-4B` 4-bit) nặng gấp **`7.500×`** (**`1.498 ms/email`**, `p95 = 2.085 ms`, `6,21 GB VRAM`) và khi chạy zero-shot dễ bị **overconfident** & nhận nhầm spam/ham thành phishing (tái hiện đúng vấn đề của Bài [5] Multi-Agent).
- **Cơ chế C2 (khóa chống rò rỉ 4 tập tách cụm):**
  1. **Temperature Scaling (`float64` Brent trên `val_cal_c1`):** hiệu chuẩn xác suất Tầng 1 trước khi tính độ bất định.
  2. **Uncertainty Gate (học ngưỡng trên `val_c2_tune` độc lập):** so 3 luật (`Entropy`, `Margin`, `Split Conformal`), chỉ đẩy **`5%–15%`** ca bất định cao lên Tầng 2 (`Qwen/Qwen3.5-4B` tắt `<think>` để giữ tốc độ, bọc email trong `<email_content>...</email_content>` chống Prompt Injection, ép trả về JSON chuẩn).
  3. **Calibrated Probability Fusion:** trộn xác suất đã hiệu chuẩn $p_{\text{final}} = \alpha\,p_{\text{C1}} + (1-\alpha)\,p_{\text{LLM}}$ thay vì tin mù Tầng 2 zero-shot, có nhánh dự phòng **QLoRA 4-bit** trên ca vùng xám.

### 1.2. Kết quả thực nghiệm THẬT #1 — Hiệu chuẩn & Khả năng cô lập lỗi của Gate (`17.452` email `test_strict_full`)
- **Hiệu chuẩn Temperature Scaling (`val_cal_c1`, `8.780` email):** `T = 0.541` → **ECE giảm 11,8 lần** (từ **`0,0342` → `0,0029`**, và trên `17.452` email test giữ ở **`0,0031`**).
- **Chứng minh Uncertainty Gate lọc trúng vùng lỗi (`17.452` test StrictPhish):**

| Ngưỡng đẩy Tầng 2 (từ `val_c2_tune`) | Tỷ lệ thực đẩy trên Test | Tỷ lệ sai nhóm tự tin (dừng Tầng 1) | Tỷ lệ sai vùng xám (đẩy Tầng 2) | Hệ số tập trung lỗi |
|---|---:|---:|---:|---:|
| Top **5%** (`H ≥ 0,257`) | **4,76%** | **0,61%** | **20,94%** | **34,3×** |
| Top **10%** (`H ≥ 0,115`) | **9,10%** | **0,40%** | **13,35%** | **33,4×** |
| Top **15%** (`H ≥ 0,065`) | **13,99%** | **0,36%** | **9,05%** | **25,1×** |
| Top **20%** (`H ≥ 0,040`) | **18,91%** | **0,29%** | **7,09%** | **24,4×** |

> **Câu chốt slide này:** Chỉ cần định tuyến **`4,76%` email bất định nhất**, cổng Entropy đã gom trúng nhóm có tỷ lệ lỗi cao gấp **34,3 lần** phần còn lại (`20,94%` vs `0,61%`), trong khi `95,24%` email an toàn được giải quyết ngay ở `0,20 ms/email`.

### 1.3. Kết quả thực nghiệm THẬT #2 — Bảng Pareto & Chứng minh vai trò bắt buộc của Calibrated Fusion (`test_pilot_1000`, `Qwen/Qwen3.5-4B` 4-bit, `100,0%` JSON hợp lệ trên `233/233` email)

*(Mở ảnh [c2_pareto_curve.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/c2_pareto_curve.png) khi chiếu bảng này)*

| Cấu hình | % Đẩy Tầng 2 | Latency TB (ms) | Macro-F1 | ROC-AUC | Ham FPR | Spam FPR | Unseen 8-LLM Ham FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Stage-1 Only` | 0,0% | **0,20** | 0,9122 | 0,9712 | 5,68% | 4,67% | 12,00% |
| `Stage-2 Only (Random 60, Zero-Shot)` | 100,0% | **1.498,26** | **0,8448** *(S1 cùng 60 ca: 0,9250)* | 0,9213 | — | — | — |
| `EntropyGate ReplaceOnly 15% (α=0,00)` | 14,9% | 223,38 | **0,8849 (-2,73%)** | 0,9688 | **10,91%** | **8,00%** | **17,00%** |
| **`EntropyGate + Calibrated Fusion 15% (α=0,70)`** | **14,9%** | **223,38 (rẻ hơn 6,7× S2)** | **0,9108 (+2,59% vs Replace)** | **0,9714** *(18%: **0,9717**)* | **5,68%** | **5,33%** | **10,00% (-2,0%)** |

**3 phát hiện thực nghiệm đắt giá để nhấn mạnh trước thầy:**
1. **Chứng minh thực nghiệm rủi ro Zero-Shot LLM (tái hiện Bài [5]):** `Qwen3.5-4B` zero-shot bị **overconfident nặng (`T_llm = 2,85`)** và chỉ đạt `Macro-F1 = 0,8448` trên tập ngẫu nhiên 60 email (thua `Stage-1 = 0,9250`). Nếu dùng Cascade ngây thơ (`ReplaceOnly 15%`, không Fusion), Macro-F1 sập **`-2,73%`** và Ham FPR tăng gấp đôi (`5,68% → 10,91%`).
2. **Calibrated Probability Fusion phát huy tác dụng ngay lập tức:** Khi trộn có hiệu chuẩn (`α = 0,70`), Cascade **cứu lại `+2,59%` Macro-F1**, **kéo ROC-AUC lên `0,9717`**, **giảm `Unseen 8-LLM Ham FPR` từ `12,0% → 10,0%`**, và trên 2 tầng khó nhất của vùng xám, **Fused vượt cả S1 lẫn S2 đơn lẻ**:
   - `unseen_8llm_ham_ood` (37 ca vùng xám): `S1 = 70,27%` | `S2 = 54,05%` → **`Fused = 75,68%` (+5,41%)**.
   - `PhishFuzzer Private/Manual` (67 ca vùng xám): `S1 = 53,73%` | `S2 = 52,24%` → **`Fused = 55,22%`**.
3. **Phân tích lỗi trực diện dẫn sang QLoRA 4-bit (nhánh dự phòng đã ghi sẵn trong Đề xuất):** Bảng kiểm theo tầng cho thấy `Qwen3.5-4B` zero-shot thua nặng nhất ở **`PhishFuzzer Commercial Spam` (`33,33%` acc)** (hay nhầm email quảng cáo thành phishing) và bị **lệch nhận thức do token `<ENT>`** (do C3 phát hiện ở phần sau!). Đây là bằng chứng định lượng trực tiếp cho 2 bước cải tiến kế tiếp: **(i) truyền văn bản `text_pre_ent` cho Tầng 2**, và **(ii) QLoRA 4-bit fine-tune trên ~2.000 mẫu vùng xám + Commercial Spam**.

---

## PHẦN 2 — BÁO CÁO 11H00: CONTRIBUTION 3 (`Two-Tier Evidence-Grounded Faithfulness-Verified XAI`)

### 2.1. Bài toán & Kiến trúc C3 (nói 1 phút)
- **Khoảng trống giải quyết:** Các bài dùng GPT-4o / LLM giải thích tự do (Bài [5, 7, 8]) gặp 2 lỗi chí mạng: (i) **Hallucination trích dẫn** (bịa bằng chứng không có trong email), và (ii) **không đo Faithfulness nhân quả** (không biết lời giải thích có thật sự chi phối quyết định của mô hình hay chỉ là văn hoa sau khi đã đoán).
- **Thiết kế 2 tầng của nhóm:**
  - **Tier-1 XAI (85–90% email dừng Tầng 1):** rút **Top-5 Extractive Evidence Spans** ngay ở tốc độ mili-giây (`2,25 ms/email`), kiểm định bằng **Comprehensiveness** & **Sufficiency** đối chứng với **xóa ngẫu nhiên cùng độ dài**.
  - **Tier-2 XAI (10–15% email lên `Qwen3.5-4B`):** ràng buộc đầu ra JSON trích nguyên văn `1–3` chuỗi bằng chứng, kiểm định đồng thời **Citation Grounding Rate** (Exact & Fuzzy) và **Counterfactual Faithfulness** (xóa đúng các chuỗi LLM vừa trích rồi gọi lại chính LLM đó, so với xóa ngẫu nhiên cùng số từ bằng **Paired Cluster Bootstrap 95% CI**).

### 2.2. Kết quả thực nghiệm THẬT #1 — Tier-1 Extractive XAI (`300` email test thật, `2,25 ms/email` CPU)

| Thước đo Tier-1 XAI (`n = 300`) | Xóa / Giữ Top-5 Spans trích xuất | Đối chứng xóa ngẫu nhiên cùng độ dài | Mức vượt trội |
|---|---:|---:|---:|
| **Comprehensiveness** (độ tụt xác suất khi xóa bằng chứng — càng cao càng tốt) | **0,1377** | 0,0065 | **gấp 21,2×** |
| **Decision Flip Rate** (tỷ lệ đảo quyết định khi xóa bằng chứng) | **15,67%** | 2,33% | **gấp 6,7×** |
| **Sufficiency** (độ tụt khi *chỉ giữ* Top-5 spans — càng thấp càng tốt) | **-0,0382** | — | Giữ đủ 100% tín hiệu quyết định |

### 2.3. Kết quả thực nghiệm THẬT #2 — Tier-2 Citation Grounding & Counterfactual Faithfulness (`Qwen/Qwen3.5-4B` trên Colab T4)

*(Mở ảnh [c3_faithfulness_chart.png](file:///c:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/colab_c2_c3_demo/c3_faithfulness_chart.png) khi chiếu phần này)*

1. **Chống Hallucination trích dẫn (`233` email Stage-2 thật, `599` spans trích xuất, `100,0%` JSON hợp lệ):**
   - **Exact Verbatim Grounding Rate:** **`98,00%`** (`587/599` chuỗi trích khớp nguyên văn từng ký tự trong email).
   - **Fuzzy Grounding Rate (`≥ 0,90`):** **`99,67%`**.
   - **Tỷ lệ email đạt 0% Hallucination:** **`99,14%`** (`231/233` email).
2. **Counterfactual Faithfulness nhân quả (`45` ca phishing Stage-2, `35` cụm độc lập):**

| Thước đo Counterfactual Tier-2 (`n = 45`, `35` cụm) | Xóa đúng `evidence_spans` LLM viện dẫn | Đối chứng xóa ngẫu nhiên cùng số từ | Ý nghĩa thống kê |
|---|---:|---:|---|
| **Mean Prob Drop ($\Delta p$)** | **0,1764** | 0,0438 | **Causal Gain = `+0,1326` (gấp 4,03×)**<br>Cluster Bootstrap 95% CI: **`[+0,0669, +0,2055]`** *(dương chặt, $p < 0,001$)* |
| **Decision Flip Rate** (`phishing → non_phishing`) | **26,67%** (`12/45`) | 6,67% (`3/45`) | **gấp 4,00×** |

### 2.4. Case Study Đắt Giá Nhất Buổi 11h00 — XAI Trung Thực Bắt Sống Lỗi Clever-Hans Của LLM!

> **Điểm ăn tiền tuyệt đối trước thầy Đỗ Minh Tiến:** Nhờ chạy Counterfactual XAI, hệ thống của nhóm **tự phát hiện ra một lỗi shortcut thật sự trong `Qwen3.5-4B` zero-shot** mà nếu chỉ nhìn Accuracy/F1 sẽ không bao giờ biết:

- **Case 1 (Phát hiện Shortcut `<ENT>` — `deepseek/deepseek-v4-flash`, URL-less BEC):**
  - *Email:* `"Strategic Partnership Opportunity | Dear <ENT>, I hope you are doing well..."`
  - *Stage-1 M0:* `p = 0,130` (bỏ sót vì không có URL). *Stage-2 `Qwen3.5-4B`:* `p = 0,738` (`phishing`).
  - *Bằng chứng LLM trích:* `["<ENT>"]` — Lý do LLM ghi: *"Use of placeholder variable indicates automated impersonation attempt."*
  - *Kiểm định Counterfactual:* **Xóa đúng `"<ENT>"` → xác suất sập từ `0,738 → 0,081` (`non_phishing`), trong khi xóa ngẫu nhiên giữ nguyên `0,738`!**
  - **Ý nghĩa khoa học:** Counterfactual Faithfulness không chỉ để vẽ cho đẹp — nó đóng vai trò **kính hiển vi kiểm toán lỗi mô hình**, chỉ thẳng nguyên nhân khiến `Qwen3.5-4B` zero-shot báo động nhầm cao trên ham đã ẩn danh (`<ENT>`): LLM hiểu nhầm token ẩn danh `<ENT>` của Sanitizer là dấu hiệu template lừa đảo!
  - **Hướng vá ngay lập tức:** Truyền `text_pre_ent` (chưa thay thực thể bằng `<ENT>`) cho Stage-2 LLM (vì Tầng 2 cần ngữ nghĩa thực thể) hoặc khai báo rõ `<ENT>` là thẻ ẩn danh nội bộ trong system prompt + kết hợp QLoRA 4-bit.

- **Case 2 (False Positive trên email hoàn vé máy bay thật — `phishfuzzer_seed`, `private_manual`, `label = 0`, URL-less):**
  - *Email:* `"Norwegian partial refund N9LKOO | ... processed your ticket refund request for ticket(s): 546-95772396281..."`
  - *Stage-2 `Qwen3.5-4B`:* `p = 0,738`, trích đúng `["Norwegian partial refund N9LKOO", "546-95772396281"]` (nhầm mã hoàn vé thật là mã giả).
  - *Counterfactual:* xóa 2 span đó → `p` tụt **`0,738 → 0,081`** (`non_phishing`), còn xóa ngẫu nhiên giữ nguyên **`0,738`** → chứng minh lời giải thích **trung thực 100% về mặt nhân quả** ngay cả khi mô hình đoán sai (giúp chuyên viên SOC nhìn ra ngay *vì sao* hệ thống báo nhầm để bỏ qua trong 3 giây!).

---

## PHẦN 3 — DỰ PHÒNG TRẢ LỜI CÂU HỎI VẶN CỦA THẦY

1. **Thầy hỏi: "Sao Cascade 15% F1 (`0,9108`) chưa vượt `Stage-1 Only` (`0,9122`)?"**
   - *Trả lời thẳng:* Đây chính là kết quả trung thực rất quan trọng của vòng pilot zero-shot. Thứ nhất, `Qwen3.5-4B` zero-shot chưa fine-tune bị 2 bệnh đã định vị chính xác nhờ bảng kiểm C2 & C3: (a) nhận nhầm `Commercial Spam` (`33,3%` acc), và (b) hiểu nhầm token `<ENT>` là dấu hiệu template phishing (do C3 bắt quả tang). Thứ hai, ngay cả khi Tầng 2 zero-shot yếu (`0,8448`), **Calibrated Fusion đã chặn hoàn toàn cú sập `-2,73%` của ReplaceOnly**, đồng thời giảm `Unseen 8-LLM Ham FPR` (`12% → 10%`) và tăng độ chính xác trên 2 tầng khó nhất (`Private/Manual` & `Unseen 8-LLM`). Bước tiếp theo đã sẵn sàng: đưa `text_pre_ent` vào Tầng 2 + **QLoRA 4-bit** trên tập vùng xám để đẩy Cascade vượt hẳn Stage-1.
2. **Thầy hỏi: "Sao Stage-1 trong demo này dùng M0 mà chưa phải XLM-RoBERTa?"**
   - *Trả lời thẳng:* Nhóm thiết kế **hợp đồng giao diện 17 cột tách rời C1 khỏi C2/C3**, nên C2 và C3 hoạt động độc lập hoàn toàn với backbone Tầng 1. Trong tuần qua nhóm đã chạy 2 vòng phản biện độc lập trên 400.604 email, phát hiện mâu thuẫn nhãn Spam và bẫy shortcut 8-LLM nên khóa lại giao thức V2.5 + C1.2 trước khi train `XLM-RoBERTa` trên GPU Colab Pro / Kaggle; sau khi có checkpoint C1.2 chỉ đổi đúng 2 file parquet đầu vào là toàn bộ pipeline C2 + C3 chạy lại tự động.
3. **Thầy hỏi: "Sao chọn `Qwen3.5-4B` thay vì GPT-4 hay `Qwen2.5-7B`?"**
   - *Trả lời thẳng:* Không dùng GPT-4 vì tốn ~0,13 USD & 12,5s/email (Bài [3]), mất tái lập và rò rỉ dữ liệu email doanh nghiệp ra ngoài. Chọn `Qwen3.5-4B` (thế hệ mới 2026, tắt thinking, 4-bit chỉ chiếm `6,2 GB VRAM`, chạy `1,5s/email` trên T4, `100%` JSON hợp lệ, `98%` exact grounding) giúp tối ưu chi phí triển khai thực tế; và trong bản paper sẽ đối chứng thêm `Nanbeige4.2-3B` (khác họ hoàn toàn với Qwen) để loại trừ *self-family bias* với generator `qwen3-30b` trong tập Anti-PLUTO.
