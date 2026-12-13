# Khi nào LLM thực sự thay đổi phán quyết? Kiểm toán quyết định cho hệ tầng chọn lọc phát hiện email phishing dưới ngân sách báo nhầm

**Nhóm 16 — Học máy cho Bảo mật · Bản thảo đầy đủ Round 6 (ngày 13/12/2026)**
- **Phạm vi dữ liệu và trạng thái công bố:** Hệ tầng hai tầng cố định (`C1`: XLM-RoBERTa-base + 16 đặc trưng văn bản không siêu dữ liệu; cổng `G4` `OODGate_1pct`; tầng hai LLM lượng tử hóa 4-bit `Qwen/Qwen3.5-9B` và `google/gemma-4-12B-it`). Tập nội bộ (`18.575`), `8-LLM âm` (`10.035`), `PhishPLENS` (`755`) và `PhishVal v3` (`2.000`) là **phân tích hồi cứu** trên dự đoán khóa Round 4D/5. Riêng nguồn ngoài thứ ba **`E-PhishLLM`** (`2.000` thư / `1.999` cụm, `X04`) được **khóa trước tải dữ liệu kèm dấu thời gian mật mã độc lập bên thứ ba DigiCert RFC 3161 TSA** (`Dec 13 12:22:56 2026 GMT`, `openssl ts -verify: OK`, SHA-256 `2b0e9d2db56d5bc4...`) và chỉ chạy suy luận xác nhận đúng một lần.
- **Gói tái lập tối thiểu (không chứa văn bản thư):** `round6_deliverables/round6_repro_bundle/` (chạy sạch độc lập `python reproduce_all.py`, tái lập khớp 100% **42/42** ma trận nhầm lẫn gồm 24 ngoài R5 + 9 nội bộ + 9 xác nhận `X04` và toàn bộ `N02–N05`).

---

## Tóm tắt (Abstract — Tiếng Việt)

Các hệ tầng phát hiện email phishing hai tầng kết hợp một bộ phân loại nhanh ở tầng đầu với mô hình ngôn ngữ lớn (LLM) ở tầng hai thường báo cáo độ cải thiện theo chỉ số xếp hạng hoặc Macro-F1 gộp, nhưng hiếm khi cô lập liệu LLM có thực sự thay đổi quyết định nhị phân vượt lên trên quy tắc cổng, quy tắc dự phòng hay chọn ngưỡng hay không. Chúng tôi xây dựng và áp dụng một quy trình kiểm toán quyết định tái lập gồm ba bước cho một hệ tầng có cổng cố định (`C1` XLM-RoBERTa + 16 đặc trưng, cổng `G4` tại ngưỡng `0,076669`, tầng hai `Qwen3.5-9B` và `Gemma-4-12B-it` 4-bit) trên bốn bộ dữ liệu: tập kiểm tra nội bộ (`18.575` thư, `12.614` cụm), tập thuần âm 8-LLM tách khỏi cả 5 vai trò (`10.035` thư, `9.696` cụm), `PhishPLENS v1.0` (`755` tệp `.eml` thực tế trong tệp ZIP khớp MD5 Zenodo — gồm `495` đại học, `149` riêng tư và `111` thư soạn, khác `32` thư riêng tư so với mô tả `787` — `600` cụm) và `PhishVal v3` (`2.000` mẫu gồm `1.900` văn bản sinh từ `52` khuôn và `100` liên lạc gốc từ email và SMS, `72` cụm).

**Bước 1 (trước suy luận, kiểm tra miền điểm bị chặn `N02`):** Với hiệu logit bị cắt trong `[-20, 20]` và bộ tham số Platt đã khóa (`Qwen`: $a = 0{,}029659, b = 0{,}330712$; `Gemma`: $a = 0{,}007817, b = 0{,}338754$), giá trị xác suất cực tiểu lý thuyết lần lượt là `0,4348` và `0,5455`, lớn hơn nhiều so với ngưỡng chung $\tau_{\text{sys}} = 0{,}080839$. Do đó, mọi ca hợp lệ được chuyển đều bị gắn nhãn phishing một cách tất định: mô hình khóa trùng khớp 100% với quy tắc không LLM `Luật A` (gắn cờ mọi thư mở) trên toàn bộ tập hợp lệ $V$ của cả 4 tập (`0/2.755` sai khác trên hai tập ngoài; `0/18.575` với Gemma và `1/18.575` với Qwen nội bộ chỉ do dự phòng). **Bước 2 (giới hạn hai nhánh kèm dự phòng dưới ngân sách báo nhầm $\alpha = 1\%$ theo thư, `N03` & `N05`):** Nhánh đóng và nhánh dự phòng cố định tạo ra `101` FP (Qwen) / `91` FP (Gemma) trên nội bộ (còn ngân sách $B = +50 / +60$), `8` FP trên `PhishVal v3` ($B = +2$), nhưng gây **bất khả thi về ngân sách** trên `PhishPLENS` (`29` FP cố định vượt trần `3`, $B = -26$, sàn $\text{FPR}_{\min} = 7{,}67\%$) và `8-LLM âm` (`123` FP cố định vượt trần `100`, $B = -23$, sàn $1{,}23\%$). Đường biên ngưỡng bảo toàn khối đồng điểm cho thấy bão hòa lượng tử hóa ở mức `-20` của Gemma (`115` thư nội bộ, `24` mức điểm so với `77` của Qwen) làm mất tối đa `31` TP so với tầng hai lý tưởng trên tập nội bộ. **Bước 3 (phân rã lỗi sửa/lỗi mới và đối chứng mạnh, `N04`, `S02`, `S03`):** Tách ngưỡng sang $z > 0$ giúp giảm lỗi ròng so với đối chứng triển khai không LLM cùng cổng (`C1 hai ngưỡng`: đóng `0,080839`, mở `0,5`): `50` sửa / `25` mới (`+25`) và `59 / 27` (`+32`) trên nội bộ; `23 / 6` (`+17`) và `31 / 13` (`+18`) trên `PhishPLENS`; `84 / 2` (`+82`) và `76 / 3` (`+73`) trên `PhishVal v3`, đồng thời bóc tách chính xác `+4` FP do nhánh dự phòng `13` ca của Qwen nội bộ. Dưới bootstrap ghép cặp hai tầng theo cụm (`B = 50.000`, hiệu chỉnh đồng thời Bonferroni 8 phép ở mức `99,375%`), so với `C1 hai ngưỡng`, `Qwen tách ngưỡng` tăng Macro-F1 rõ trên cả `PhishPLENS` (`+2,25` điểm %, KTC 95% `[+0,91, +3,67]`, KTC 99,375% `[+0,39, +4,26]`, song $\Delta\text{Recall} = +1{,}86$ điểm % có KTC 95% `[-0,26, +4,04]` chứa 0) và `PhishVal v3` (`+4,78` điểm %, KTC 99,375% `[+2,23, +7,95]`); `Gemma tách ngưỡng` tăng `+4,25` điểm % trên `PhishVal v3` (`[+1,93, +7,30]`) nhưng trên `PhishPLENS` chạm ngưỡng 0 ở mức 99,375% (`+2,35` điểm %, `[-0,06, +4,81]`, giảm `23` FP nhưng tăng `5` FN). Quan trọng hơn, trên hai tập ngoài đã xem, **cả bốn so sánh với `C1 đơn` tại `0,072410` đều chứa 0 ngay ở KTC 95%** (`+1,19`, `+1,28`, `+0,34`, `-0,19` điểm %), và mức FPR quan sát `0,80%` trên `PhishVal v3` (`8/1.000`) chỉ tập trung trong `3/36` cụm thuần âm (`8,33%` FPR cụm, KTC 95% theo thư `[0,00%, 1,96%]`), chưa đủ chứng nhận trần rủi ro 1% ngoài mẫu. **Mở rộng thực nghiệm và xác nhận (`X01`, `X02`, `X04`):** (i) Thử nghiệm hiệu chuẩn trên `val_c2_dev` (`X01`) chứng minh sụp đổ Platt đến từ tương tác giữa tập chọn bởi cổng (`100%` ở Nhánh A `OODGate_1pct` vs `23,5%` ở Nhánh B dev rộng tại cùng `n = 33`), họ hàm sigmoid và ngưỡng chung thấp `0,080839` (trong khi `Isotonic` giảm về `0%–5,5%`); (ii) Đo **độ trễ đầu cuối trực tiếp từng email** trên cùng một GPU `NVIDIA L4` (`batch = 1`, `C1 + LLM` cùng nạp VRAM, 0 lấy mẫu lại XAI, `X02`) cho độ trễ chỉ phân loại nội bộ `74,22 ms` (`p99 = 59,67 ms`) với Qwen và `103,63 ms` (`p99 = 59,32 ms`) với Gemma (`125,51 / 155,52 ms`, `p99 = 203,21 / 221,16 ms` khi chạy XAI trực tiếp từng thư), trong khi trên `E-PhishLLM` OOD (`15,50%` mở) độ trễ trực tiếp Qwen nhảy lên trung bình `832,08 ms` và `p99 = 5.922,40 ms`; (iii) Kiểm định xác nhận ngoài mẫu khóa **DigiCert RFC 3161 TSA** trên nguồn mới `E-PhishLLM` (`2.000` thư / `1.999` cụm, `1.029` cụm thuần âm, `352/352` hợp lệ, `X04`) xác nhận mọi cơ chế mà không chỉnh lại ngưỡng: bản khóa trùng 100% với `Luật A` (`0/2.000` sai khác), giả thuyết chính H1 (`Qwen tách − C1 hai ngưỡng`) đạt **$\Delta$Macro-F1 = `+3,29` điểm % (`KTC 95% [+2,19, +4,40]`)**, giảm `65` FP (`-6,32` điểm % FPR) và `2` FN (`98` sửa / `31` mới), đồng thời cả hai LLM vượt mạnh `C1 đơn 0,072410` (`+4,15 / +4,67` điểm %), song nhánh đóng cố định `31` FP vượt trần `10` (`B = -21`, sàn `3,01%`) nên công bố trung thực không đạt chứng nhận ngân sách `1%`.

---

## Abstract (English — Calibrated Strictly to Round 6 Evidence)

Selective two-stage cascades pair a fast discriminative phishing classifier with a large language model (LLM) to adjudicate uncertain emails, yet evaluations seldom isolate whether the LLM changes binary decisions beyond routing, fallback rules, or thresholding. We present a reproducible three-step decision-auditing workflow for a fixed-gate cascade (`C1`: zero-metadata `XLM-RoBERTa-base` + 16 text features; `G4` OOD gate at `0.076669`; Stage-2 4-bit `Qwen3.5-9B` and `Gemma-4-12B-it`) evaluated across four datasets: an internal test split (`18,575` emails, `12,614` clusters), a strictly 5-role-disjoint pure-negative 8-LLM corpus (`10,035` emails, `9,696` clusters), `PhishPLENS v1.0` (`755` observed `.eml` files in the MD5-verified Zenodo archive—`495` university, `149` private, `111` crafted ham; `32` fewer private files than the `787` Zenodo description—`600` clusters), and `PhishVal v3` (`2,000` records comprising `1,900` template-generated texts across `52` templates and `100` original email/SMS messages across `20` clusters). While parameters were locally SHA-256-locked prior to Round 5 external inference without independent third-party timestamping, all new Round 6 analyses on these observed splits are explicitly reported as retrospective.

First, a pre-inference bounded-score admissibility check (`N02`) proves that under clipped logit margins $z \in [-20, 20]$ and locked Platt parameters, minimum calibrated probabilities are `0.4348` (Qwen) and `0.5455` (Gemma), both exceeding the shared threshold $\tau_{\text{sys}} = 0.080839$; hence locked Platt collapses deterministically to zero-LLM `Rule A` (flag all open emails) on `100%` of valid routed emails across all four datasets (`0/2,755` external disagreements; `1/18,575` internal Qwen disagreement arising solely from fallback). Second, two-branch budget bounds (`N03`, `N05`) under an $\alpha = 1\%$ email-level FP cap reveal remaining budgets of $B = +50 / +60$ (Internal) and $B = +2$ (`PhishVal v3`), whereas immutable closed-branch FPs render the `1%` budget infeasible on `PhishPLENS` (`29` fixed FP vs budget `3`, $B = -26$, floor `7.67%`) and `8-LLM negative` (`123` vs `100`, $B = -23$, floor `1.23%`), regardless of LLM accuracy; tie-preserving score frontiers further show Gemma's `-20` saturation tie block costs up to `31` TP relative to an oracle on valid open rows. Third, per-row decomposition (`N04`) and `50,000`-draw paired 2-stratum cluster bootstrap (`S02`, simultaneous Bonferroni-8 `99.375%` CIs) show that decoupled LLMs (`z > 0`) achieve net error reductions over the deployable same-gate zero-LLM `Two-Thr C1` control (`50/25` and `59/27` fixed/new internally; `23/6` and `31/13` on `PhishPLENS`; `84/2` and `76/3` on `PhishVal v3`, while isolating `+4` fallback FPs on internal Qwen). Against `Two-Thr C1`, `Decoupled Qwen` lifts Macro-F1 across both external sets (`+2.25 pp`, `99.375%` CI `[+0.39, +4.26]` on `PhishPLENS`; `+4.78 pp`, `[+2.23, +7.95]` on `PhishVal v3`), whereas `Decoupled Gemma` gains `+4.25 pp` on `PhishVal v3` (`[+1.93, +7.30]`) but crosses zero at `99.375%` on `PhishPLENS` (`+2.35 pp`, `[-0.06, +4.81]`, cutting `23` FPs while adding `5` FNs). Crucially, all four Macro-F1 comparisons against single-threshold `C1 @ 0.072410` cross zero even at `95%` (`+1.19`, `+1.28`, `+0.34`, `-0.19 pp`), and `PhishVal`'s observed `0.80%` email FPR concentrates in `3/36` pure-negative clusters (`8.33%` cluster FPR; email `95%` CI `[0.00%, 1.96%]`), precluding an out-of-sample `1%` guarantee. Single-GPU (`NVIDIA L4`, `batch = 1`) component measurements yield composed mean estimates of `71.69 ms` (Qwen) and `99.74 ms` (Gemma) at `0.9%` escalation, without extrapolating `p99` to external `8.4%–10.6%` routing rates.

---

## 1. Mở đầu

Các hệ thống phòng thủ email doanh nghiệp đối mặt đồng thời với hai sức ép: (i) nội dung phishing do LLM sinh và thư giả mạo không chứa URL làm suy giảm bộ lọc dựa vào quy tắc hay siêu dữ liệu; và (ii) ngân sách báo nhầm (false-positive rate, FPR) cực hẹp (thường $\alpha \le 1\%$ hoặc chặt hơn) do chi phí gián đoạn giao tiếp hợp lệ. Kiến trúc **hệ tầng chọn lọc (selective cascade)** — dùng bộ phân loại nhanh ở tầng đầu (`C1`) để xử lý đại đa số email và chỉ chuyển một tỷ lệ nhỏ ca bất định sang LLM lượng tử hóa ở tầng hai (`C2`) — trở thành lựa chọn tự nhiên nhằm cân bằng độ chính xác và độ trễ.

Tuy nhiên, đánh giá chuẩn trên hệ tầng chọn lọc thường bỏ sót ba rủi ro phương pháp học nghiêm trọng. Thứ nhất, nếu bộ hiệu chuẩn hậu kiểm (như Platt scaling) biến đổi đầu ra tầng hai vào một miền điểm hẹp nằm hoàn toàn phía trên ngưỡng quyết định chung, tầng LLM thực chất **không hề đưa ra lựa chọn nhị phân nào** mà bị suy biến thành một quy tắc hằng số gắn cờ mọi thư mở — khiến mọi chi phí GPU ở tầng hai trở nên vô nghĩa. Thứ hai, dưới ngân sách báo nhầm $\alpha = 1\%$ khi chuyển miền, lỗi báo nhầm đã khóa chặt ở nhánh đóng và nhánh dự phòng (fallback khi LLM trả JSON lỗi hoặc từ chối) có thể tự vượt trần $\lfloor \alpha N_0 \rfloor$; khi đó, tối ưu hay thay đổi ngưỡng tầng hai là **bất khả thi về mặt toán học** để đạt ngân sách. Thứ ba, so sánh LLM với tầng một ở một ngưỡng duy nhất hoặc bỏ qua đối chứng cùng cổng không LLM dễ đánh đồng lợi ích của việc tách ngưỡng mở/đóng với giá trị thực sự của mô hình ngôn ngữ, đồng thời che khuất tỷ lệ lỗi mới phát sinh theo từng nhãn (FP vs FN).

### Câu hỏi nghiên cứu và ánh xạ bằng chứng

Nghiên cứu này cố định bộ định tuyến `G4` và trả lời hai câu hỏi trọng tâm:
- **RQ1:** Với một bộ định tuyến đã cố định, tầng LLM thực sự thay đổi bao nhiêu quyết định đúng và sai (tách riêng FP, FN và phần do dự phòng) so với các quy tắc không gọi LLM (`Luật A`, `C1 hai ngưỡng` cùng cổng và `C1 đơn` ở ba ngưỡng khóa)?
- **RQ2:** Khi ngân sách báo nhầm theo email là $\alpha = 1\%$, điều gì còn có thể cải thiện bằng cách thay đổi một ngưỡng duy nhất trên điểm số của tầng LLM, và khi nào cần sửa tầng đầu hoặc cổng thay vì tầng hai?

| Câu hỏi / Mục tiêu chẩn đoán | Bước kiểm toán | Bảng chính | Hình minh họa |
|---|---|---|---|
| Miền điểm sau hiệu chuẩn có sinh đủ hai nhãn trước suy luận không? | Bước 1 (`N02`) | Bảng 4.1 | Hình 1b |
| Nhánh đóng + dự phòng có cho phép đạt ngân sách FP $\alpha=1\%$ không? | Bước 2 (`N03`) | Bảng 4.2 | Hình 2a |
| Một ngưỡng đơn trên dãy điểm thực (giữ đồng điểm) đạt tối đa bao nhiêu TP? | Bước 2 (`N05`) | Bảng 4.4 | Hình 2b |
| LLM sửa được bao nhiêu lỗi, gây thêm bao nhiêu lỗi mới và phần do dự phòng? | Bước 3 (`N04`) | Bảng 4.3 | Hình 3a |
| Điểm LLM trên $V$ có vượt xếp hạng ngẫu nhiên trong cùng nguồn con không? | Bước 3 (`N05`) | Bảng 4.5 | Hình 3b |
| Lợi ích Macro-F1 / FPR / Recall có vững trước đa so sánh, đối chứng mạnh và cắt nguồn không? | Bước 3 (`S02`, `S03`) | Bảng 4.6, 4.7, 4.8 | Hình 4a, 4b |

Đóng góp của bài báo **không** nằm ở việc đề xuất kiến trúc selective cascade đầu tiên cho phishing, mà là một **quy trình kiểm toán quyết định 3 bước nhẹ, tất định và tái lập được** (kèm gói dữ liệu không văn bản `R01`), giúp nhóm triển khai phân định rõ biện pháp can thiệp đúng: sửa hiệu chuẩn/tách ngưỡng tầng 2, sửa luật dự phòng, hay quay lại sửa bộ phân loại tầng 1 và cổng.

---

## 2. Nghiên cứu liên quan và định vị đóng góp (`N01`)

Bảng 2.1 tổng hợp bảy công trình gần nhất (`L1–L6` đã tải và xác minh **toàn văn open-access** cục bộ tại `papers_ref/round6_n01_oa/`; riêng `L7` Khan 2026 mới rà qua tóm tắt/web). Kiểm định toàn văn `L1` (*Electronics* 15(14):3051, §4.7.3 và **Bảng A3**) khẳng định: `L1` chỉ đếm `FP`, `FN`, `Fixed` (`61`) và `Still Wrong` (`54`), **không có cột lỗi mới phát sinh do tầng 2** và có **`0` lần nhắc `fallback`** trong toàn bài; tương tự `L6` (`arXiv:2609.19873`) có `0` lần nhắc `fallback`/`false positive` và dùng ngưỡng cuối cố định `0,5`. Riêng `L2` (*Future Internet* 18(12):653) ghi nhận `15/16` cấu hình đơn tầng vượt trần `1%` validation trên `E-PhishLLM` — kết nối trực tiếp với kiểm định xác nhận `X04` của chúng tôi.

### Bảng 2.1. Đối chiếu trực tiếp với các công trình gần nhất

| Mã | Công trình | Phạm vi đã kiểm | Cơ chế chính | Điểm giao với bài báo | Khoảng trống còn mở mà Round 6 xử lý |
|---|---|---|---|---|---|
| **L1** | Alajaji (2026), *Electronics* 15(14):3051 | Toàn văn OA cục bộ (`L1_Alajaji_2026.html`, §4.7.3, Bảng A3) | Cascade cổ điển trước: Linear SVM + TF-IDF (Platt) → transformer nhẹ (DistilBERT/MiniLM) theo dải bất định | Selective cascade, hiệu chuẩn Platt và phân rã lỗi/chi phí cho phishing | Tầng 2 tất định (`0` lần nhắc `fallback`); Bảng A3 chỉ đếm `Fixed`/`Still Wrong`, không có cột lỗi mới sinh; không chứng minh tương đương quyết định `Rule A` do chặn miền điểm hay biên bất khả thi 1% hai nhánh. |
| **L2** | Craven, Chano & Hayajneh (2026), *Future Internet* 18(12):653 | Toàn văn OA cục bộ (`L2_Craven_2026.html`) | Kiểm toán rò rỉ (`6,81%` trùng), chuyển miền (`E-PhishLLM`: `15/16` mô hình đơn vượt trần 1% FPR validation) và thử zero-shot Qwen3-4B | Kiểm trùng, chuyển miền và ngân sách FP trên `E-PhishLLM` | Bộ phân loại đơn tầng; chưa phân rã hai nhánh cố định/hợp lệ hay chứng minh bất khả thi ngân sách từ nhánh đóng trong cascade LLM (được nối trực tiếp với xác nhận `X04`). |
| **L3** | Jitkrittum et al. (2023), *NeurIPS* | Toàn văn PDF cục bộ (`L3_Jitkrittum_2023_NeurIPS.pdf`) | Phân tích điều kiện thất bại của định tuyến dựa vào độ tin cậy (chuyên gia hẹp, nhiễu nhãn, dịch chuyển phân phối) | Điều kiện thất bại của cascade khi phân phối đổi | Tập trung tối ưu cổng; bài này cố định cổng để kiểm toán quyết định hậu cổng (chặn miền Platt, dự phòng, biên ngân sách và lỗi sửa/mới). |
| **L4** | Verma & Nalisnick (2022), *ICML* | Toàn văn PDF cục bộ (`L4_Verma_Nalisnick_2022.pdf`) | Chỉ ra softmax L2D không hiệu chuẩn cho xác suất đúng của chuyên gia; đề xuất OvA L2D hiệu chuẩn | Lỗi hiệu chuẩn trong chuyển quyết định | Xét xác suất chuyên gia đúng khi huấn luyện cổng, không xét sụp đổ đơn nhãn của Platt hậu kiểm trên hiệu logit bị cắt dưới ngưỡng chung $\tau$. |
| **L5** | Tong et al. (2020), *JMLR* 21(12) | Toàn văn PDF cục bộ (`L5_Tong_2020.pdf`) | Thuật toán Neyman-Pearson kiểm soát xác suất lỗi loại I $\le \alpha$ và điều kiện cỡ mẫu lớp âm | Kiểm soát lỗi loại I dưới ngân sách $\alpha$ | Khung đơn tầng i.i.d. cấp quần thể; chưa giải quyết biên mẫu hữu hạn hai nhánh có dự phòng và bội số cụm ($9{,}53$ dòng/cụm FP) khi đổi nguồn. |
| **L6** | Berjawi, Fahs & Khatoun (2026), *arXiv:2609.19873* (AURA) | Toàn văn PDF cục bộ (`L6_AURA_2609.19873.pdf`) | Cascade URL (URAM) → cổng entropy nhị phân + dự phòng không URL → nội dung DistilBERT-LoRA (DCAM) trên NazPhish/GuenterTrap | Định tuyến bất định cho email và đánh giá OOD | Chuyển đa phương thức URL→văn bản với tầng 2 mã hóa tất định (`0` lần nhắc `fallback`/`false positive`, ngưỡng cố định `0,5`); không có dự phòng LLM, đối chứng cùng cổng hay biên ngân sách hai nhánh. |
| **L7** | Khan (2026), ResearchGate | Tóm tắt (web; chưa tiếp cận toàn văn) | Class-conditional selective deferral (CCSD) cho phishing/smishing New Zealand, chuyển ca mờ sang người duyệt | Chuyển chọn lọc theo lớp trên phishing/smishing | Chuyển sang người duyệt, không kiểm toán tầng 2 LLM 4-bit, miền điểm chặn Platt hay đường biên ngưỡng đồng điểm. |

Như vậy, mặc dù tầng lọc chọn lọc và kiểm toán rò rỉ phishing đã xuất hiện (`L1, L2, L6, L7`), **chưa công trình nào kết hợp kiểm tra khả năng sinh hai nhãn trên miền cắt trước suy luận (`N02`), biên bất khả thi ngân sách FP hai nhánh kèm dự phòng (`N03`, `N05`) và đối chiếu lỗi sửa/lỗi mới cạnh đồng thời đối chứng cùng cổng `C1 hai ngưỡng` lẫn `C1 đơn` (`N04`, `S02`, `S03`)**.

---

## 3. Dữ liệu, kiểm soát rò rỉ và phương pháp (`D01`, `D02`, `S01`, `N02–N05`)

### 3.1. Hồ sơ dữ liệu nội bộ, tập thuần âm và hai nguồn ngoài (`D01`)

Nhãn dương (`1`) là `phishing`; nhãn âm (`0`) gồm toàn bộ các lớp còn lại theo quy ước từng nguồn (`ham` và `spam` ở `PhishPLENS`, tách riêng ở `S03`). Bảng 3.1 tổng hợp đầy đủ bốn tập đánh giá.

### Bảng 3.1. Tổng hợp bốn tập dữ liệu đánh giá (tách biệt, không gộp miền)

| Tập dữ liệu | Tổng dòng | Dương (`1`) | Âm (`0`) | Tổng cụm | Cụm thuần âm / hỗn hợp | Thư mở (`G4`) | Qwen hợp lệ / dự phòng | Gemma hợp lệ / dự phòng | Trạng thái phân tích |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Nội bộ (Track A Test) | `18.575` | `3.412` | `15.163` | `12.614` | `11.431` / `1` | `163` (`0,88%`) | `150` / `13` | `161` / `2` | Hồi cứu (xem trước R5) |
| 8-LLM âm (tách 5 vai trò) | `10.035` | `0` | `10.035` | `9.696` | `9.696` / `0` | `229` (`2,28%`) | `229` / `0` | `229` / `0` | Hồi cứu |
| `PhishPLENS v1.0` | `755` | `377` | `378` | `600` | `288` / `13` | `80` (`10,60%`) | `80` / `0` | `80` / `0` | Khóa R5; R6 hồi cứu |
| `PhishVal v3` | `2.000` | `1.000` | `1.000` | `72` | `36` / `0` | `168` (`8,40%`) | `168` / `0` | `168` / `0` | Khóa R5; R6 hồi cứu |

- **Biên bản `PhishPLENS v1.0` ([Zenodo 23579138](https://zenodo.org/records/23579138)):** Tệp `PhishPLENS.zip` (`13.148.767` bytes) có MD5 `fb52a20ae6de88d8fd0487874977bfc3` trùng khít mã công bố trên Zenodo và vượt qua kiểm tra CRC toàn tệp (`PASS`). Trong tệp ZIP có đúng `755` tệp `.eml` và ba bảng nhãn CSV có tổng đúng `755` bản ghi: `495` `university` (`334` phishing, `82` spam, `79` ham), `149` `private` (`43` phishing, `50` spam, `56` ham) và `111` `crafted` (toàn bộ `111` là `ham`). Trang mô tả Zenodo ghi `787` thư (`181` `private`), chênh `32` thư so với tệp ZIP thực tế; chưa rõ nguyên nhân phía tác giả nguồn, vì thế **bài báo giữ mẫu số quan sát `755` và không cộng `32` thư giả định**. Kiểm định tệp `.eml` gốc trong ZIP đối với `3` cặp (`6` dòng) có cùng `text_sha256` nhưng khác nhãn (`university/EN/483.eml` spam vs `459.eml` phishing; `private/EN/141.eml` phishing vs `110.eml` spam; `private/EN/066.eml` spam vs `111.eml` phishing) xác nhận: các tệp `.eml` gốc không giống nhau từng byte (khác header/ngày gửi hoặc vài chục byte thẻ HTML, riêng cặp `141` vs `110` có phần `text/plain` giống nhau 100%, `2.631/2.631` ký tự), và phép chuẩn hóa bỏ header/HTML gộp chúng về cùng văn bản chuẩn trong khi người gán nhãn nguồn chia chúng giữa `spam` và `phishing`. Cả `6` dòng này được kiểm tra độ nhạy loại bỏ riêng ở `S03`.
- **Biên bản `PhishVal v3` ([Zenodo 23954793](https://zenodo.org/records/23954793)):** `Phishing_validation_emails_v3.csv` (MD5 `7047687b5a0040907f40b8728cfd3d68`) và `phishing_v3_metadata.csv` (MD5 `3b79f7817d7f9f631032689c506b3414`) khớp mã Zenodo. Bộ dữ liệu là hỗn hợp của `1.900` văn bản sinh từ `52` khuôn mẫu (`977` phishing, `923` safe; `52` cụm theo khuôn) và `100` liên lạc gốc thu từ lịch sử email và SMS (`23` phishing, `77` safe; `20` cụm theo độ tương đồng, trong đó `55/100` mẫu ngắn dưới `160` ký tự, trung vị `138` ký tự). Do đó bài báo **không** gọi cả `2.000` mẫu là email hộp thư thật và luôn báo cáo tách hai nhóm nguồn ở `S03`.

### 3.2. Phạm vi kiểm trùng 5 vai trò và giới hạn kết luận (`D02`)

Năm vai trò của Track A có kích thước lần lượt: `train` (`74.646` dòng / `49.855` cụm), `val_dev` (`11.632` / `8.402`), `val_cal_c1` (`11.971` / `8.395`), `val_c2_tune` (`6.827` / `4.214`) và `test` (`18.575` / `12.614`), tổng `123.651` dòng. Trong `11.202` thư âm bổ sung (`unseen_8llm_ham`), có `0` cụm giao với ba vai trò đầu (`train`, `val_dev`, `val_cal_c1`), `284` dòng (`192` cụm) giao với `val_c2_tune` và `883` dòng (`571` cụm) giao với `test`; loại bỏ giao cụm giữ lại đúng **`10.035` dòng (`9.696` cụm)** tách khỏi cả 5 vai trò. Tương tự, `masked_8llm_zeroshot` (`25.252` dòng) có `0` giao với ba vai trò đầu và `23.648` dòng tách khỏi cả 5 vai trò.

Về đối chiếu băm giữa hai nguồn ngoài và tham chiếu:
1. **Băm toàn văn (`text_sha256`) và TF-IDF cosine:** Trên Colab Round 5 đã kiểm phủ đủ **`134.853` dòng** (`123.651` dòng 5 vai trò Track A + `11.202` `unseen_8llm_ham`): cả `PhishPLENS` (`755`) và `PhishVal v3` (`2.000`) đều có **`0` trùng khớp `text_sha256`** (`PhishPLENS`: `p99 cosine = 0,7361`, `1/755` dòng `≥ 0,85`; `PhishVal v3`: `max cosine = 0,4790`, `0/2.000` dòng `≥ 0,70`).
2. **Băm thân thư (`body_sha256`) — kiểm kê phần thiếu ở Round 5 và vá cục bộ ở Round 6:** Trong mã Round 5 Colab (`run_round5_colab_a100.py` dòng 232 & 299), tập `body_sha256` chỉ lấy cột có sẵn từ các tệp parquet 5 vai trò trên Kaggle và **thiếu toàn bộ `11.202` dòng** của tập bổ sung `unseen_8llm_ham` (do tệp cục bộ không có cột `body_sha256`). Ở Round 6, chúng tôi đã tính bổ sung `body_sha256` dẫn xuất từ `text_canonical` trên máy cục bộ cho trọn bộ `11.202` thư `unseen_8llm_ham` (`0` dòng rỗng), `18.575` thư `test` và `6.827` thư `val_c2_tune`, xác nhận **`0` trùng khớp** với cả `PhishPLENS` và `PhishVal v3`, đồng thời `0` trùng `text_sha256`/`body_sha256` giữa `10.035` thư tách 5 vai trò với `test` và `val_c2_tune`. Vì ba tệp parquet thô `train`, `val_dev`, `val_cal_c1` (`98.249` dòng) không lưu cục bộ trên máy cá nhân, kết luận kiểm trùng thân thư cho ba vai trò này được giới hạn chặt trong phạm vi đã chạy trên môi trường Colab Round 5, và bài báo **không** tuyên bố "loại trừ tuyệt đối mọi dạng rò rỉ" (`C08`).

### 3.3. Hệ thống cố định, đối chứng và quy trình kiểm toán 3 bước

- **Hệ tầng cố định:** Tầng 1 `C1` (XLM-RoBERTa-base + 16 đặc trưng văn bản, không đưa trường nguồn vào mô hình) xuất xác suất $p_1$; cổng `G4` (`OODGate_1pct`) mở khi `g4_dev_score >= 0,07666882867847398`. Nhánh đóng giữ dự đoán `C1` với quy tắc bất đẳng thức nghiêm ngặt $p_1 > \tau_{\text{closed}}$ ($\tau_{\text{sys}} = 0{,}08083929121494293$; phiên bản `B` dùng `0,231081`). Nếu mở nhưng đầu ra LLM không hợp lệ (`s2_valid = 0`), hệ thống quay về dự phòng `C1` tại $\tau_{\text{closed}}$. Tầng 2 gồm `Qwen3.5-9B` và `Gemma-4-12B-it` lượng tử hóa NF4 4-bit, xuất hiệu logit $z \in [-20, 20]$. Bản **ngưỡng chung (Locked)** áp Platt $p_2 = \sigma(az + b) > \tau_{\text{sys}}$; bản **tách ngưỡng (Decoupled)** dùng trực tiếp $z > 0$ khi hợp lệ.
- **Hệ đối chứng không LLM:** (i) `Luật A` (gắn cờ `1` cho mọi thư mở, nhánh đóng `0,080839`); (ii) `C1 hai ngưỡng` (nhánh đóng `0,080839`, nhánh mở `0,5` — đối chứng triển khai cùng cổng không gọi LLM); và (iii) `C1 đơn` ở cả ba ngưỡng khóa `0,072410`, `0,080839` và `0,231081` (công bố đồng thời, không chọn ngưỡng sau khi xem từng tập). Đối chứng chẩn đoán dùng cùng mặt nạ hợp lệ của LLM (`C1@0,5` trên $V$, `C1@τ` trên $FB$) chỉ dùng để cô lập tác động dự phòng và **không** được gọi là hệ thống miễn chi phí.

#### Bước 1 — Mệnh đề về miền điểm bị chặn (`N02`)
Xét $p(z) = \sigma(az + b)$ trên $z \in [L, U]$ ($L \le U$) và quy tắc $\hat{y} = \mathbb{I}[p(z) > \tau]$ ($\tau \in (0,1)$). Đặt $p_{\min} = \min(\sigma(aL+b), \sigma(aU+b))$ và $p_{\max} = \max(\sigma(aL+b), \sigma(aU+b))$. Vì $\sigma$ đồng biến nghiêm ngặt và $az+b$ đơn điệu trên $[L,U]$:
- Nếu $p_{\min} > \tau$: mọi $i \in V$ tất định có $\hat{y}_i = 1$ (trùng 100% với `Luật A` trên $V$).
- Nếu $p_{\max} \le \tau$: mọi $i \in V$ tất định có $\hat{y}_i = 0$ (kể cả khi $p_{\max} = \tau$ do dấu `>`).
- Nếu $p_{\min} \le \tau < p_{\max}$: miền lý thuyết cho phép cả hai nhãn (ví dụ phản chứng: $a = 1, b = 0, \tau = 0{,}5, [L,U] = [-20, 20]$ cho $p_{\min} \approx 2{,}06 \times 10^{-9} \le 0{,}5 < p_{\max} \approx 1 - 2{,}06 \times 10^{-9}$, và $p(z) > 0{,}5 \iff z > 0$).

Bộ `12` kiểm thử biên tự động (`a > 0`, `a = 0` trên/bằng/dưới $\tau$, `a < 0`, $\tau = p_{\min}$, $\tau = p_{\max}$, toàn bộ dự phòng $V = \emptyset$ và phản ví dụ) đều đạt `12/12 PASS`. Ta chỉ lập luận trên miền cắt `[-20, 20]` trong mã, không đảo ngược điểm bão hòa.

#### Bước 2 — Biên ngân sách hai nhánh cố định và đường biên ngưỡng đồng điểm (`N03`, `N05`)
Phân hoạch tập dữ liệu thành ba nhánh rời nhau: nhánh đóng $C$, nhánh dự phòng $FB$ ($O \setminus V$) và nhánh mở hợp lệ $V$. Gọi $F = C \cup FB$ là phần cố định không thể thay đổi bởi mọi quyết định hợp lệ của tầng 2. Với ngân sách báo nhầm $\alpha$ theo email trên $N_0$ thư âm và $N_1$ thư dương:
$$B = \lfloor \alpha N_0 \rfloor - \text{FP}(F), \qquad \text{FPR}_{\min}^{\text{oracle}} = \frac{\text{FP}(F)}{N_0}, \qquad \text{Recall}_{\max}^{\text{oracle}} = 1 - \frac{\text{FN}(F)}{N_1}\;\;(N_1 > 0).$$
Khi $B < 0$, **không tồn tại** bất kỳ phép gán nhãn nào trên $V$ đạt được trần $\alpha$. Khi $B \ge 0$, để tìm `TP` tối đa đạt được bằng **một ngưỡng duy nhất** $z > t$ trên $V$, ta gộp mọi dòng có cùng điểm $z$ thành một khối bất khả phân (không tách khối đồng điểm), xếp giảm dần theo $z$, và chọn tiền tố dài nhất (kể cả tiền tố rỗng) có số âm tích lũy $\le B$. Thuật toán tiền tố được đối chiếu độc lập bằng vét cạn trên mọi điểm cắt khả dĩ (`4/4` unit test biên và `6/6` cặp tập–mô hình khớp 100%).

#### Bước 3 — Phân rã lỗi theo dòng, giao thức bootstrap cụm và độ nhạy (`N04`, `S01–S03`)
Với từng dòng $i$, so sánh trực tiếp cấu hình tách ngưỡng với `C1 hai ngưỡng` trên từng nhánh (`C`, `V`, `FB`) và tách riêng cặp nhãn (`sửa FP / gây mới FP` và `sửa FN / gây mới FN`) để không coi chi phí FP và FN bằng nhau. Bất định lấy mẫu được đo bằng **bootstrap ghép cặp hai tầng theo cụm** (`B = 50.000`, `seed = 20261213`, kiểm ổn định thêm với `20261214` và `20261215`): tách cụm có $\ge 1$ dương và cụm thuần âm, rút có hoàn lại đúng số cụm mỗi tầng, dùng chung lượt rút cho mọi cấu hình. Tám so sánh chính trên hai tập ngoài (2 LLM × 2 đối chứng `[C1 hai ngưỡng, C1 đơn 0,072410]` × 2 tập ngoài, không gộp miền) được công bố đồng thời cùng KTC phân vị `95%` và KTC **Bonferroni `99,375%`** ($\alpha/8 = 0{,}00625$). Mọi khoảng bootstrap chỉ phản ánh bất định lấy mẫu có điều kiện trên **một checkpoint cố định** (không phải biến thiên khi huấn luyện lại, `C10`), và hiệu chỉnh Bonferroni không xóa tính chất hồi cứu của dữ liệu đã xem (`S01`).

---

## 4. Kết quả thực nghiệm và kiểm toán (`W02`)

### 4.1. Kiểm chứng Bước 1: Sụp đổ đơn nhãn dưới hiệu chuẩn Platt bị chặn (`N02`)

Hình 1 minh họa luồng ba nhánh cố định và đường cong Platt trên `[-20, 20]`. Bảng 4.1 xác nhận mệnh đề `N02` khớp tuyệt đối trên cả bốn bộ dữ liệu:

### Bảng 4.1. Kiểm chứng tương đương tất định với `Luật A` trên bốn tập dữ liệu (`N02`)

| Tập dữ liệu | LLM | $p_{\min}$ lý thuyết (`[-20, 20]`) | $p_{\min}$ quan sát trên $V$ | $\tau_{\text{sys}}$ | $|V|$ / $|FB|$ | Sai khác `Luật A` trên $V$ | Sai khác `Luật A` toàn tập |
|---|---|---:|---:|---:|---:|---:|---:|
| Nội bộ (`18.575`) | Qwen | `0,434757` | `0,455816` | `0,080839` | `150` / `13` | **`0`** | `1` *(do 1 ca dự phòng)* |
| Nội bộ (`18.575`) | Gemma | `0,545478` | `0,545478` | `0,080839` | `161` / `2` | **`0`** | `0` |
| `PhishPLENS` (`755`) | Qwen | `0,434757` | `0,475184` | `0,080839` | `80` / `0` | **`0`** | `0` |
| `PhishPLENS` (`755`) | Gemma | `0,545478` | `0,545478` | `0,080839` | `80` / `0` | **`0`** | `0` |
| `PhishVal v3` (`2.000`) | Qwen | `0,434757` | `0,491848` | `0,080839` | `168` / `0` | **`0`** | `0` |
| `PhishVal v3` (`2.000`) | Gemma | `0,545478` | `0,545478` | `0,080839` | `168` / `0` | **`0`** | `0` |
| 8-LLM âm (`10.035`) | Qwen | `0,434757` | `0,461799` | `0,080839` | `229` / `0` | **`0`** | `0` |
| 8-LLM âm (`10.035`) | Gemma | `0,545478` | `0,545478` | `0,080839` | `229` / `0` | **`0`** | `0` |

*Hàm ý kỹ thuật (`C02`):* Việc hai bản Platt khóa trùng 100% với `Luật A` trên `2.755` thư ngoài (và `229` thư mở 8-LLM) là hệ quả tất định có thể phát hiện **trước khi chạy GPU**. Thử nghiệm ablation có đối chứng trên `val_c2_dev` (Mục 4.5a, `X01`) xác nhận cỡ mẫu `n = 33` không phải nguyên nhân đơn độc, mà sụp đổ phát sinh từ tương tác giữa tập chọn bởi cổng, họ hàm sigmoid tham số và ngưỡng tầng 1 quá thấp (`0,080839`).

![Hình 1: Luồng quyết định ba nhánh cố định và kiểm tra miền điểm bị chặn N02](../figures/fig1_decision_flow_and_bounded_range.png)

### 4.2. Kiểm chứng Bước 2: Biên ngân sách hai nhánh (`N03`) và đường biên đồng điểm (`N05`)

Bảng 4.2 và Hình 2a định lượng phần lỗi bất biến của nhánh đóng và dự phòng dưới ngân sách $\alpha = 1\%$ theo email.

### Bảng 4.2. Giới hạn sai số hai nhánh với cổng và quy tắc dự phòng cố định tại $\alpha = 1\%$ (`N03`)

| Tập dữ liệu | LLM | $N_0$ / $N_1$ | FP đóng + dự phòng | FN đóng + dự phòng | Trần FP ($\lfloor 0{,}01 N_0 \rfloor$) | Ngân sách còn $B$ | $\text{FPR}_{\min}^{\text{oracle}}$ | $\text{Recall}_{\max}^{\text{oracle}}$ | Khả thi FP 1% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Nội bộ | Qwen | `15.163` / `3.412` | `90 + 11` | `49 + 0` | `151` | **`+50`** | `0,666%` | `98,56%` | Còn khả năng |
| Nội bộ | Gemma | `15.163` / `3.412` | `90 + 1` | `49 + 0` | `151` | **`+60`** | `0,600%` | `98,56%` | Còn khả năng |
| `PhishPLENS` | Qwen / Gemma | `378` / `377` | `29 + 0` | `53 + 0` | `3` | **`-26`** | **`7,672%`** | `85,94%` | **Bất khả thi** |
| `PhishVal v3` | Qwen / Gemma | `1.000` / `1.000` | `8 + 0` | `444 + 0` | `10` | **`+2`** | `0,800%` | `55,60%` | Còn khả năng |
| 8-LLM âm | Cả hai | `10.035` / `0` | `123 + 0` | `0 + 0` | `100` | **`-23`** | **`1,226%`** | n.a. | **Bất khả thi** |

Hai kết luận thiết kế rút thẳng từ Bảng 4.2:
1. Trên `PhishPLENS` (`29` FP nhánh đóng vs trần `3`, thiếu `26` ca) và `8-LLM âm` (`123` FP nhánh đóng vs trần `100`, thiếu `23` ca), **mọi nỗ lực đổi mô hình LLM hoặc chỉnh ngưỡng tầng 2 đều bất lực** trước ngân sách 1%. Can thiệp bắt buộc phải hướng vào bộ phân loại tầng 1 `C1` hoặc cổng định tuyến `G4`.
2. Trên tập nội bộ, việc tính gộp dự phòng cho thấy Qwen mất thêm `11` ngân sách FP cố định (so với `1` của Gemma), kéo $B$ từ `61` (nếu chỉ xét nhánh đóng) xuống `50`.

### Bảng 4.3. Tổng hợp ma trận nhầm lẫn đầy đủ trên ba tập có hai lớp (33 cấu hình đã tái lập 100% ở `R01`)

| Tập | Cấu hình | `TP` | `FP` | `TN` | `FN` | Lỗi | FPR thư | Recall | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nội bộ | `C1 0,072410` | `3.358` | `169` | `14.994` | `54` | `223` | `1,115%` | `98,42%` | `98,02%` |
| Nội bộ | `C1 0,080839` | `3.356` | `166` | `14.997` | `56` | `222` | `1,095%` | `98,36%` | `98,03%` |
| Nội bộ | `C1 0,231081` | `3.346` | `147` | `15.016` | `66` | `213` | `0,969%` | `98,07%` | `98,11%` |
| Nội bộ | `Luật A` / `Gemma Locked` | `3.363` | `185` | `14.978` | `49` | `234` | `1,220%` | `98,56%` | `97,93%` |
| Nội bộ | `Qwen Locked` | `3.363` | `184` | `14.979` | `49` | `233` | `1,213%` | `98,56%` | `97,94%` |
| Nội bộ | `C1 hai ngưỡng` (`0,081/0,5`) | `3.340` | `142` | `15.021` | `72` | `214` | `0,936%` | `97,89%` | `98,09%` |
| Nội bộ | `Qwen tách` (`0,081 / z>0`) | `3.338` | `115` | `15.048` | `74` | `189` | `0,758%` | `97,83%` | `98,31%` |
| Nội bộ | `Gemma tách` (`0,081 / z>0`) | `3.325` | `95` | `15.068` | `87` | `182` | `0,627%` | `97,45%` | `98,37%` |
| `PhishPLENS` | `C1 0,072410` | `325` | `59` | `319` | `52` | `111` | `15,61%` | `86,21%` | `85,30%` |
| `PhishPLENS` | `C1 0,080839` | `322` | `58` | `320` | `55` | `113` | `15,34%` | `85,41%` | `85,03%` |
| `PhishPLENS` | `C1 0,231081` | `317` | `55` | `323` | `60` | `115` | `14,55%` | `84,08%` | `84,77%` |
| `PhishPLENS` | `Luật A` / `Qwen` / `Gemma Locked` | `324` | `63` | `315` | `53` | `116` | `16,67%` | `85,94%` | `84,63%` |
| `PhishPLENS` | `C1 hai ngưỡng` (A & B trùng) | `311` | `53` | `325` | `66` | `119` | `14,02%` | `82,49%` | `84,23%` |
| `PhishPLENS` | `Qwen tách` (A & B trùng) | `318` | `43` | `335` | `59` | `102` | `11,38%` | `84,35%` | `86,48%` |
| `PhishPLENS` | `Gemma tách` (A & B trùng) | `306` | `30` | `348` | `71` | `101` | `7,94%` | `81,17%` | `86,58%` |
| `PhishVal v3` | `C1 0,072410` | `561` | `25` | `975` | `439` | `464` | `2,50%` | `56,10%` | `75,76%` |
| `PhishVal v3` | `C1 0,080839` | `551` | `24` | `976` | `449` | `473` | `2,40%` | `55,10%` | `75,23%` |
| `PhishVal v3` | `C1 0,231081` | `508` | `18` | `982` | `492` | `510` | `1,80%` | `50,80%` | `72,98%` |
| `PhishVal v3` | `Luật A` / `Qwen` / `Gemma Locked` | `556` | `26` | `974` | `444` | `470` | `2,60%` | `55,60%` | `75,43%` |
| `PhishVal v3` | `C1 hai ngưỡng` (B: `466/15/985/534`) | `479` | `16` | `984` | `521` | `537` | `1,60%` | `47,90%` | `71,32%` |
| `PhishVal v3` | `Qwen tách` (B: `540/7/993/460`) | `553` | `8` | `992` | `447` | `455` | `0,80%` | `55,30%` | `76,10%` |
| `PhishVal v3` | `Gemma tách` (B: `531/7/993/469`) | `544` | `8` | `992` | `456` | `464` | `0,80%` | `54,40%` | `75,57%` |

Đường biên ngưỡng bảo toàn khối đồng điểm (`N05`, Bảng 4.4 và Hình 2b) giải thích rõ phần chênh lệch giữa điểm vận hành `z > 0` và trần lý tưởng trên $V$:

### Bảng 4.4. Đường biên ngưỡng đồng điểm tại ngân sách $\alpha = 1\%$ (khớp vét cạn 100%, `N05`)

| Tập | LLM | Số mức điểm (max khối; bão hòa `+20` / `-20`) | $B$ | TP cố định | TP thực tế (`z>0`) | TP tối đa theo điểm | TP lý tưởng $V$ | Mất do thứ tự & đồng điểm | Dư địa chọn ngưỡng |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Nội bộ | Qwen | `77` (`6`; `0` / `0`) | `+50` | `3.296` | `3.338` | `3.361` | `3.363` | `2` | `23` |
| Nội bộ | Gemma | `24` (`115`; `24` / `115`) | `+60` | `3.296` | `3.325` | `3.332` | `3.363` | **`31`** | `7` |
| `PhishPLENS` | Qwen | `56` (`4`; `0` / `0`) | `-26` | `278` | `318` | bất khả thi | `324*` | n.a. | n.a. |
| `PhishPLENS` | Gemma | `23` (`44`; `13` / `44`) | `-26` | `278` | `306` | bất khả thi | `324*` | n.a. | n.a. |
| `PhishVal v3` | Qwen | `62` (`10`; `0` / `0`) | `+2` | `406` | `553` | `553` | `556` | `3` | `0` |
| `PhishVal v3` | Gemma | `43` (`109`; `109` / `0`) | `+2` | `406` | `544` | `556` | `556` | `0` | `12` |

*\*Trần 324 trên PhishPLENS bỏ qua ràng buộc FPR.* Điểm đáng chú ý là trên tập nội bộ, Gemma bão hòa chặt tại hai biên (`+20`: `24` thư; `-20`: `115` thư gồm `84` âm và `31` dương nằm chung một khối không tách được), khiến bất kỳ ngưỡng đơn nào cũng chỉ đạt tối đa `3.332` TP (mất `31` TP so với trần `3.363`), trong khi Qwen phân giải mịn (`77` mức điểm) đạt tối đa `3.361` TP (chỉ cách lý tưởng `2` ca).

![Hình 2: Khả thi ngân sách hai nhánh ở mức 1% và đường biên ngưỡng đồng điểm nội bộ](../figures/fig2_two_branch_budget_and_frontier.png)

### 4.3. Kiểm chứng Bước 3: Lỗi sửa được vs lỗi mới (`N04`), xáo điểm (`N05`) và bootstrap 50.000 lượt (`S02`, `S03`)

Bảng 4.5 và Hình 3a trình bày phân rã lỗi từng dòng so với đối chứng triển khai không LLM cùng cổng (`C1 hai ngưỡng`), tách rõ theo nhánh (`V` vs dự phòng `FB`) và theo nhãn (`FP` vs `FN`).

### Bảng 4.5. Phân rã lỗi sửa được, lỗi gây mới và phần do dự phòng so với `C1 hai ngưỡng` (`N04`)

| Tập | LLM | Nhánh hợp lệ $V$: Sửa FP / Mới FP / Sửa FN / Mới FN | Nhánh dự phòng $FB$: $\Delta$FP / $\Delta$FN | Tổng sửa / Tổng mới | Giảm lỗi ròng | Tổng $\Delta$FP / $\Delta$FN |
|---|---|---|---:|---:|---:|---:|
| Nội bộ | Qwen | `38` / `7` / `12` / `14` | **`+4`** / `0` | `50` / `25` | **`+25`** | `-27` / `+2` |
| Nội bộ | Gemma | `51` / `4` / `8` / `23` | `0` / `0` | `59` / `27` | **`+32`** | `-47` / `+15` |
| `PhishPLENS` | Qwen | `11` / `1` / `12` / `5` | `0` / `0` | `23` / `6` | **`+17`** | `-10` / `-7` |
| `PhishPLENS` | Gemma | `23` / `0` / `8` / `13` | `0` / `0` | `31` / `13` | **`+18`** | `-23` / `+5` |
| `PhishVal v3` | Qwen | `8` / `0` / `76` / `2` | `0` / `0` | `84` / `2` | **`+82`** | `-8` / `-74` |
| `PhishVal v3` | Gemma | `8` / `0` / `68` / `3` | `0` / `0` | `76` / `3` | **`+73`** | `-8` / `-65` |
| 8-LLM âm (`10.035`) | Qwen | `19` / `3` / `0` / `0` | `0` / `0` | `19` / `3` | **`+16`** | `-16` / `0` |
| 8-LLM âm (`10.035`) | Gemma | `58` / `0` / `0` / `0` | `0` / `0` | `58` / `0` | **`+58`** | `-58` / `0` |

Trên nội bộ, `13` ca dự phòng của Qwen làm tăng thêm `+4` FP vì hệ thống quay về ngưỡng đóng `0,080839` thấp hơn ngưỡng `0,5` của `C1 hai ngưỡng` trên nhánh mở (khi đổi sang đối chứng chẩn đoán ghép mặt nạ `C1@0,5` trên $V$ và `C1@0,080839` trên $FB$, nhánh $V$ của Qwen vẫn giảm ròng `31` FP và tăng `2` FN, nhưng đối chứng ghép mặt nạ không phải hệ thống miễn chi phí). Phép xáo điểm mô tả trên $V$ (`1.000` hoán vị, Hình 3b) xác nhận cả hai LLM đều vượt trội phân phối ngẫu nhiên ngay cả khi xáo **trong cùng nguồn con**: Nội bộ Qwen `42` vs `32,66 ± 1,70` (đuôi `0,0000`), Gemma `29` vs `22,50 ± 1,62` (`0,0010`); `PhishPLENS` Qwen `40` vs `32,06` (`0,0000`), Gemma `28` vs `16,70` (`0,0000`); `PhishVal v3` Qwen `147` vs `137,27` (`0,0000`), Gemma `138` vs `128,69` (`0,0000`). Kết quả xáo điểm chỉ mang tính mô tả vì hoán vị từng dòng phá cấu trúc cụm.

![Hình 3: Phân rã lỗi sửa/lỗi mới theo nhánh và đối chứng xáo điểm trên nhánh hợp lệ V](../figures/fig3_fixed_vs_new_errors_and_fallback.png)

Bảng 4.6 và Hình 4a công bố đồng thời trọn vẹn **8 hiệu số Macro-F1** trên hai tập ngoài với `B = 50.000` lượt bootstrap ghép cặp hai tầng theo cụm (sai lệch giữa 3 seed `20261213–20261215` ở đầu mút `99,375%` đều $\le 0{,}065$ điểm %).

### Bảng 4.6. Tám hiệu số chính đồng thời trên hai tập ngoài (`S02`, `B = 50.000`, hồi cứu)

| Tập | So sánh (`LLM − đối chứng`) | Cụm bất đồng / tổng | $\Delta$FP / $\Delta$FN | $\Delta$Macro-F1 (điểm %) | KTC 95% | KTC Bonferroni 99,375% | $\Delta$FPR (KTC 95%) | $\Delta$Recall (KTC 95%) |
|---|---|---:|---:|---:|---|---|---|---|
| `PhishPLENS` | **Qwen tách − C1 hai ngưỡng** | `29 / 600` | `-10` / `-7` | **`+2,25`** | `[+0,91, +3,67]` | **`[+0,39, +4,26]`** | `-2,65` `[-4,53, -1,02]` | `+1,86` `[-0,26, +4,04]` |
| `PhishPLENS` | Gemma tách − C1 hai ngưỡng | `43 / 600` | `-23` / `+5` | `+2,35` | `[+0,61, +4,11]` | **`[-0,06, +4,81]`** | `-6,08` `[-8,66, -3,77]` | `-1,33` `[-3,89, +1,09]` |
| `PhishPLENS` | Qwen tách − C1 đơn `0,072410` | `24 / 600` | `-16` / `+7` | `+1,19` | `[-0,13, +2,56]` | `[-0,58, +3,17]` | `-4,23` `[-6,56, -2,18]` | `-1,86` `[-3,49, -0,51]` |
| `PhishPLENS` | Gemma tách − C1 đơn `0,072410` | `47 / 600` | `-29` / `+19` | `+1,28` | `[-0,62, +3,18]` | `[-1,41, +3,95]` | `-7,67` `[-10,64, -4,99]` | `-5,04` `[-7,71, -2,65]` |
| `PhishVal v3` | **Qwen tách − C1 hai ngưỡng** | `22 / 72` | `-8` / `-74` | **`+4,78`** | `[+2,88, +6,98]` | **`[+2,23, +7,95]`** | `-0,80` `[-1,81, -0,10]` | `+7,40` `[+4,34, +10,83]` |
| `PhishVal v3` | **Gemma tách − C1 hai ngưỡng** | `22 / 72` | `-8` / `-65` | **`+4,25`** | `[+2,48, +6,39]` | **`[+1,93, +7,30]`** | `-0,80` `[-1,81, -0,10]` | `+6,50` `[+3,64, +9,86]` |
| `PhishVal v3` | Qwen tách − C1 đơn `0,072410` | `11 / 72` | `-17` / `+8` | `+0,34` | `[-0,72, +1,56]` | `[-1,12, +2,16]` | `-1,70` `[-3,99, -0,10]` | `-0,80` `[-1,99, +0,31]` |
| `PhishVal v3` | Gemma tách − C1 đơn `0,072410` | `14 / 72` | `-17` / `+17` | `-0,19` | `[-1,56, +1,19]` | `[-2,14, +1,81]` | `-1,70` `[-3,99, -0,10]` | `-1,70` `[-3,50, -0,18]` |

Ba phát hiện định lượng cốt lõi từ Bảng 4.6 bác bỏ hoàn toàn các phát biểu quá đà trước đây (`C03`, `C04`):
1. **Không có ưu thế Pareto đồng thời trên `PhishPLENS` (`C03`):** So với `C1 hai ngưỡng`, Qwen giảm `10` FP và `7` FN (KTC 95% của $\Delta\text{Recall}$ vẫn chứa `0`), còn Gemma giảm `23` FP nhưng **tăng `5` FN** (`-1,33` điểm % recall) và KTC Bonferroni `99,375%` của $\Delta$Macro-F1 chạm `0` (`[-0,06, +4,81]`).
2. **Độ nhạy mạnh theo đối chứng chọn hệ thống:** Khi so với `C1 đơn 0,072410`, cả bốn hiệu số Macro-F1 đều chứa `0` ngay ở mức `95%` (vì `C1 đơn` giữ recall cao bằng cách chấp nhận FPR `15,61%` trên `PhishPLENS` và `2,50%` trên `PhishVal v3`). Tuy nhiên, trên toàn bộ 8 so sánh, cả hai LLM đều giảm FPR một cách nhất quán (mọi KTC 95% của $\Delta$FPR đều âm). Với đối chứng phụ `C1 đơn 0,231081`, Qwen tách vượt rõ ở cả `PhishPLENS` (`+1,72` điểm %, `[+0,39, +3,15]`) và `PhishVal v3` (`+3,12` điểm %, `[+1,77, +4,68]`). Trên tập nội bộ (hồi cứu), Qwen tách vượt `C1 hai ngưỡng` `+0,22` điểm % (`[+0,06, +0,39]`, `52/12.614` cụm bất đồng) và Gemma tách `+0,27` điểm % (`[+0,04, +0,55]`, `63` cụm).
3. **Tính mong manh phần đuôi FPR của `PhishVal v3` (`C04`):** Dù FPR quan sát theo thư của cả hai LLM tách ngưỡng là `0,80%` (`8/1.000`), KTC 95% theo cụm trải rộng `[0,00%, 1,96%]` vì toàn bộ `8` FP tập trung trong đúng `3/36` cụm thuần âm (`8,33%` FPR cụm).

### 4.4. Kiểm tra độ nhạy theo nguồn, xung đột nhãn, bỏ cụm FP và đơn vị cụm (`S03`)

Bảng 4.7 và Hình 4b xác minh tính ổn định của kết quả qua các phép cắt nguồn và kiểm tra đơn vị cụm:

### Bảng 4.7. Tổng hợp phân tích độ nhạy (`S03`)

| Nhóm kiểm tra | Phân tập / Kịch bản | $N$ ($N_1 / N_0$) | `C1 hai ngưỡng` FP (FPR) / MF1 | `Qwen tách` FP (FPR) / MF1 | `Gemma tách` FP (FPR) / MF1 |
|---|---|---:|---|---|---|
| `PhishPLENS` gốc | Đầy đủ (`600` cụm) | `755` (`377/378`) | `53` (`14,02%`) / `84,23%` | `43` (`11,38%`) / `86,48%` | `30` (`7,94%`) / `86,58%` |
| `PhishPLENS` bỏ soạn | Bỏ `111` thư `crafted` | `644` (`377/267`) | `52` (`19,48%`) / `81,26%` | `42` (`15,73%`) / `83,98%` | `29` (`10,86%`) / `84,30%` |
| `PhishPLENS` bỏ xung đột | Bỏ `6` dòng (3 cặp) | `749` (`374/375`) | `53` (`14,13%`) / `84,51%` | `43` (`11,47%`) / `86,78%` | `30` (`8,00%`) / `86,88%` |
| `PhishPLENS` theo lớp âm | Chỉ `ham` / Chỉ `spam` | `246` / `132` âm | `23` (`9,35%`) / `30` (`22,73%`) | `19` (`7,72%`) / `24` (`18,18%`) | `18` (`7,32%`) / `12` (`9,09%`) |
| `PhishVal v3` theo nguồn | `original_v1` (email+SMS, 20 cl) | `100` (`23/77`) | `8` (`10,39%`) / `87,01%` | `4` (`5,19%`) / `93,24%` | `4` (`5,19%`) / `93,24%` |
| `PhishVal v3` theo nguồn | `generated_v3` (52 khuôn) | `1.900` (`977/923`) | `8` (`0,87%`) / `70,56%` | `4` (`0,43%`) / `75,29%` | `4` (`0,43%`) / `74,74%` |

- **Bỏ từng cụm có FP trên `PhishVal v3`:** Bỏ duy nhất cụm `PV_00011` (`original_v1`, `5` dòng, `4` FP) làm FPR của Qwen/Gemma giảm đúng một nửa từ `0,80%` xuống `0,402%`; bỏ `PV_00059` (`42` dòng, `3` FP) còn `0,522%`; bỏ `PV_00060` (`41` dòng, `1` FP) còn `0,730%` — trong khi $\Delta$Macro-F1 so với `C1 hai ngưỡng` vẫn giữ vững ở `+4,68` đến `+4,77` điểm %.
- **Tách cụm thuần âm và cụm hỗn hợp:** Trên `Nội bộ` (`11.431` cụm thuần âm, `1` cụm hỗn hợp chứa `9` thư âm có `0` FP/FN), FPR cụm thuần âm của `Qwen tách` là `0,55%` (`63/11.431`) và `Gemma tách` là `0,46%` (`53/11.431`), thấp hơn FPR theo thư (`0,76%` và `0,63%`) do bội số cụm âm mang FP. Trên `PhishPLENS` (`288` cụm thuần âm, `13` cụm hỗn hợp chứa `15` thư âm), cụm hỗn hợp đóng góp đúng `5` FP (`5` cụm) cố định trên mọi cấu hình, còn FPR cụm thuần âm giảm từ `16,32%` (`47/288`, `C1 hai ngưỡng`) xuống `13,19%` (`38`, Qwen) và `8,33%` (`24`, Gemma). Trên `8-LLM âm` (`9.696` cụm thuần âm, `0` hỗn hợp), FPR cụm thuần âm của `Qwen tách` là `1,91%` (`185/9.696`) và `Gemma tách` là `1,47%` (`143/9.696`).

![Hình 4: Biểu đồ rừng 8 hiệu số đồng thời (B=50.000) và độ nhạy FPR theo nguồn con S03](../figures/fig4_paired_bootstrap_and_sensitivity.png)

### 4.5. Mở rộng kiểm chứng nhân quả hiệu chuẩn (`X01`), đo độ trễ đầu cuối trực tiếp (`X02`) và xác nhận ngoài mẫu khóa TSA trên `E-PhishLLM` (`X04`)

Hình 5 tổng hợp cả ba kiểm chứng mở rộng giúp đóng trọn các câu hỏi nhân quả, hệ thống và xác nhận ngoài mẫu mà không làm lệch phạm vi hồi cứu của các tập cũ.

#### (a) `X01` — Ablation cỡ mẫu và phương pháp hiệu chuẩn trên `val_c2_dev` (0 chạm `val_c2_thr`/`test`)
Trên cụm phát triển `val_c2_dev`, chúng tôi tách biệt hai nhánh: **Nhánh A** giữ nguyên đúng cổng `OODGate_1pct` (`n_valid = 33`, `17` cụm, `57,6%` dương) và **Nhánh B** dùng toàn bộ `249` ca hợp lệ đã cache trên `val_c2_dev` (`131` cụm, `42,6%` dương — ghi rõ khác phân phối chọn cổng). Kết quả (`100` lượt tách cụm mỗi cỡ mẫu):
- **Nhánh A (`n = 26` / `33` cùng cổng):** **100,0%** lượt fit với `Platt_C1`, `Platt_MLE` (`C=10^4`), `Platt_L2` và ngay cả **Temperature Scaling 1 tham số (`b = 0`)** đều sụp đổ đơn nhãn tại $\tau_{\text{sys}} = 0{,}080839$ (toàn bộ 33 mẫu cho `TempScale a = 0,027292, p_min = 0,3668 >> 0,080839`), trong khi `Isotonic` chỉ sụp `5,5%`.
- **Nhánh B (tập dev rộng):** Ngay tại cùng cỡ mẫu **`n = 33`**, tỷ lệ sụp đổ của `Platt_C1` giảm từ `100%` xuống **`23,5%`**, nhưng ở `n = 100` vẫn còn `24,0%` và ở `n = 180` vẫn còn `4,0%` (`TempScale` `11,0%`), còn `Isotonic` đạt **`0,0%`** từ `n = 33` trở lên. Như vậy, **cỡ mẫu `n = 33` không phải nguyên nhân đơn độc (`C02`)**: sụp đổ phát sinh từ tương tác giữa tập chọn bởi cổng, họ hàm sigmoid tham số và việc áp ngưỡng tầng 1 quá thấp (`0,080839`).

#### (b) `X02` — Đo độ trễ đầu cuối trực tiếp từng email trên `NVIDIA L4` (`C1 + LLM` cùng nạp VRAM, 0 lấy mẫu lại)
Khắc phục hạn chế ghép thành phần của Round 5 (`71,69 / 99,74 ms`, `C07`), chúng tôi giữ cả `C1` và LLM 4-bit cùng nạp trên một `NVIDIA L4` (`23,66 GB`) và chạy vòng lặp tuần tự `batch = 1` (`torch.cuda.synchronize()`) trực tiếp qua từng email, đồng thời đo XAI tầng 1 trực tiếp trên từng thư đóng (0 lấy mẫu lại):

| Đường chạy đo trực tiếp từng thư (`NVIDIA L4`, `batch = 1`) | Số thư (mở / tỷ lệ) | TB (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Riêng nhánh mở: TB / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---|
| Nội bộ `Qwen` — chỉ phân loại | `1.000` (`9` / `0,90%`) | **`74,22`** | `20,01` | `38,98` | **`59,67`** | `8.259,6` | `5.826,0` / `7.427,5` |
| Nội bộ `Qwen` — kèm XAI trực tiếp | `1.000` (`9` / `0,90%`) | **`125,51`** | `77,75` | `123,25` | **`203,21`** | `8.259,6` | `5.826,0` / `7.427,5` |
| Nội bộ `Gemma` — chỉ phân loại | `1.000` (`9` / `0,90%`) | **`103,63`** | `20,73` | `35,74` | **`59,32`** | `10.401,9` | `9.073,2` / `10.125,2` |
| Nội bộ `Gemma` — kèm XAI trực tiếp | `1.000` (`9` / `0,90%`) | **`155,52`** | `77,75` | `126,92` | **`221,16`** | `10.401,9` | `9.073,2` / `10.125,2` |
| `E-PhishLLM` OOD `Qwen` — chỉ phân loại | `200` (`31` / `15,50%`) | **`832,08`** | `17,41` | `5.480,19` | **`5.922,40`** | `6.158,4` | `5.270,7` / `5.972,7` |

Phép đo trực tiếp chứng minh hai điểm quan trọng: (i) khi chỉ phân loại ở tỷ lệ mở nội bộ `0,90%`, trung bình trực tiếp chỉ cao hơn ước tính ghép chuỗi cũ `+2,53 ms` (Qwen) và `+3,89 ms` (Gemma) và `p99` vẫn giữ dưới `60 ms`, nhưng khi đo XAI trực tiếp không lấy mẫu lại, `p99` thật là `203,21–221,16 ms` (gần gấp đôi ước tính lấy mẫu lại `108,14 ms`); (ii) trên `E-PhishLLM` OOD (`15,50%` mở), `p95` và `p99` nhảy thẳng lên `5,48–5,92 giây`, chứng minh thực nghiệm tại sao cấm ngoại suy `p99` nội bộ sang miền ngoài.

#### (c) `X04` — Kiểm định xác nhận ngoài mẫu khóa DigiCert RFC 3161 TSA trên nguồn mới `E-PhishLLM`
Trước khi tải tệp `ephishLLM.json` (Pajola et al., ACM CCS AISec 2025, CC BY 4.0; `16.616` thư đa ngôn ngữ), chúng tôi chạy mô phỏng cỡ mẫu cụm (`1.500` lượt Monte Carlo: chứng minh tại `M = 1.000`, `p = 0,2%`, bootstrap thuần tụt độ phủ xuống `77,47%` do `199` lượt 0 FP, nên khóa tiêu chuẩn Clopper-Pearson 95% một phía trên cụm thuần âm) và đóng dấu tệp khóa đầy đủ (gồm mã băm trọng số, cổng, sanitizer và **trọn bộ system + few-shot + user prompt**) qua máy chủ **DigiCert RFC 3161 TSA** (`Dec 13 12:22:56 2026 GMT`, `openssl ts -verify: Verification: OK`, SHA-256 `2b0e9d2db56d5bc4...`). Sau mốc TSA mới tải dữ liệu, kiểm `0` trùng lặp cục bộ và chọn khóa theo thứ tự hash cụm đúng **`2.000` thư trên `1.999` cụm (`1.029` cụm thuần âm, `970` cụm thuần dương, `0` hỗn hợp; `1.364` Anh, `341` Ý, `284` Đức, `11` ngôn ngữ khác)** rồi suy luận đúng một lần (`352/2.000 = 17,60%` mở, **`352/352 = 100%` hợp lệ** cho cả hai LLM; bất biến URL của C1 đạt AUC `0,89952` vs `0,89950`, tỷ lệ lật `0,05%`; AUC trên `352` thư mở: `C1 = 0,6383` vs **`Qwen = 0,9174`**, **`Gemma = 0,9143`**):

| Chính sách khóa (`E-PhishLLM`, `2.000` thư) | `TP` | `FP` | `TN` | `FN` | FPR thư | FPR cụm (CP95 UB) | Recall | Macro-F1 | Khác `Luật A` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `C1 0,072410` | `790` | `170` | `859` | `181` | `16,52%` | `16,52%` (`UB 18,54%`) | `81,36%` | `82,43%` | `67` |
| `C1 0,231081` | `758` | `121` | `908` | `213` | `11,76%` | `11,76%` (`UB 13,54%`) | `78,06%` | `83,21%` | `148` |
| `Luật A` / `Qwen Locked` / `Gemma Locked` | `805` | `222` | `807` | `166` | `21,57%` | `21,57%` (`UB 23,79%`) | `82,90%` | `80,60%` | **`0`** |
| `C1 hai ngưỡng` (`0,081 / 0,5`, 0 LLM) | `739` | `99` | `930` | `232` | `9,62%` | `9,62%` (`UB 11,27%`) | `76,11%` | `83,30%` | `189` |
| **`Qwen tách` (`0,081 / z>0`, H1 chính)** | **`741`** | **`34`** | `995` | `230` | **`3,30%`** | `3,30%` (`UB 4,37%`) | `76,31%` | **`86,58%`** | `252` |
| **`Gemma tách` (`0,081 / z>0`, phụ)** | **`749`** | **`32`** | `997` | `222` | **`3,11%`** | `3,11%` (`UB 4,15%`) | `77,14%` | **`87,10%`** | `246` |

- **Phán quyết xác nhận H1 (`Qwen tách − C1 hai ngưỡng`, `B = 50.000`):** **XÁC NHẬN** — $\Delta\text{Macro-F1} = +3{,}29$ điểm % (`KTC 95% [+2,19, +4,40]`, `129/1.999` cụm bất đồng), $\Delta\text{FPR} = -6{,}32$ điểm % (`[-7,87, -4,86]`, cắt `65` FP), $\Delta\text{FN} = -2$ (`98` sửa / `31` mới, giảm ròng `+67` lỗi). Trên cùng tập này, cả hai LLM cũng vượt mạnh `C1 đơn 0,072410`: Qwen `+4,15` điểm % (`[+2,84, +5,47]`), Gemma `+4,67` điểm % (`[+3,38, +5,97]`), đặc biệt trên tiếng Ý zero-shot (`n = 341`: `FPR` từ `21,40%` xuống `6,05%`, `Macro-F1` từ `77,65%` lên `88,13%`).
- **Phán quyết chứng nhận ngân sách 1% (kết quả âm trung thực):** Nhánh đóng cố định tạo `31/1.029` FP (`3,01%`) vượt trần `10` (`B = -21`, bất khả thi); CP95 UB của `Qwen tách` là `4,37%` và `C1 hai ngưỡng` là `11,27%` (đều $> 1\%$), nên **không** kích hoạt kiểm định recall điều kiện ở ngân sách 1% và **không** chỉnh lại ngưỡng. Kết quả xác nhận này giải thích trực tiếp phát hiện của `L2` (Craven et al., 2026) rằng `15/16` mô hình vượt trần 1% trên `E-PhishLLM`: ngay cả khi tầng hai LLM chỉ gây `1–3` FP trên `191` thư âm mở, `31` FP ở nhánh đóng tầng 1 đã khóa cứng sàn FPR ở `3,01%`.

![Hình 5: Mở rộng X01 ablation hiệu chuẩn, X02 đo độ trễ trực tiếp L4 và X04 xác nhận khóa TSA trên E-PhishLLM](../figures/fig5_p2_x01_x02_x04_extensions.png)

---

## 5. Thảo luận, hạn chế và kết luận

### 5.1. Ý nghĩa thực tiễn cho quyết định thiết kế
Quy trình kiểm toán ba bước thay đổi trực tiếp thứ tự ưu tiên kỹ thuật so với cách đánh giá chỉ nhìn ROC-AUC hay Macro-F1:
1. **Kiểm tra `N02` trước khi chạy thử đắt tiền:** Chỉ mất vài mili-giây tính hai đầu mút $\sigma(aL+b), \sigma(aU+b)$ để phát hiện sớm hiện tượng sụp đổ đơn nhãn dưới ngưỡng chung.
2. **Dùng biên `N03` để quyết định sửa tầng 1 hay tầng 2:** Khi $B < 0$ (như `PhishPLENS` và `8-LLM âm`), việc thay thế LLM hay điều chỉnh ngưỡng tầng 2 không thể đáp ứng trần FP 1%; cần tập trung vào thích nghi miền tầng 1 (`C1`) hoặc mở rộng/điều chỉnh cổng `G4`.
3. **Đọc `N04` và `S02` đồng thời theo nhãn và theo đối chứng:** Tách ngưỡng LLM chỉ có lợi thế rõ so với `C1 hai ngưỡng` cùng cổng và vượt trội về giảm báo nhầm (đặc biệt trên `spam` của `PhishPLENS` và nhánh mở `PhishVal`), trong khi ưu thế Macro-F1 trước `C1 đơn` ở ngưỡng thấp hơn chưa vượt qua bất định lấy mẫu theo cụm.

### 5.2. Hạn chế bắt buộc công bố
1. **Phạm vi hồi cứu vs xác nhận (`C05`):** Các phân tích Round 6 trên tập nội bộ, `8-LLM âm`, `PhishPLENS` và `PhishVal v3` là hồi cứu (chỉ lưu mã băm cục bộ ở Round 5). Chỉ riêng `E-PhishLLM` (`X04`, `2.000` thư) là kiểm định xác nhận ngoài mẫu có dấu thời gian độc lập DigiCert RFC 3161 TSA trước khi tải dữ liệu; nguồn này bị khóa tuyệt đối không dùng lại để chỉnh ngưỡng.
2. **Bất định theo checkpoint duy nhất (`C10`):** Các khoảng bootstrap `50.000` lượt chỉ đo phương sai lấy mẫu cụm có điều kiện trên một checkpoint `C1` và một lượt suy luận LLM cố định, không đo biến thiên khi huấn luyện lại mô hình.
3. **Phạm vi dữ liệu và kiểm trùng (`C06`, `C08`):** `PhishPLENS` còn chênh lệch `32` thư riêng tư giữa mô tả Zenodo và tệp ZIP; `PhishVal v3` chủ yếu là văn bản sinh từ `52` khuôn (`95%`); `E-PhishLLM` là tập đa ngôn ngữ sinh bởi LLM (Pajola et al., 2025); ba vai trò đầu của Track A (`98.249` dòng) chỉ có hồ sơ kiểm `body_sha256` từ môi trường Colab Round 5.
4. **Hạn chế kết quả phụ rút khỏi phạm vi (`C09`, `X03`):** Lợi thế recall của `M3` so với `M2b` trên `651` thư dương không URL nội bộ (`+0,46` điểm %, KTC 95% `[-0,33, +1,37]`, `p = 0,189`) chưa đủ xác nhận; hạng mục chấm tay người thật (`X03`: 30 cặp bảo toàn ngữ nghĩa `C5` và 250 mẫu kiểm định nhãn) được chốt **`Bỏ phạm vi`** trong Round 6 (do văn bản chuẩn hóa mất ngắt dòng khó đọc tin cậy trên quy mô lớn), vì vậy toàn bộ tuyên bố phụ thuộc chấm tay `C5` đều bị rút khỏi thân bài chính.

### 5.3. Kết luận
Trên hệ tầng chọn lọc cố định gồm `C1` và hai LLM 4-bit (`Qwen3.5-9B`, `Gemma-4-12B-it`), quy trình kiểm toán 3 bước chứng minh rằng: (i) bộ tham số Platt khóa trên miền cắt `[-20, 20]` khiến tầng LLM tương đương tất định 100% với quy tắc không LLM `Luật A` trên mọi ca hợp lệ; (ii) tách ngưỡng sang $z > 0$ giúp cả hai LLM giảm lỗi ròng rõ rệt so với đối chứng triển khai cùng cổng `C1 hai ngưỡng` trên cả ba tập có nhãn và tập thuần âm `10.035` thư, nhưng lợi thế Macro-F1 không còn giữ được ý nghĩa thống kê khi đặt cạnh `C1 đơn 0,072410`, đồng thời Gemma chịu mất mát recall do khối đồng điểm bão hòa `-20` trên tập nội bộ và tăng thêm `5` FN trên `PhishPLENS`; và (iii) khi chuyển miền sang `PhishPLENS` hay `8-LLM âm`, chính nhánh đóng cố định đã phá vỡ ngân sách báo nhầm `1%`, cho thấy kiểm toán hai nhánh là điều kiện tiên quyết trước khi đầu tư tinh chỉnh tầng LLM.

---

## Tài liệu tham khảo

- **[L1]** Alajaji, A. (2026). Classical-First Selective Cascades for Resource-Constrained Phishing Email Detection. *Electronics*, 15(14), 3051. https://www.mdpi.com/2079-9292/15/14/3051
- **[L2]** Craven, B., Chano, M., & Hayajneh, T. (2026). Reassessing Machine Learning for Phishing Email Detection: Data Leakage, Cross-Dataset Performance, and False Positives. *Future Internet*, 18(12), 653. https://www.mdpi.com/1999-5903/18/12/653
- **[L3]** Jitkrittum, W., Gupta, N., Menon, A. K., Narasimhan, H., Rawat, A. S., & Kumar, S. (2023). When Does Confidence-Based Cascade Deferral Suffice? *Advances in Neural Information Processing Systems (NeurIPS 2023)*. https://papers.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html
- **[L4]** Verma, R., & Nalisnick, E. (2022). Calibrated Learning to Defer with One-vs-All Classifiers. *Proceedings of the 39th International Conference on Machine Learning (ICML 2022)*, PMLR 162. https://proceedings.mlr.press/v162/verma22c.html
- **[L5]** Tong, X., Xia, L., Wang, J., & Feng, Y. (2020). Neyman-Pearson Classification: Parametrics and Sample Size Requirement. *Journal of Machine Learning Research (JMLR)*, 21(12), 1–48. https://www.jmlr.org/papers/v21/18-577.html
- **[L6]** Berjawi, O., Fahs, W., & Khatoun, R. (2026). AURA: Adaptive Uncertainty-Routed Analysis for Email Threat Detection. *arXiv preprint arXiv:2609.19873*. https://arxiv.org/abs/2609.19873
- **[L7]** Khan, M. S. (2026). Class-Conditional Selective Deferral for New Zealand Phishing and Smishing Detection. *ResearchGate preprint*.
- **[D1]** Rząca, et al. (2026). PhishPLENS v1.0. *Zenodo*. https://zenodo.org/records/23579138
- **[D2]** Miltchev, R., Rangelov, D., & Genchev, S. (2026). Phishing Validation Emails Dataset v3. *Zenodo*. https://zenodo.org/records/23954793
- **[D3]** Pajola, L., Caripoti, E., Pizzi, S., Conti, M., Banzer, S., & Apruzzese, G. (2025). E-PhishGen: Unlocking Novel Research in Phishing Email Detection (`E-PhishLLM` dataset, CC BY 4.0). *ACM Workshop on Artificial Intelligence Security (AISec)*, CCS 2025. https://github.com/pajola/e-phishGen

---

## Phụ lục A — Hạng mục `X03` rút khỏi phạm vi (`Bỏ phạm vi`)

Ba hạng mục mở rộng kỹ thuật (`X01` ablation hiệu chuẩn trên `val_c2_dev`, `X02` đo độ trễ đầu cuối trực tiếp `NVIDIA L4`, `X04` kiểm định xác nhận khóa DigiCert RFC 3161 TSA trên `E-PhishLLM`) đã hoàn tất và tích hợp vào Mục 4.5. Riêng hạng mục chấm tay người thật độc lập **`X03`** (`30` cặp bảo toàn ngữ nghĩa `C5` và `250` mẫu kiểm định chất lượng nhãn nguồn) được nhóm chính thức chuyển trạng thái **`Bỏ phạm vi`** trong Round 6 và tuyệt đối không dùng AI mô phỏng người chấm; mọi tuyên bố định lượng về bảo toàn ngữ nghĩa `C5` đều được rút khỏi thân bài chính.
