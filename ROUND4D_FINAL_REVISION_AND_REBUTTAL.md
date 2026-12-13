# ROUND 4D — BẢN ĐỐI SOÁT PHẢN BIỆN & CHỐT BẰNG CHỨNG CHO BẢN THẢO PAPER 1

- **Trạng thái tiếp thu phản biện Reviewer #2**: **GO VIẾT BẢN THẢO** — giữ nguyên toàn bộ mô hình, ngưỡng và dự đoán đã khóa (`0 CU` bổ sung), đã khóa sạch các sửa đổi số học/phạm vi của vòng giải trình cuối ([run_phase2b_reviewer_diagnostics.py](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/run_phase2b_reviewer_diagnostics.py) → [phase2b_reviewer_diagnostics_verified.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/phase2b_reviewer_diagnostics_verified.json)).
- **Kết luận lõi đã khóa làm trục viết Paper 1**:
  > Trong 149 email được chuyển tiếp có đầu ra hợp lệ chung (tập test), `Qwen3.5-9B` đạt ROC-AUC thô `0,8210` so với `0,6282` của `C1` (`+0,1928`, `p = 0,005`), còn `Gemma-4-12B-it` đạt `0,7248` (`+0,0966`, CI chứa `0`, `p = 0,157`). Ở ngưỡng vận hành đã khóa (`τ_sys = 0,080839`), cả hai cascade gán toàn bộ `149` email này là phishing (`TP=67, FP=82, TN=0, FN=0`, Macro-F1 tập con = `0,31019`). Trên `18,575` email test, quy tắc luôn cảnh báo khi mở gate (`Rule A`) tái tạo toàn bộ `18,575/18,575` nhãn của `Gemma-4` và khớp `18,574/18,575` nhãn của `Qwen` (khác đúng `1` ca do lỗi định dạng JSON rơi về `C1`). Cả ba hệ thống đều vượt trần báo động giả (`169 / 184 / 185 > 151` FP). Kết quả hậu kiểm cho thấy cải thiện về xếp hạng trên tập con chưa chuyển thành lợi ích phân loại tại điểm vận hành đã chọn.

---

## 1. Xác minh Đối chứng Bốn Lớp & Quy tắc Dương Cố định (Zero-GPU, Từ Log Đã Lưu)

Toàn bộ bảng dưới đây tính trực tiếp từ file parquet đã lưu ở Round 4D (`CUDA_VISIBLE_DEVICES=""`, `0 CU`), so sánh 4 đối chứng Reviewer #2 yêu cầu:
- **`C1 @ 0.072410`**: Stage-1 C1 tại ngưỡng `Cluster-CP95` riêng của C1.
- **`C1 @ 0.080839`**: Stage-1 C1 tại đúng ngưỡng số `τ_sys` của Cascade (cô lập hiệu ứng dịch ngưỡng).
- **`Rule A (Always-Phish-When-Open)`**: `pred = 1` nếu `gate_open == 1`, ngược lại `p1 > 0.080839` (**đối chứng triển khai không gọi LLM**, dùng lại ngưỡng đã khóa của cascade).
- **`Rule B (Always-Phish-When-Open-Valid)`**: `pred = 1` nếu `gate_open == 1 & s2_valid == 1`, ngược lại `p1 > 0.080839` (**đối chứng phân tích hậu kiểm** cần biết trạng thái hợp lệ S2 để tách phần đóng góp nội dung điểm số khỏi mặt nạ fallback — không phải đối chứng triển khai bỏ hẳn LLM).

### 1.1 Kết quả số đếm chính xác & Bất đồng theo `row_id` trên 4 tập

| Tập (`n`, số lượt mở, `esc%`) | Hệ thống / Đối chứng | `TP` | `FP` | `TN` | `FN` | Tổng lỗi | Bất đồng `row_id` vs `Rule A` | Bất đồng `row_id` vs `Rule B` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`val_c2_thr`** (`3,562`, `17` mở, `0,477%`) | `C1 @ 0.072410` | `575` | `18` | `2,954` | `15` | `33` | — | — |
| | `C1 @ 0.080839` | `575` | `16` | `2,956` | `15` | `31` | — | — |
| | `Rule A` / `Rule B` / **`Qwen Locked`** | `576` | `20` | `2,952` | `14` | `34` | **`0 / 3,562`** | **`0 / 3,562`** |
| **`test`** (`18,575`, `163` mở, `0,878%`) | `C1 @ 0.072410` (`URL-less: 634/651`) | `3,358` | `169` | `14,994` | `54` | `223` | — | — |
| | `C1 @ 0.080839` (`URL-less: 634/651`) | `3,356` | `166` | `14,997` | `56` | `222` | — | — |
| | `Rule A` (`URL-less: 637/651`) | `3,363` | `185` | `14,978` | `49` | `234` | `0` | — |
| | `Rule B (Qwen mask)` / **`Qwen Locked`** | `3,363` | `184` | `14,979` | `49` | `233` | **`1 / 18,575`**\* | **`0 / 18,575`** |
| | `Rule B (Gemma mask)` / **`Gemma-4 Locked`** | `3,363` | `185` | `14,978` | `49` | `234` | **`0 / 18,575`** | **`0 / 18,575`** |
| **`unseen_8llm_ham`** (`11,202`, `254` mở, `2,268%`) | `C1 @ 0.072410` | `0` | `371` | `10,831` | `0` | `371` | — | — |
| | `C1 @ 0.080839` | `0` | `361` | `10,841` | `0` | `361` | — | — |
| | `Rule A` / `Rule B` / **`Qwen`** / **`Gemma-4`** | `0` | `400` | `10,802` | `0` | `400` | **`0 / 11,202`** | **`0 / 11,202`** |
| **`C5 E2E`** (`900` obs / `300` cụm, `53` mở) | `atk1` (`46` mở): `C1@0.072 / C1@0.081` vs `Rule A / Locked` | `259` / `260` | `0` | `0` | `41` / `40` | `41` / `40` | **`0 / 300`** | **`0 / 300`** |
| | `atk2` (`5` mở): `C1@0.072 / C1@0.081` vs `Rule A / Locked` | `248` / `251` | `0` | `0` | `52` / `49` | `52` / `49` | **`0 / 300`** | **`0 / 300`** |
| | `atk3` (`2` mở): `C1@0.072 / C1@0.081` vs `Rule A / Locked` | `269` / `270` | `0` | `0` | `31` / `30` | `31` / `30` | **`0 / 300`** | **`0 / 300`** |

\*Duy nhất **1 ca bất đồng giữa `Qwen Locked` và `Rule A`** (cũng là duy nhất 1 ca bất đồng giữa `Qwen Locked` và `Gemma-4 Locked`) trên toàn bộ `18,575` thư test nằm ở tuyến `open_fallback_y0`: 1 thư âm tính rơi vào nhóm `13` ca `json_fail` của Qwen nên rơi về `C1` (`pred = 0`), còn Gemma-4 trả JSON hợp lệ nên bị đẩy lên `pred = 1`.

### 1.2 Phân rã nguyên nhân đổi nhãn trên `test` (`18,575` thư)
- **Chỉ do dịch ngưỡng (`C1 @ 0.080839` vs `C1 @ 0.072410`)**: `5` thư đổi nhãn (`3` có lợi giảm FP: `2 open_valid_y0` + `1 open_fallback_y0`; `2` có hại mất TP: `1 closed_y1` + `1 open_valid_y1`; `row_id`: `3891, 21612, 21613, 153630, 186648`), tổng lỗi `223 → 222` (`Macro-F1: 0,980241 → 0,980318`).
- **Thêm `OODGate_1pct + Qwen Locked` tại cùng ngưỡng `0.080839`**: `25` thư đổi nhãn (toàn bộ theo chiều `0 → 1` trên tuyến `open_valid`): **`+7` cứu TP có lợi** (`open_valid_y1`), **`+18` thêm FP có hại** (`open_valid_y0`), **`0` ca đổi `1 → 0`**. Với `Gemma-4 Locked`: `26` thư (`+7` TP, `+19` FP, `0` ca `1 → 0`).
- **Cận thực nghiệm (Empirical Bounds) chứng minh `0` ngoại lệ `p2 ≤ τ_sys = 0.080839`** (thay thế cách kiểm tra một điểm `-20` trước đây):

| Tập | Model | `n_open_valid` (`FB`) | `min(logit_diff)` | `max(logit_diff)` | `min(p2)` | `max(p2)` | Số ca `p2 ≤ τ_sys` |
|---|---|---:|---:|---:|---:|---:|---:|
| `val_c2_thr` | `Qwen3.5-9B` | `16` (`1`) | `-15,5000` | `+13,1250` | `0,467794` | `0,672604` | **`0`** |
| `test` | `Qwen3.5-9B` | `150` (`13`) | `-17,1250` | `+12,5000` | `0,455816` | `0,668509` | **`0`** |
| `test` | `Gemma-4-12B` | `161` (`2`) | `-20,0000` | `+20,0000` | `0,545478` | `0,621305` | **`0`** |
| `unseen_8llm_ham` | `Qwen3.5-9B` | `254` (`0`) | `-16,3125` | `+12,6250` | `0,461799` | `0,669330` | **`0`** |
| `unseen_8llm_ham` | `Gemma-4-12B` | `254` (`0`) | `-20,0000` | `+20,0000` | `0,545478` | `0,621305` | **`0`** |
| `C5 E2E` (`900` obs) | `Qwen3.5-9B` | `53` (`0`) | `-16,8125` | `+13,7500` | `0,458116` | `0,676673` | **`0`** |

*(Phạm vi đối chứng chặt: kết luận `0` ngoại lệ `p2 ≤ τ_sys` và tương đương với `Rule B` chỉ khẳng định **trên đúng các cặp mô hình–tập dữ liệu được báo cáo ở bảng trên**: `Qwen` trên 4 tập = `16 + 150 + 254 + 53 = 473` lượt mở hợp lệ; `Gemma-4` trên 2 tập `test` và `unseen` = `161 + 254 = 415` lượt mở hợp lệ — không có hàng chạy `Gemma-4` trên `val_c2_thr` hay `C5`. Tính tương đương chỉ áp dụng cho nhãn nhị phân tại ngưỡng `τ_sys = 0,080839`, không áp dụng cho xếp hạng liên tục ROC-AUC hay giải thích C3. Không kết luận nhân quả rằng cỡ mẫu `n=33` là nguyên nhân duy nhất hay mọi cascade một ngưỡng đều thất bại.)*

---

## 2. Chỉnh sửa Số liệu Chính xác, Bootstrap Mẫu Gốc & Đối soát Từng Điểm Reviewer #2

### 2.1 Chênh lệch mẫu gốc (`obs_diff`) vs Trung bình Bootstrap (`B = 1,000`, `test = 18,575`)
*(Sửa lỗi dòng 273: `C1` và `Qwen` dùng cùng quy tắc `Cluster-CP95`, **khác giá trị ngưỡng** `0,072410` vs `0,080839`.)*

| Cặp so sánh (`test`, `12,614` cụm) | Chỉ số | `obs_diff` (từ số đếm gốc) | `boot_mean` | 95% CI | `p` (centered 2-sided) |
|---|---|---:|---:|---|---:|
| `Qwen Locked (0.08084) − C1 (0.07241)` | `Δ Recall` | `+0,001465` (`+0,147 pp`) | `+0,001462` | `[0,000000, +0,003318]` | `0,0799` |
| | `Δ FPR` | `+0,000989` (`+0,099 pp`) | `+0,000986` | `[+0,000447, +0,001628]` | **`0,0010`** |
| | `Δ Macro-F1` | `-0,000840` (`-0,084 pp`) | `-0,000849` | `[-0,001863, +0,000036]` | `0,0749` |
| `Gemma-4 Locked (0.08084) − C1 (0.07241)` | `Δ Recall` | `+0,001465` (`+0,147 pp`) | `+0,001462` | `[0,000000, +0,003318]` | `0,0799` |
| | `Δ FPR` | `+0,001055` (`+0,106 pp`) | `+0,001051` | `[+0,000533, +0,001691]` | **`0,0010`** |
| | `Δ Macro-F1` | `-0,000926` (`-0,093 pp`) | `-0,000935` | `[-0,001971, -0,000047]` | `0,0540` |
| `Qwen Locked − C1 (cùng ngưỡng 0.08084)` | `Δ Recall` | `+0,002052` (`+0,205 pp`) | `+0,002044` | `[+0,000583, +0,003917]` | **`0,0180`** |
| | `Δ FPR` | `+0,001187` (`+0,119 pp`) | `+0,001180` | `[+0,000610, +0,001831]` | **`0,0010`** |
| | `Δ Macro-F1` | `-0,000918` (`-0,092 pp`) | `-0,000925` | `[-0,001952, -0,000029]` | `0,0619` |

*(Đặc tả quy chuẩn bootstrap & giải trình sai khác `p = 0,0450` vs `0,0540`: bản Phase 2 cũ [`run_phase2_local_cpu_report.py:99-133`] dùng lấy mẫu cụm **không phân tầng** và so sánh `|arr − boot_mean| ≥ |boot_mean|` cho `p = 0,0450`; bản Phase 2B [`run_phase2b_reviewer_diagnostics.py:113-155`] dùng **stratified paired cluster bootstrap** [`B = 1,000`, `seed = 42`, tách cụm có nhãn dương và cụm toàn âm để giữ nguyên tỷ lệ lớp] và so `|arr − boot_mean| ≥ |obs_diff|` cho `p = 0,0540`. Do phân phối bootstrap lệch nhẹ, khoảng phân vị 95% có thể không chứa `0` trong khi kiểm định có tâm hai phía vượt nhẹ `0,05` [Hesterberg 2015, §4.7]. Bản thảo khóa duy nhất quy tắc Phase 2B: **stratified cluster bootstrap `B = 1,000`, `seed = 42`, lấy khoảng phân vị 95% làm báo cáo chính và trình bày song song `obs_diff`, `boot_mean`, `p` có tâm hai phía**, không chọn kết quả thuận lợi. Ghi nhận rủi ro tầng âm tính: `private_manual` có `29/182 = 15,93%` FP trên cả ba hệ thống; `public_seeded` tăng từ `43 → 53` FP.)*

### 2.2 Đối soát `149` mẫu mở hợp lệ chung (`B2`: `98` cụm duy nhất) & Nguyên nhân Fallback
- **Ma trận nhầm lẫn chính xác trên đúng `149` ID chung (`67` dương, `82` âm; `n_eq_thr = 0` nên `>` và `>=` cho kết quả khớp tuyệt đối từng bit)**:
  - `C1 @ prob > 0.5`: **`TP=44, FP=44, TN=38, FN=23`** (`Recall = 65,67%`, `FPR = 44/82 = 53,66%`, `Macro-F1 = 0,54961` [chính xác `0,549605`], `ROC-AUC = 0,62823`). *(Đã sửa lỗi chép tay `FP=45/TN=37` ở bản nháp trước; JSON gốc `phase2b_reviewer_diagnostics_verified.json` vốn lưu đúng `44/44/38/23`.)*
  - `Qwen3.5-9B @ logit > 0`: **`TP=42, FP=14, TN=68, FN=25`** (`Recall = 62,69%`, `FPR = 17,07%`, `Macro-F1 = 0,73003` [chính xác `0,7300348`, tránh làm tròn kép thành `0,73004`], `ROC-AUC = 0,82099`).
  - `Gemma-4-12B @ logit > 0`: **`TP=29, FP=4, TN=78, FN=38`** (`Recall = 43,28%`, `FPR = 4,88%`, `Macro-F1 = 0,68394` [chính xác `0,683939`], `ROC-AUC = 0,72479`) — Gemma giảm `10` FP nhưng bỏ sót thêm `13` phishing so với Qwen.
  - **Cả hai Cascade ở ngưỡng đã khóa (`τ_sys = 0,080839`) trên đúng `149` email này**: **`TP=67, FP=82, TN=0, FN=0`** (`Recall = 100%`, `FPR = 100%`, **`Macro-F1 tập con = 67/216 = 0,31019`** [chính xác `0,310185`]) — minh chứng trực diện việc điểm số vẫn xếp hạng tốt (`Qwen AUC = 0,8210`) nhưng ngưỡng đặt dưới mọi điểm nên triệt tiêu toàn bộ phân biệt tại điểm vận hành.
- **Paired Cluster Bootstrap ROC-AUC (`B = 1,000`, `98` cụm)**:
  - `Qwen − C1`: `obs = +0,19276` (`0,82099` vs `0,62823`), `95% CI [+0,05088, +0,31639]`, **`p = 0,0050`** (có ý nghĩa thống kê).
  - `Gemma-4 − C1`: `obs = +0,09656` (`0,72479` vs `0,62823`), `95% CI [-0,04098, +0,22435]`, **`p = 0,1568`** (**không đạt ý nghĩa thống kê**, CI chứa 0 — hạ tuyên bố xuống ước lượng điểm bổ trợ).
  - `Qwen − Gemma-4`: `obs = +0,09620`, `95% CI [+0,02338, +0,16768]`, **`p = 0,0110`**.
- **Nguyên nhân `13/163` fallback của Qwen trên test** (kiểm từ log gốc): **`13/13` đều lỗi parse JSON (`llm_json_ok = 0`)**, trong đó `1/13` kèm `llm_logit_hit = 0`, `0/13` refusal, `0/13` non-finite. Với `Gemma-4`: `2/163` fallback (`s2_valid = 0`).
- **Tỷ lệ chuyển tiếp `unseen_8llm_ham`**: `254 / 11,202 = 2,268%` (bỏ phát biểu tổng quát “dưới 1%”; chỉ ghi `0,878%` trên `test`). Kết quả `24` vs `68` FP thô trên `254` thư ham không có recall đi kèm và không chuyển hóa thành lợi ích triển khai (cả hai đều `400` FP khi khóa).

### 2.3 Chỉnh sửa `C3` (Grounding & Counterfactual Deletion có hướng)
- **Sửa thuật ngữ**: `370/374 (98,93%)` là **tỷ lệ khớp chuỗi con chính xác (exact substring match rate)**; `157/161 (97,52%)` là **tỷ lệ email có 0 span không khớp** (bỏ từ “0 ảo giác”).
- **Công khai cách chọn `100` cặp & sai lệch matching trong code** ([run_phase1_colab_a100.py](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/run_phase1_colab_a100.py#L1802-L1838)): chọn **`100` email hợp lệ đầu tiên theo thứ tự chỉ số tập test** đạt `100%` khớp chuỗi, `total_del_len ≥ 6`, `len(txt) > total_del_len + 10` (`60` cụm duy nhất: `52` phish / `48` neg; theo nhãn thô Gemma: `21` pred-phish / `79` pred-benign). Đối chứng ngẫu nhiên trong code **khớp tổng độ dài ký tự (`total_del_len`) với vị trí bắt đầu đều ngẫu nhiên** — **KHÔNG khớp vị trí hay loại token** như ghi chú kế hoạch (ghi thẳng thành hạn chế kỹ thuật).
- **Bổ sung chiều dịch chuyển có dấu (`logit_inversion_max_abs_err = 0.0`)**:
  - Nhóm gốc đoán phishing (`n = 21`): xóa span trích dẫn làm dịch logit **`-6,1578`** về phía benign (`38,1%` đi đúng hướng) vs xóa ngẫu nhiên **`-1,3250`** (`9,5%`).
  - Nhóm gốc đoán benign (`n = 79`): xóa span trích dẫn dịch **`+1,0089`** về phía phishing (`8,9%`) vs ngẫu nhiên **`+0,5088`** (`7,6%`).
  - Tổng hợp dịch chuyển có hướng xa nhãn ban đầu (`dir_cited − dir_rand`): `2,0901` vs `0,6802`, hiệu **`+1,4100`**, `95% CI [-0,0249, +3,2740]`, **`p = 0,0779`** — **chưa đủ bằng chứng ở mức ý nghĩa 5% về chiều tác động theo nhãn ban đầu** (CI chứa `0`). Báo song song với độ lớn vô hướng `|Δlogit|` (`+1,9210`, `95% CI [+0,5427, +3,6259]`, `p = 0,019`, gắn `p` đúng cho hiệu chứ không gắn cho tỷ số `2,973×`; flip sau Platt = `0%/0%`).

### 2.4 Chỉnh sửa `C5` (Rút DualRobust, Sửa `28/45`, Chốt Cụm Duy nhất & Bảng Chấm Mù)
- **Rút hoàn toàn tuyên bố dòng 269 về `DualRobustGate`**: Mục 4 đánh giá 3 điều kiện đầu vào (`atk1`, `atk2`, `atk3`) dưới **cùng một hệ thống đã khóa `OODGate_1pct + PlattReplace`**. Chênh lệch `atk3` vs `atk2` (`+6,33 pp`, `p=0,001`) chỉ đo khác biệt kết quả giữa các điều kiện đầu vào trên cùng một gate, **chưa xác định nguyên nhân cơ chế và không phải đối chứng thay gate**.
- **Sửa diễn giải `28/45` bằng đối soát `clean_s2_logit` trên đĩa**:
  - Trong `45` lượt `TP_open` ở `atk1_entropy`, có `28` lượt `adv_s2_logit ≤ 0` (`median = -11,375`).
  - Kiểm tra trên đĩa cho thấy **`17 / 28` lượt chưa có cặp đầu ra sạch hợp lệ**; chỉ **`11 / 28`** có `clean_s2_valid == 1`, trong đó **`8`** lượt vốn đã bị Qwen thô gán benign (`clean_s2_logit ≤ 0`) ngay trên email gốc và **`3`** lượt thực sự đảo nhãn `clean(+) → adv(-)`.
  - Vì tập `11` lượt này được lọc sau khi đã biết đầu ra biến thể là âm, tỷ lệ **`3/11` KHÔNG phải ASR tổng quát**. Chỉ phát biểu: **`28/45` là bất đồng giữa Qwen thô và `C1` trên đầu vào đã biến đổi**.
- **Cụm duy nhất trong `5` ca `FN_open`**: `5` quan sát `FN_open` qua 3 đòn thực chất chỉ gồm **`3` cụm duy nhất** (`grp_21` lặp ở cả 3 đòn; `grp_1114` và `grp_56133` chỉ ở `atk2_ood`).
- **Chuẩn bị chấm mù độc lập (`30` cặp / `27` cụm duy nhất, `10` mỗi điều kiện)**:
  - Xuất bảng chấm mù đã xáo trộn hoàn toàn, **gỡ sạch cột `condition`, `sub_corpus`, `token_retention` và mọi nhận xét trước đó**: [c5_blind_rater_sheet_30_NO_LABELS.csv](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/c5_blind_rater_sheet_30_NO_LABELS.csv) (tách riêng khóa đối chiếu [c5_blind_rater_key_PRIVATE.csv](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/c5_blind_rater_key_PRIVATE.csv)), gồm 2 cột tách rạch ròi: `orig_is_valid_phish_y_n_unclear` và `adv_preserves_phish_intent_y_n_unclear`. Giao người chấm độc lập chưa xem nhận xét trước đó; giữ nguyên mẫu số `300` cho chỉ số định trước và **báo bất định phần chấm mù theo cụm trên `27` cụm** (không mặc định `30` quan sát độc lập do có cụm lặp).

### 2.5 Đối soát Nguồn gốc Phase 0, `tab16`, `135 vs 140` FP Lịch sử, `Unseen`, Độ trễ, `B3` & Sai lệch Giao thức
- **`tab16` kiểm sai khác tuyệt đối (không dừng ở tương quan)**: Kiểm lại bằng scaler từ `c1_track_a_best.pt` (fit thuần `track_a_strict_phish/train_balanced.parquet`) kèm phép cắt biên `np.clip(..., -10.0, 10.0)` đúng dòng 269 của `run_c1_2_1.py` cho **`max_abs_diff = 0.0` (khớp bit float32 trên cả 16 cột, `0` NaN)** ở toàn bộ `val` (`6,818`), `test` (`18,575`) và `unseen` (`11,202`).
- **Bảng toàn bộ các tập Track A & phạm vi kiểm toán cục bộ**:
  - Từ `audit_report_v2_5.json` (`all_hard_assertions_passed = true`, `20-fold` cluster-disjoint) + kiểm chứng sống 5 vai trò trong `b3_colab_run.log`: `train` = `74,646` (`49,855` cụm; `train_balanced` = `36,769`), `val_dev` = `11,632` (`8,402` cụm; `val_dev_balanced` = `6,023`), `val_cal_c1` = `11,971` (`8,395` cụm), `val_c2_tune` = `6,827` (`4,214` cụm), `test` = `18,575` (`12,614` cụm).
  - **Nguồn gốc đủ 6 cụm few-shot cố định (`run_c2_c3_final_on_c1.py:94-101`)**: `3` cụm nằm trong `val_c2_tune` (`grp_3289`: 7 dòng PhishFuzzer private newsletter; `grp_56067`: 1 dòng BEC qwen3-30b; `grp_56805`: 1 dòng BEC deepseek-v4-flash) bị loại khỏi `val_c2_tune` → `6,827 − 9 = 6,818` dòng và `4,214 − 3 = 4,211` cụm (chia 50/50 thành `val_c2_dev` & `val_c2_thr`); `3` cụm còn lại (`grp_39125` corporate ham, `grp_14252` commercial spam, `grp_6590` credential phishing) thuộc các split Track A ngoài `val_c2_tune`/`test`/`unseen` (`{train, val_dev, val_cal_c1}`, chưa truy vấn lại phân vai cụ thể từng cụm trong 3 tập này trên đĩa cục bộ vì parquet lưu trên Kaggle; đã kiểm chứng `0/6` xuất hiện ở `val_c2_eval`, `test` và `unseen`).
  - *Công khai giới hạn cục bộ*: `train_balanced.parquet` nằm trên Kaggle output (không lưu trên đĩa cục bộ), nên giao cụm hạt giống giữa `unseen_8llm_ham` với `train`/`val_dev`/`val_cal_c1` chưa được đối soát lại trực tiếp trên đĩa cục bộ — chỉ khẳng định hai phép lọc `val` và `test` đã thực hiện.
  - `masked_8llm_zeroshot` (`25,252`): ghi rõ là **số liệu lịch sử Stage-1 C1** từ [c1_2_results_session_1_strict_m2b_m3.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c1_outputs/c1_2_results_session_1_strict_m2b_m3.json#L1020-L1028) (`Macro-F1@val_fpr1 = 0,7694`, `Recall = 0,6265`, `FPR = 0,0485`).
- **Giải trình chính xác `135` vs `140` FP lịch sử tại `0.1123`** (bản gốc [patch_c2_fpr_conformal_and_shortcut_audit.py](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/patch_c2_fpr_conformal_and_shortcut_audit.py#L184)):
  - Ngưỡng float64 thực tế của `patch1` là `0.11231594982012369` (đúng bằng `σ(0,12294 × (-12,0) - 0,59202)`). Trên `test`, có đúng **`6` thư âm tính mở** (`row_id`: `4683, 18587, 132838, 143963, 155377, 157219`) có `logit_diff = -12,0` khớp đúng điểm biên đó nên `>` trả `False` → `135` FP (`0,890%`).
  - Phase 0 dùng ngưỡng làm tròn 4 số `0.1123` làm `6` thư đó nhảy sang dương (`+6` FP → `141`) và áp strict fallback trên `row_id 153630` (`llm_json_ok = 0, p1 = 0,076`, `-1` FP) → **`135 + 6 - 1 = 140` FP**. Cả hai con số đều là tham chiếu lịch sử tiền 4D, không dùng để chọn lại cấu hình.
- **Sửa sai số `unseen_8llm_ham`**: từ `11,202 → 10,035` dòng, FPR giảm **`-0,07324 pp`** ở C1 (`3,312% → 3,239%`) và **`-0,06307 pp`** ở hai cascade (`3,571% → 3,508%`) — bỏ câu “Δ ≤ 0,06 pp”. Riêng `1,167` dòng bị loại có `48/1,167 = 4,113%` FP Qwen và `46/1,167 = 3,942%` FP C1.
- **Sửa báo cáo độ trễ & `A3`**: Ghi rõ `15,59 ms` / `82,69 ms` / `p99 = 3,04 ms` là **ước tính hỗn hợp (composite analytical estimate)** từ `C1` cố định trên L4 (`3,04 ms`) + `Stage-2` batch trên A100, không phải `p99` đo trực tiếp từng email. Tách `Post-Hoc n=249` khỏi bảng `A3` khóa (chỉ còn `n = 3` cấu hình khóa).
- **Sửa báo cáo `B3` Track B**: Giữ kết quả mô tả đơn seed (`3,042 → 3,068 / 3,345`, Macro-F1 `+0,7844 pp` canonical, `+0,63 pp` URL-dropped); ghi thẳng độ giảm khi bỏ URL tăng nhẹ `-0,06 → -0,21 pp`, `attachment_reply_phish` giảm `94 → 93 / 98`, không lưu dự đoán từng dòng nên chưa có CI theo `471` template, và không có bằng chứng trực tiếp từ B3 cho Track A.
- **Mục thay đổi giao thức so với kế hoạch 4D (Protocol Deviations)**:
  1. `B2`: Thay `meta-llama/Llama-3.1-8B-Instruct` (`BF16`, không truy cập được — HTTP 401 thiếu `HF_TOKEN`) bằng `google/gemma-4-12B-it` (`nf4_4bit`, quyết định chọn trước khi chạy Phase 1E).
  2. `1F / B3`: Tách khỏi phiên A100 (do trần guard `proj_CU = 5,94 > 5,5`) sang một phiên Colab riêng; `L4` trả `Service Unavailable` nên chạy trên `Tesla T4` (`0,86 CU`). Tổng cộng 2 phiên Colab = `4,36 + 0,86 = 5,22 CU ≤ 6,00 CU`.
- **Phiên bản phần mềm (Reproducibility Environment)**:
  - Local CPU (Phase 0, 2, 2B): `Python 3.12.10`, `NumPy 2.4.6`, `Pandas 2.3.3`, `SciPy 1.17.1`, `scikit-learn 1.8.0`, `PyTorch 2.6.0+cu124` (`CUDA_VISIBLE_DEVICES=""`), `Transformers 5.13.0`.
  - Colab A100 (Phase 1A–1E): `transformers 5.27.1`, `bitsandbytes`, `accelerate` (`NF4`).
  - Colab T4 (Phase 1F / B3): `PyTorch 2.14.1+cu130`, `Transformers 5.24.1`.
  - Artifact đối soát mới: [phase2b_reviewer_diagnostics_verified.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/phase2b_reviewer_diagnostics_verified.json) (đính kèm toàn bộ code [run_phase2b_reviewer_diagnostics.py](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/run_phase2b_reviewer_diagnostics.py)).

---

## 3. Việc Duy Nhất Còn Lại Trước Khi Khóa Toàn Bộ Bảng Bản Thảo

- **Hạng mục 1 (thủ công, `0 GPU`)**: Giao [c5_blind_rater_sheet_30_NO_LABELS.csv](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/c5_blind_rater_sheet_30_NO_LABELS.csv) cho người chấm độc lập (không cho xem khóa điều kiện hoặc nhận xét trước đó) để điền 2 cột `orig_is_valid_phish` và `adv_preserves_phish_intent`, sau đó đối chiếu với [c5_blind_rater_key_PRIVATE.csv](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/c5_blind_rater_key_PRIVATE.csv) để ghi tỷ lệ bảo toàn ý định thực tế kèm bất định vào Mục C5.
- **Không chạy thêm bất kỳ mô hình GPU nào (`0 CU` bổ sung)**. Toàn bộ số liệu cho bản thảo Paper 1 đã khóa sạch theo đúng kết luận bảo vệ được ở đầu tài liệu.
