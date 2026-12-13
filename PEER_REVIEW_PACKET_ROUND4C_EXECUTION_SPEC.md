# PEER REVIEW PACKET — VÒNG 4C (ĐẶC TẢ THỰC THI & BẢN VÁ CHI TIẾT TRƯỚC KHI CHẠY LOCAL AUDIT & A100)

> **CHỈ DẪN CHO REVIEWER #2 (KIỂM ĐỊNH ĐẶC TẢ THỰC THI VÒNG 4C):**
> Tài liệu này trả lời trực diện **5/5 điểm chặn vòng 4B** bằng thiết kế thực thi cụ thể (công thức, phân hoạch cụm, quy tắc chọn hệ thống chính, quy tắc fallback, assertion kiểm lỗi và kiểm chứng trực tiếp trên dữ liệu đĩa).
> Scope giữ cứng: **`A2`, `B4`, `B5` = `CUT` khỏi Paper 1**. Chỉ còn **`Local Audit` -> `A1` -> `B1` -> `B2` -> `B3` -> `A3`** trong 1 phiên A100 (`<= 6 CU`).
> Đề nghị Reviewer #2 kiểm tra từng mục 1–5 và chốt: **`GO` / `BLOCKED`** cho `Local Audit`, `A1`, `B1`, `B2`, `B3`, `A3` (và nêu đích danh điều kiện chặn nếu còn).

---

## 0. Xác Minh Thực Tế Trên Đĩa Vừa Thực Hiện (Làm Rõ Hai Lỗi Vòng 4B)

Trước khi viết code vá, nhóm đã đối soát trực tiếp mã nguồn và các tệp parquet hiện hữu:

1. **Giải thích 2 hàng `DualRobust` giống hệt nhau ở bảng vòng 4B:**
   - Trong `patch_c2_fpr_conformal_and_shortcut_audit.py` (dòng 233), mã tính `thr_locked = max(0.231081, thr_cp95_row)`. Vì `DualRobust + PlattReplace` có `thr_cp95_row = 0.4406 > 0.2311` và `DualRobust + PlattConvex` có `0.2602 > 0.2311`, hai cột dùng **đúng cùng một ngưỡng**. Lỗi nằm ở tiêu đề cột vòng 4B ghi nhầm thành `(0.2311)` thay vì `max(0.2311, thr_cp95)`.
   - **Khắc phục:** Bỏ hoàn toàn cột lai `max(0.2311, thr_cp95)` khỏi bảng chính; chỉ so sánh các chính sách trên **cùng một quy tắc đặt ngưỡng duy nhất** (`val_c2_thr`). Rút hoàn toàn tuyên bố so chéo `URL-less 631 -> 632`: báo đúng bản chất là ở cùng quy tắc ngưỡng, `PlattReplace` giảm mạnh FP (đưa hệ thống từ trượt trần `1.00%` về đạt `FP <= 151` và tăng Macro-F1) nhưng đánh đổi tăng nhẹ FN và giảm nhẹ số ca URL-less.

2. **Phát hiện hai lỗ hổng độ phủ & tính hợp lệ của điểm Stage-2 (`Qwen3.5-9B`) đang có trên đĩa:**
   - **Thiếu điểm Stage-2 trên `unseen_8llm_ham` (`11,202` email):**
     - `val` (`6,818`): `OOD1%` thiếu `0/69`, `OOD2%` thiếu `0/137`, `DualRobust` thiếu `0/182`.
     - `test` (`18,575`): `OOD1%` thiếu `0/217`, `OOD2%` thiếu `0/357`, `DualRobust` thiếu `0/493`.
     - **`unseen_8llm_ham` (`11,202`):** `OOD1%` thiếu `0/324`, `OOD2%` thiếu **`29/398`**, **`DualRobust` thiếu `437/856` (`51%`)** — mã cũ (dòng 185) đã âm thầm thay bằng `p1_u`.
   - **Lỗi xử lý dòng `llm_json_ok == 0`:** Trên đĩa có `1` dòng `val` và **`26` dòng `test`** có `llm_ran == 1` nhưng `llm_json_ok == 0` (trong đó `25` dòng có `llm_logit_hit = NaN` và bị điền mặc định `llm_logit_diff = 0.0`, khiến Platt cũ tính `sigmoid(b) = 0.356` thay vì fallback).

---

## 1. Đặc Tả Bước 1 — `Local Audit` (`0 CU`, Chạy Trước Toàn Bộ Các Bước Khác)

Mọi kết quả bước này được xuất ra 1 tệp kiểm toán niêm phong `local_audit_round4c_verified.json` + manifest chia cụm `val_c2_split_manifest.json` (có SHA-256) trước khi chạy bất kỳ mã nào khác.

### 1.1. Tách độc lập `val_c2_tune` theo cụm (khóa Điểm Chặn #3 cho cả `Qwen` & `Llama`)
- Hiện trạng `val_c2_tune` (sau loại 6 cụm few-shot): `6,818` dòng / **`4,211` cụm duy nhất** (`5,709` âm trên `3,830` cụm âm; `1,109` dương trên `381` cụm dương).
- Chia cứng 1 lần duy nhất theo **`cluster_group_id`** (seed `42`, phân tầng theo `(label, sub_corpus)`) thành 2 tập rời nhau `100%` theo cụm, dùng chung cho mọi mô hình (`C1`, `Qwen3.5-9B`, `Llama-3.1-8B-Instruct`):
  - **`val_c2_dev` (~`2,105` cụm, ~`2,855` dòng âm / ~`1,915` cụm âm):**
    - Fit bộ phân loại Gate `G4` (`PCA-32 + LedoitWolf + LogisticRegression C=0.03`, chỉ dùng `text_canonical` + output C1, không metadata). Kiểm chứng nội bộ bằng 5-fold Cluster-CV trong `val_c2_dev`, sau đó fit `G4` cuối trên `val_c2_dev` và đóng băng.
    - Khóa ngưỡng điểm cố định của Gate thuần từ phân vị của `val_c2_dev`: $\tau_{\text{ood},1\%}$, $\tau_{\text{ood},2\%}$, $\tau_{\text{ent},1.5\%}$ (quy tắc hòa cứng: mở gate khi `score >= tau`). Tuyệt đối không dùng top-k trên `val_c2_thr`, `test`, hay `unseen`.
    - Fit `Platt (a, b)` (và trọng số convex $\alpha$) riêng cho từng model (`Qwen` / `Llama`) **chỉ trên các dòng Gate mở & hợp lệ (`s2_valid == True`) thuộc `val_c2_dev`**.
  - **`val_c2_thr` (~`2,106` cụm, ~`2,854` dòng âm / ~`1,915` cụm âm — 0% giao cụm với `val_c2_dev`):**
    - Sau khi đóng băng `C1`, `G4`, ngưỡng Gate, `LLM`, `Platt (a, b)`, chấm toàn cascade trên `val_c2_thr` (bắt buộc `missing_s2 == 0` sau khi bổ sung S2 ở A100 nếu Gate refit mở thêm dòng mới ngoài 416 dòng cache cũ).
    - Đặt ngưỡng phân loại $\tau_{\text{sys}}$ **chỉ từ tập âm độc lập `val_c2_thr`** theo đúng 2 quy tắc bảo thủ khóa trước (áp dụng giống hệt cho `Stage1_Only_C1` lẫn các cấu hình cascade):
      1. **Quy tắc chính — `Cluster-CP95` (hợp lệ cấp cụm độc lập):** lấy điểm cực đại trên mỗi cụm âm của `val_c2_thr` ($n_c \approx 1,915$ cụm âm độc lập), chọn $k$ lớn nhất sao cho cận trên Clopper–Pearson 95% $\le 0.01$ ($k \approx 11$ cụm), đặt $\tau_{\text{sys}} = s_{(n_c - k)}$ (quy tắc quyết định: dự đoán dương khi `score > tau_sys` ở độ chính xác `float64`, ghi rõ `n_boundary_ties`).
      2. **Quy tắc tham chiếu — `Row-CP95`:** tính trên $n_{\text{row}} \approx 2,854$ dòng âm ($k \approx 19$), **chỉ gọi là quy tắc đặt ngưỡng bảo thủ theo cận Clopper–Pearson theo dòng** (không tuyên bố định lý i.i.d. khi có cụm).
  - **`val_cal_c1` (`11,971` dòng):** giữ nguyên trạng đã khóa cho Temperature Scaling của Stage-1 C1; ngưỡng lịch sử `0.231081` không dùng làm quy tắc chọn chính sách.

### 1.2. Quy tắc hợp lệ điểm S2 & Fallback khóa cứng (khóa Điểm Chặn #2)
- Định nghĩa duy nhất áp dụng cho mọi tập (`val_c2_dev`, `val_c2_thr`, `test`, `unseen_8llm_ham`, C5):
  ```
  s2_valid(x) = (llm_ran == 1) AND (llm_json_ok == 1) AND (llm_logit_hit == 1) AND isfinite(llm_logit_diff)
  ```
- Quy tắc nhánh mở Gate (`g(x) == 1`):
  - Nếu `s2_valid(x) == True`: tính `p2(x) = sigmoid(a * llm_logit_diff + b)` và áp dụng quy tắc kết hợp (`Replace` hoặc `Convex`).
  - Nếu `s2_valid(x) == False` (timeout, refusal, JSON hỏng, thiếu logit verdict): **cấm điền `0.0` vào Platt**; fallback tất định sang điểm Stage-1 `p_casc(x) = p1(x)`, giữ nguyên trong mẫu số, và công bố rõ `n_fallback` + `fallback_rate` riêng trên từng bảng.
- Quy tắc kiểm tra thiếu dữ liệu (`missing_s2`): trước khi xuất bất kỳ bảng kết quả nào trên `val_c2_dev`, `val_c2_thr`, `test`, hoặc `unseen_8llm_ham`, chạy assertion `assert ((g == 1) & (llm_ran == 0)).sum() == 0`. Nếu khác `0`, gom toàn bộ danh sách dòng thiếu vào hàng đợi chấm bù trên A100 ở Bước 2 (cùng lúc nạp `Qwen3.5-9B`).

### 1.3. Quy tắc chọn 1 chính sách hệ thống duy nhất (khóa Điểm Chặn #2 — không chọn theo `test`)
- Tập ứng viên khóa trước gồm đúng 4 cấu hình cascade:
  `{OODGate_1pct, DualRobustGate} × {PlattReplace, PlattConvexFusion}`
  đặt cạnh mốc đối chứng bắt buộc `Stage1_Only_C1` (cùng quy tắc đặt ngưỡng `val_c2_thr`).
- **Quy tắc chọn hệ thống chính (thuần trên `val_c2_thr`, không nhìn `test`):**
  1. Loại mọi ứng viên có tỷ lệ chuyển tiếp trên `val_c2_thr` vượt `3.5%`.
  2. Chọn ứng viên đạt **`Macro-F1` cao nhất trên `val_c2_thr`** dưới quy tắc ngưỡng chính `Cluster-CP95` (nếu 2 ứng viên chênh `< 0.001` Macro-F1 trên `val_c2_thr`, chọn ứng viên có tỷ lệ chuyển tiếp thấp hơn).
- **Cam kết đồng bộ 100%:** Hệ thống thắng theo quy tắc trên trở thành **hệ thống chính duy nhất** của toàn bài báo — mọi bảng (Clean Test `TP/FP/TN/FN`, 5 nhóm âm, `unseen_8llm_ham`, `masked_8llm_zeroshot`, Latency p50/p95/p99 có/không XAI, và C5 `A1`+`B1`) đều đo trên **đúng hệ thống chính đó**. Nếu trình bày thêm đối chứng giữa `OODGate_1pct` và `DualRobustGate`, bắt buộc hoàn thiện đủ `missing_s2 == 0` (kể cả `437` dòng `unseen_8llm_ham` của `DualRobust`) và đo đủ C5 trên **từng** cổng, không ghép chéo số giữa hai cổng.
- **Công khai tính hậu nghiệm:** Ghi nhận rõ trong bài báo rằng việc tách lại `val_c2_tune` và chuẩn hóa giao thức diễn ra sau khi đã xem kết quả `test` ở các vòng trước (post-hoc audit protocol), không gọi là lần mở `test` đầu tiên.

### 1.4. Kiểm toán nguồn gốc, 16 biến tabular & bảng số đếm nguyên
- Kiểm tra giao bằng `0` (`assert == 0`) giữa `train`, `val_dev`, `val_cal_c1`, `val_c2_dev`, `val_c2_thr`, `test`, `unseen_8llm_ham`, `masked_8llm_zeroshot`, 6 cụm few-shot trên các khóa: `cluster_group_id`, `orig_id` (khi tồn tại), SHA-256 `text_canonical` và SHA-256 văn bản gốc.
- Kiểm tra lại 16 biến tabular trên mẫu xác nhận chỉ phụ thuộc `text_canonical` (scaler fit thuần từ `train`, không rò năm/email/nguồn).
- Xuất trực tiếp từ dự đoán gốc (không suy ngược từ số làm tròn): `TP, FP, TN, FN` nguyên, `FP <= 151` (boolean chính xác), `URL-less TP / 651`, và FPR trên đủ **5 nhóm âm** của `test` (`human_mixed: 6,968`, `spam_mixed: 5,748`, `public_seeded: 2,110`, `private_manual: 182`, `modern_bec_2llm: 155`), cùng quyền tải `meta-llama/Llama-3.1-8B-Instruct` trên máy local.

---

## 2. Đặc Tả Bước 2 — Vá `A1` (`run_c5_gate_evasion.py`, Local RTX 3050 Ti, `0 CU`)

Khắc phục triệt để **Điểm Chặn #4** bằng cách **chạy lại đồng bộ cả 3 điều kiện từ đầu trên cùng một giao thức duy nhất** (kết quả cũ không có trần độ dài chỉ lưu riêng làm mốc lịch sử, không đưa vào bảng so sánh chính):

1. **Tập gốc & mẫu số cố định:**
   - Rút `300` cụm phishing duy nhất (`1` email/cụm, phân tầng theo `sub_corpus`) từ tập các email dương trên `test` mà `C1` phát hiện đúng tại **đúng ngưỡng nhánh đóng $\tau_{\text{closed}}$** của hệ thống chính đã khóa ở Bước 1 (công bố rõ mẫu số `n_clean_detected_pool` và tỷ lệ trên tổng `3,412` email dương).
2. **Giao thức đồng nhất tuyệt đối cho cả 3 điều kiện (`Attack 1`, `Attack 2`, `Attack 3`):**
   - **Threat model gọi đúng tên:** *Adaptive score-based gray-box* (chỉ quan sát điểm đầu ra `p_1, H, s_OOD`).
   - **Ngân sách & toán tử giống hệt nhau:** `48` queries/email (`6` thế hệ × `8` biến thể), cùng `8` toán tử đột biến, cùng bộ tìm kiếm UCB1 cơ bản (không đổi bộ tìm kiếm khi so 3 mục tiêu; nhánh `ShinkaEvolve` 3 cơ chế với tiền lọc char 4-gram 0-query nếu chạy sẽ tách thành phụ lục ablation riêng trên cùng Attack 3).
   - **Độc lập giữa các cụm khi suy luận thống kê:** **Reset hoàn toàn trạng thái bandit (`op_counts`, `op_rewards`) về mặc định cho từng email** (loại bỏ trạng thái chia sẻ xuyên 300 email, đảm bảo 300 cụm độc lập thực sự khi làm paired cluster bootstrap).
   - **Ràng buộc hợp lệ chung (vá lỗ hổng truncation `HEAD=256 + TAIL=128`):**
     `token_retention_rate >= 0.70` **AND** `len_tokens(mut) <= min(360, 1.5 * len_tokens(orig) + 40)`.
     Ghi riêng số ứng viên bị loại do vi phạm ràng buộc ở mỗi điều kiện.
   - **3 hàm mục tiêu chuẩn hóa thang đo (từ đúng ngưỡng khóa trên `val_c2_dev`):**
     - `Attack 1 (Target C1 + Entropy)`: $p_1(x') + \alpha_1 \min\bigl(2, \max(0, (H(x') - \tau_{\text{ent}})/\tau_{\text{ent}})\bigr)$
     - `Attack 2 (Target C1 + OOD)`: $p_1(x') + \alpha_2 \min\bigl(2, \max(0, (s_{\text{OOD}}(x') - \tau_{\text{ood}})/\tau_{\text{ood}})\bigr)$
     - `Attack 3 (Target C1 + Primary/DualRobust Gate)`: nhắm đồng thời đúng biểu thức mở Gate của hệ thống chính (nếu là `DualRobust`, cộng cả hai số hạng biên chuẩn hóa của $\tau_{\text{ent},1.5}$ và $\tau_{\text{ood},2.0}$; nếu hệ thống chính là `OODGate_1pct`, Attack 2 nhắm trực tiếp $\tau_{\text{ood},1.0}$ và Attack 3 nhắm `DualRobust` để đối chứng 2 cổng).
   - **Quy tắc chọn mẫu & bootstrap ghép cặp:** Chọn đúng `1` biến thể tốt nhất (loss thấp nhất trong các mẫu hợp lệ) cho mỗi `(cluster_group_id, condition)`. Khi tính 95% CI hiệu giữa 2 điều kiện, rút **cùng tập ID cụm** đồng thời cho cả 3 điều kiện (`B = 1,000`), giữ nguyên mọi biến thể cùng cụm.
   - **Kiểm tra mù bảo toàn ý định:** Kiểm tra thủ công mù trên mẫu ngẫu nhiên `n = 30` ca vượt qua thành công (phân tầng 3 điều kiện), báo rõ đây là **kiểm tra mẫu (sample audit)** cùng tỷ lệ ca mất ý định lừa đảo, không khẳng định 100% mẫu đều giữ nguyên ý định.

---

## 3. Đặc Tả Phiên Colab A100 Duy Nhất (`<= 6 CU` — 3 Bước Thứ Tự Cứng)

### Bước 3A — Chấm Bù Độ Phủ S2 & Chạy `B1` (`Qwen3.5-9B` NF4 — Ưu Tiên #1, `~1.5–2.0 CU`)
Nạp `Qwen3.5-9B` NF4 đúng **1 lần**, đo tốc độ thực trên dev để cập nhật dự toán CU, sau đó chạy liền 2 gói:
1. **Gói B1-Backfill (Khóa `missing_s2 == 0` tuyệt đối):**
   - Chấm bổ sung toàn bộ các dòng mà Gate khóa từ `val_c2_dev` mở nhưng chưa có `llm_ran == 1` trên `val_c2_dev`, `val_c2_thr`, `test`, và **`unseen_8llm_ham`** (bao gồm toàn bộ `~437` dòng còn thiếu của `DualRobust` nếu `DualRobust` được chọn hoặc đưa vào bảng so sánh).
   - Sau gói này, fit lại `Platt (a, b)` trên `val_c2_dev` (chỉ dòng `s2_valid`), đặt ngưỡng $\tau_{\text{sys}}$ cố định trên `val_c2_thr` (`Cluster-CP95` & `Row-CP95`), kiểm `assert missing_s2 == 0` trên mọi tập.
2. **Gói B1-E2E (Đánh giá C5 End-to-End — khóa Điểm Chặn #5):**
   - Với **từng điều kiện tấn công** (`Attack 1`, `Attack 2`, `Attack 3`, mỗi điều kiện giữ riêng mẫu số `300` cụm duy nhất, khóa khóa chính `(cluster_group_id, condition)`):
     - Chạy `Qwen3.5-9B` Hardened Prompt trên **TẤT CẢ các dòng có Gate mở ($g = 1$)** — bao gồm cả `FN_open` (S1 sai ở $\tau_{\text{closed}}$) **lẫn `TP_open` (S1 đúng ở $\tau_{\text{closed}}$)**.
     - Áp dụng đúng quy tắc `s2_valid` + fallback + ngưỡng $\tau_{\text{sys}}$ đã khóa:
       $$d_1(x) = \mathbb{I}[p_1(x) > \tau_{\text{closed}}], \qquad d_C(x) = (1 - g(x)) d_1(x) + g(x) d_R(x), \qquad FN_C = FN_1 - N_{0\to 1} + N_{1\to 0}$$
     - **Assertion bắt buộc:** `assert ((g == 0) & (d_C != d_1)).sum() == 0` (nhánh đóng gate không đổi bất kỳ quyết định nào).
     - **Tách rõ 2 mốc đối chiếu:** (i) so `d_C` với `d_1` tại đúng ngưỡng nhánh đóng $\tau_{\text{closed}}$ (cô lập thuần tác dụng S2 trên nhóm $g=1$), và (ii) so với `Stage1_Only_C1` tại ngưỡng hiệu chuẩn độc lập $\tau_{\text{C1}}$ của riêng C1.
     - Công bố đầy đủ cho từng điều kiện: `FN_closed` (và cận trần recall $(300 - \text{FN}_{\text{closed}})/300$), `FN_open`, `TP_open`, $N_{0\to 1}$ (ca cứu thực), $N_{1\to 0}$ (ca S2 làm hỏng), `n_fallback`, `FN_C`, Recall toàn hệ thống, và tỷ lệ C3 Exact Grounding trên mẫu adversarial. (Nhóm `FN_closed` không chạy cưỡng bức S2 để tính vào recall.)
- Giải phóng sạch VRAM trước khi sang Bước 3B.

### Bước 3B — Chạy `B2` (`Llama-3.1-8B-Instruct` BF16 — Ưu Tiên #2, `~1.5–2.0 CU`, có điều kiện)
- **Điều kiện vào bước:** Đã xác nhận quyền tải HF ở Bước 1 **AND** $CU_{\text{used}} + \hat r(\hat t_{B2} + \hat t_{\text{save}}) \le 6.0$. Nếu không thỏa -> bỏ qua và bỏ claim cross-family (không đổi sang Qwen khác).
- **Thiết kế tách độc lập hiệu chuẩn (khóa Điểm Chặn #3):**
  - Giữ nguyên `C1`, `G4` và ngưỡng Gate khóa từ `val_c2_dev` (cùng chính xác tập chuyển tiếp với Qwen: mọi dòng `g == 1` trên `val_c2_dev`, `val_c2_thr`, `test`, `unseen_8llm_ham`).
  - Dùng **đúng cùng phân hoạch `(val_c2_dev, val_c2_thr)` của Qwen**:
    - Fit `Platt_Llama (a_L, b_L)` chỉ trên các dòng `g == 1 & s2_valid` thuộc **`val_c2_dev`**.
    - Cố định mô hình, đặt ngưỡng $\tau_{\text{Llama}}$ chỉ trên **`val_c2_thr`** theo **cùng quy tắc `Cluster-CP95` / `Row-CP95`** đã khóa (phép thử chính: *thay model kèm hiệu chuẩn lại theo cùng quy tắc*). Báo thêm phép thử phụ *giữ nguyên ngưỡng số $\tau_{\text{Qwen}}$ trên điểm Platt của Llama*.
  - Đo đầy đủ: hiệu năng trên nhóm chuyển tiếp + toàn cascade, `n_fallback`, latency (p50/p95/p99), và C3 Exact Grounding + kiểm định xóa bằng chứng đối chứng với xóa đoạn ngẫu nhiên cùng độ dài/vị trí/loại token.
  - **Giới hạn tuyên bố:** Ghi tường minh `Qwen3.5-9B` NF4 vs `Llama-3.1-8B-Instruct` BF16 thay đồng thời họ model, kiến trúc và precision nên chỉ kết luận **khả năng thay thế Stage-2 ngoài họ Qwen**, chưa tách thiên vị cùng họ khỏi precision.
- Giải phóng sạch VRAM.

### Bước 3C — Chạy `B3` (`TrackB_PreEnt_YearEmail_Ablation` — Ưu Tiên #3, `~0.5 CU`, ~5 phút)
- **Điều kiện vào bước:** $CU_{\text{used}} + \hat r(\hat t_{B3} + \hat t_{\text{save}}) \le 6.0$.
- **Bản vá & pre-train verification check trên `run_c1_2_1.py`:**
  - Vá dòng 309, 371, 378, 1433, 1791: tạo cột `text_pre_ent_url_dropped` (chỉ loại `<URL>` từ `text_pre_ent`, giữ nguyên `<YEAR>` và `<EMAIL>`) dùng cho cả **View 2** lẫn nhánh đánh giá `all_url_dropped` (`val_dev`, `test`).
  - Chạy tiến trình tách biệt thuần cho Track B 3-class (không thay `VOCAB_SIZE` của Track A; giữ nguyên split, seed, budget token, bước tối ưu).
  - **Pre-train assertion (in log kiểm chứng trước epoch 1):** kiểm tra 10 mẫu sau token hóa giữa `text_canonical` và `text_pre_ent` trên cả View 1, View 2 và `all_url_dropped`, xác nhận `<YEAR>` và `<EMAIL>` được mã hóa thành token riêng trong cả 3 nhánh và chỉ khác phần mã hóa thực thể đúng dự kiến.
- **Tắt VM bắt buộc (`colab stop`)** ngay khi lưu xong artifact, xác nhận `0` VM chạy.

---

## 4. Đặc Tả Bước 4 — Tổng Hợp Local & `A3` (`0 CU`)

- Xuất bảng cuối duy nhất gồm: `TP/FP/TN/FN` nguyên (`FP <= 151`), 5 nhóm âm tách riêng, `unseen_8llm_ham` (`missing_s2 == 0`), `masked_8llm_zeroshot`, paired cluster bootstrap 95% CI (`B=1,000`, nêu rõ null/đuôi, không ghi `p=0.0`), latency trung bình + p95/p99 tách riêng **chỉ phân loại** và **kèm XAI**.
- **`A3` (phụ lục mô tả):** Chỉ tính Kendall $\tau_b$ và Spearman $\rho$ (hạng trung bình khi hòa, đảo chiều `1 - FPR`) trên danh sách cố định các cấu hình đủ chỉ số và hợp lệ định trước (không loại cấu hình theo kết quả test). Nếu số cấu hình hợp lệ chung `< 10`, bỏ hệ số tương quan xếp hạng và chỉ công bố bảng số liệu gốc.

---

## 5. Yêu Cầu Chốt Vòng 4C Từ Reviewer #2

Trả lời ngắn gọn 2 phần:
1. **Phán quyết từng hạng mục (`Local Audit`, `A1`, `B1`, `B2`, `B3`, `A3`):** `GO` hay `BLOCKED`.
2. **Điểm chặn còn sót (nếu còn):** chỉ nêu lỗi còn khả năng làm sai kết luận hoặc vi phạm quy tắc thống kê/leakage; nếu đã sạch, xác nhận cho phép chạy `Local Audit -> A1` ngay.
