# PEER REVIEW PACKET — VÒNG 4B (BẢN HỢP NHẤT SAU PHẢN BIỆN 2 REVIEWER ĐỘC LẬP)

> **CHỈ DẪN CHO REVIEWER #2 (KIỂM ĐỊNH CHỐT VÒNG 4B):**
> Bản này đã hợp nhất phản biện của 2 reviewer độc lập (gồm kiểm chứng trực tiếp trên code và JSON/parquet trên đĩa).
> Không tóm tắt lại, không khen xã giao. Hãy kiểm tra xem bản kế hoạch rút gọn dưới đây còn lỗ hổng chặn đường nào về rò rỉ dữ liệu, tính nhất quán thống kê, hoặc thiết kế thực nghiệm hay không, rồi chốt phán quyết **`APPROVE TO RUN` / `BLOCKED`** cho từng mục (`Local Audit`, `A1`, `B1`, `B2`, `B3`, `A3`).

---

## 1. Quyết Định Phạm Vi (Scope Freeze Cho Paper 1)

| Hạng mục | Quyết định chốt | Ghi chú phạm vi |
|---|---|---|
| **`A2`** (Low-dim ES trên `val_c2_tune`) | **`CUT` vĩnh viễn** | Trên `val_c2_tune` (`6,818` dòng), chỉ `416` dòng (`6.1%`) có điểm S2 (`279` ham / `137` phish); ~`11` FP/fold khiến ES `10–20` tham số bị kiểm duyệt mẫu và overfit. Chỉ trích dẫn `2509.24372` ở *Discussion*. |
| **`B4`** (`VR-WhitenLoRA` + `PAFT`) | **`CUT` khỏi Paper 1** | Tách thành nghiên cứu Continual Learning riêng (Paper 2 trên `Llama-3.1-8B-Instruct` BF16 thuần, không ép lên `Qwen3.5-9B` NF4 DeltaNet, đủ ma trận đối chứng 4–6 nhánh). |
| **`B5`** (C1 Observed-label $J_Q$ trên `WithWeak8LLM`) | **`CUT` khỏi Paper 1** | Tách sang thí nghiệm nhãn yếu riêng (ghi nhận tương đương GCE — Zhang & Sabuncu 2018 với $q_{\text{GCE}} = 1 - q$, cần đủ control `CE + LS=0.0` và kiểm định matched-FPR trước khi chạy). |
| **`Local Audit` + `A1` + `A3`** | **CHẠY LOCAL (`0 CU`)** | Khóa số liệu nhất quán, vá code C5 & B3 trước khi bật GPU. |
| **`B1` -> `B2` -> `B3`** | **1 PHIÊN A100 (`~3–4 CU`, trần `6 CU`)** | Chỉ chạy 3 hạng mục đóng kín lỗ hổng trực tiếp của C1–C5. |

---

## 2. Xử Lý Toàn Bộ Lỗi Chặn Đường (Blocking Fixes) Trước Khi Chạy GPU

### 2.1. Minh bạch điểm vận hành, khóa 1 chính sách chính & sửa lỗi số liệu đã xác minh trên đĩa

Từ file thực tế `patch1_strict_fpr1_conformal_and_shortcut_audit.json` (`test = 18,575` dòng: `3,412` dương / `15,163` âm; điều kiện cứng `Test FPR <= 1.00%` $\iff$ **`FP <= 151`**):

| Chính sách (`test = 18,575`) | Esc % | Quy tắc CP95 (`val_c2_tune`): Thr / FPR / Rec / URL-less / F1 | Quy tắc khóa `val_cal_c1` (`0.2311`): FPR / Rec / URL-less / F1 / Lỗi |
|---|---:|---|---|
| `Stage1_Only_C1` | `0.00%` | `0.0517` / **`1.21%` (FAIL)** / `0.9851` / `0.9754` / `0.9792` | `0.97%` (PASS) / `0.9807` / `0.9693` / `0.9811` / `213` |
| `OODGate_1pct + PlattReplace` | `1.17%` | `0.1123` / **`0.89%` (PASS)** / `0.9830` / `0.9708` / `0.9828` | `0.71%` (PASS) / **`0.9754`** / **`0.9585`** / `0.9828` / `192` |
| `DualRobustGate + PlattReplace` | `2.65%` | `0.4406` / **`0.73%` (PASS)** / **`0.9725`** / `0.9570` / `0.9816` | `0.73%` (PASS) / `0.9725` / `0.9570` / `0.9816` / `205` |
| `DualRobustGate + PlattConvexFusion` | `2.65%` | `0.2602` / **`1.12%` (FAIL)** / `0.9839` / `0.9800` / `0.9801` | `1.12%` (FAIL) / `0.9839` / `0.9800` / `0.9801` / `225` |

**Cam kết sửa triệt để ở bước Local Audit (`0 CU`):**
1. **Không so chéo 2 quy tắc ngưỡng và không giấu tụt Recall:** Công khai đủ `TP, FP, TN, FN` nguyên cho mọi điểm vận hành (nhấn rõ tại `0.2311`, `OODGate_1pct + PlattReplace` giảm `39` FP nhưng tăng `18` FN: `Rec 0.9807 -> 0.9754`, `URL-less 0.9693 -> 0.9585`; còn tại `CP95`, `Stage1_Only_C1` trượt luật `FP <= 151` ở `1.21%`).
2. **Đóng băng 1 chính sách triển khai chính duy nhất** theo quy tắc validation khóa trước; báo đầy đủ **5 nhóm âm + `unseen_8llm_ham` (`11,202`) + `masked_8llm_zeroshot` (`25,252`) + độ chính xác + an ninh C5** trên **đúng cùng chính sách đó** (không ghép FPR/latency của `OODGate_1pct` với bypass của `DualRobust`). Muốn so `OODGate_1pct` và `DualRobust`, báo đủ cả hai trục cho **từng** cấu hình.
3. **Sửa 5 điểm trình bày thống kê & kỹ thuật:**
   - **Bỏ ghi `p = 0.0` / `p = 0.000`:** Báo 95% paired cluster bootstrap CI (`B = 1,000`, giữ trọn cụm và biến thể), nêu rõ giả thuyết gốc, số đuôi; nếu báo p-value kiểm định Monte Carlo thì dùng `(b+1)/(B+1)` trên phân phối null định nghĩa tường minh.
   - **URL-less:** Ghi rõ chênh `0.9693 -> 0.9708` trên `651` email dương là ròng `+1` ca (`631 -> 632`), không ghép nhóm tự nhiên với tập che URL nhân tạo.
   - **Conformal:** Sửa cụm *"100% trùng DualRobust"* thành **tập con** (`136/136 ⊂ DualRobust`, báo rõ giao, hai phần riêng và số lỗi bắt thêm); báo cả `set_size_0`; không chuyển bảo đảm độ phủ của C1 sang cascade hay nhóm qua gate.
   - **Latency:** Tách rõ latency **chỉ phân loại** (`3–41 ms` trung bình, bổ sung p95/p99 theo tuyến) và latency **kèm giải thích XAI** (Tier-1 XAI `67.7 ms`, Tier-2 JSON).
   - **Khớp công thức với code:** Sửa typo `L_jsd` trong tài liệu thành **`sym_kl`** (symmetric KL đúng theo `run_c1_2_1.py:514–517`).

### 2.2. Kỷ luật Zero-Leakage, kiểm nguồn gốc & vai trò các split

1. **Đóng băng lịch sử hậu nghiệm:** Ghi nhận tường minh trong bài báo rằng các phân tích tinh chỉnh ngưỡng/phân tầng sau khi đã mở `test` là phân tích hậu nghiệm (post-hoc audit), không gọi là lần mở `test` đầu tiên.
2. **Bảng nguồn gốc (provenance audit, `0 CU`):** Kiểm giao tuyệt đối theo `cluster_group_id`, `orig_id`, SHA-256 văn bản trước/sau canonicalization, họ template, 6 cụm few-shot, và các tập ngoài (`unseen_8llm_ham`, `masked_8llm_zeroshot`); xác minh lại 16 biến tabular chỉ phụ thuộc `text_canonical` (scaler fit thuần trên `train`).
3. **Vai trò split:**
   - `val_cal_c1` (`11,971` dòng): khóa nguyên làm tập hiệu chuẩn Stage-1 C1 (không đụng lại).
   - `val_c2_tune` (`6,818` dòng): tách theo cụm (hoặc OOF chặt chẽ không trùng fold) giữa phần fit `G4`/Platt và phần đặt ngưỡng `CP95` cố định (ghi rõ quy tắc xử lý hòa `>=`, tuyệt đối không lấy top-k trên `test`).

### 2.3. Vá `A1` (`run_c5_gate_evasion.py`, Local `0 CU`) — Sửa 3 bug code + Tách biến tìm kiếm

1. **Gọi đúng threat model:** **Adaptive score-based gray-box** (nêu rõ phạm vi quan sát chỉ gồm điểm đầu ra `p_1, H, s_OOD`, không gọi là white-box). Khóa cố định hành vi bandit (reset theo từng email cho independent attack, hoặc ghi rõ campaign-level nếu giữ global stats).
2. **Sửa 3 bug thật vừa phát hiện trong `run_c5_gate_evasion.py`:**
   - *Bug 1 (Sai ngưỡng Gate, dòng 397–398):* Code cũ nhắm `ent_thrs_val['3']` và `ood_thrs_val_oof['3']`, không khớp `DualRobustGate`. Khóa ngưỡng đúng của `DualRobustGate` từ `val_c2_tune`: `tau_ent1.5 = 0.086158`, `tau_ood2.0 = 0.028950`.
   - *Bug 2 (Lệch thang phạt OOD, dòng 501):* Thay `max(0, o - thr_ood) * 3.0` (chỉ ~`0.05` so với `p_1 ∈ [0, 1]`) bằng biên chuẩn hóa theo ngưỡng (clip tại `2.0`):
     $$L_{\text{atk3}}(x') = p_1(x') + \alpha_1 \min\!\left(2,\;\max\!\left(0, \frac{H(x') - \tau_{\text{ent},1.5}}{\tau_{\text{ent},1.5}}\right)\right) + \alpha_2 \min\!\left(2,\;\max\!\left(0, \frac{s_{\text{OOD}}(x') - \tau_{\text{ood},2.0}}{\tau_{\text{ood},2.0}}\right)\right)$$
   - *Bug 3 (Lỗ hổng phình độ dài vượt cửa sổ `256+128`, dòng 291–297):* Ngoài `token_retention_rate >= 0.70`, thêm ràng buộc cứng `len_tokens(mut) <= min(360, 1.5 * len_tokens(orig) + 40)` để không đẩy nội dung phishing khỏi cửa sổ chú ý, kèm kiểm tra thủ công mù (blind check `n = 30` mẫu thành công) xác nhận còn giữ nguyên ý định lừa đảo.
3. **Tách biến thí nghiệm (không đổi cùng lúc mục tiêu và bộ tìm kiếm):**
   - **Chạy chính (bắt buộc):** Thêm **Attack 3** nhắm thẳng `DualRobustGate` bằng **đúng bộ tìm kiếm cũ, cùng `48` queries/email, cùng `300` cụm gốc** như Attack 1–2, đánh giá ở cả `@0.5` lẫn ngưỡng khóa `CP95`.
   - **Ablation bộ tìm kiếm (tùy chọn `0 CU`, tách riêng):** So bộ tìm kiếm cũ vs `ShinkaEvolve` 3 cơ chế trên **cùng Attack 3**; thay lọc C1 cosine `> 0.95` (đốt query ẩn) bằng tiền lọc char 4-gram TF-IDF (`0` query) trước khi gọi C1.

### 2.4. Vá `B1` (C5 Gate-Evasion End-to-End, A100 — Ưu Tiên #1)

Kiểm chứng trực tiếp trên `c5_gate_evasion_samples.parquet` hiện tại cho thấy:
- `75` (Attack 1) + `57` (Attack 2) = `132` lượt **trùng nhau `51` cụm** (chỉ có `81` cụm duy nhất).
- Dưới `DualRobustGate` (`tau_ent1.5 = 0.086158 | tau_ood2.0 = 0.028950`): Attack 1 có `25` S1-FN mở gate (`50` đóng) **và `88` S1-TP mở gate**; Attack 2 có `39` S1-FN mở gate (`18` đóng) **và `9` S1-TP mở gate**.

**Giao thức `B1` đã vá:**
1. Chạy Stage-2 `Qwen3.5-9B` Hardened Prompt + Platt + ngưỡng khóa trên **TẤT CẢ các dòng có Gate mở ($g = 1$)** cho **cả 3 cuộc tấn công (Attack 1, Attack 2, Attack 3)** — gồm cả S1-FN lẫn S1-TP — để đo đủ:
   $$d_C = (1-g)d_1 + g d_R, \qquad FN_C = FN_1 - N_{0\to 1} + N_{1\to 0}$$
2. Giữ tách riêng từng điều kiện tấn công (mẫu số độc lập `300` cụm/điều kiện, khóa theo `(cluster_group_id, condition, variant)`, tuyệt đối không cộng gộp trùng cụm).
3. Nhóm S1-FN & Gate đóng ($g = 0$) luôn tính là FN của cascade (không chạy cưỡng bức S2 để cộng vào recall thực). Timeout / refusal / JSON hỏng áp đúng fallback đã khóa, ghi riêng số lỗi và giữ trong mẫu số. Báo thêm tỷ lệ C3 Exact Grounding trên mẫu adversarial.

### 2.5. Vá `B2` (Cross-Family Stage-2, A100 — Ưu Tiên #2)

1. **Backbone:** **`Llama-3.1-8B-Instruct` (BF16)** — kiểm quyền tải HF + SHA checkpoint trên local trước khi thuê A100; nếu không có quyền thì bỏ hẳn claim cross-family (không đổi sang Qwen khác; không dùng `Gemma 4`).
2. **Kiểm soát điều kiện:** Cùng văn bản đầu vào, 6-shot, hướng dẫn cứng, quy tắc cắt ngắn & fallback; dùng chat template chuẩn Llama; chạy trên **đúng tập chuyển tiếp** (`val_c2_tune` + `test` + `unseen_8llm_ham`). Fit Platt `(a, b)` riêng cho Llama trên `val_c2_tune`.
3. **Đo đủ:** hiệu năng trên nhóm chuyển tiếp + toàn cascade (cùng chính sách khóa), C3 Exact Grounding + kiểm định xóa bằng chứng đối chứng với xóa đoạn ngẫu nhiên cùng độ dài/vị trí/loại token (không quy kết nhân quả mạnh hơn thiết kế đo).
4. **Giới hạn tuyên bố bắt buộc:** Vì `Qwen3.5-9B` dùng NF4 còn `Llama-3.1-8B-Instruct` dùng BF16, bài báo chỉ kết luận **tính khả chuyển của kiến trúc cascade sang Stage-2 khác họ**, không tách riêng thiên vị cùng họ khỏi precision nếu chưa chạy đối chứng cùng precision.

### 2.6. Vá `B3` (`TrackB_PreEnt_YearEmail_Ablation`, A100 — Ưu Tiên #3, ~5 phút)

1. **Vá bug code thật trước khi chạy** (`run_c1_2_1.py` dòng 309, 371, 378, 1433, 1791): tạo cột `text_pre_ent_url_dropped` (chỉ xóa `<URL>` khỏi `text_pre_ent`, giữ nguyên `<YEAR>/<EMAIL>`) để cấp cho cả **View 2** trong `DualViewEmailDataset` lẫn nhánh đánh giá `all_url_dropped` (`val_dev` và `test`), tránh làm ô nhiễm phép ablation bởi `text_url_dropped` cũ (đã gộp `<ENT>`).
2. Chạy tiến trình tách biệt thuần cho **Track B 3-class** (cùng split, seed, bước tối ưu, budget token; không ảnh hưởng `VOCAB_SIZE` của Track A và không dùng kết quả để sửa Track A).

### 2.7. `A3` (Multi-Metric Ranking Robustness — Phụ Lục Mô Tả, `0 CU`)

- Tính Kendall $\tau_b$ và Spearman $\rho$ (hạng trung bình khi hòa, thống nhất chiều `1 - FPR`) chỉ trên tập cấu hình **chung đủ dữ liệu, hợp lệ với điều kiện đánh giá** ($N \ge 10$ cấu hình C1 + C2; không trộn model đã thấy 8-LLM hay thiếu chỉ số). Chỉ dùng làm bảng phụ lục mô tả hiện tượng đảo thứ hạng sạch vs shift, không chọn mô hình theo test.

---

## 3. Lịch Chạy & Quy Tắc Dừng Trong Ngân Sách `<= 6 CU` (1 Phiên A100)

| Bước | Môi trường | Việc chạy | Điều kiện chuyển bước / dừng |
|---|---|---|---|
| **1. Local** | CPU / RTX 3050 Ti (`0 CU`) | Provenance audit + xuất đủ confusion matrix nguyên & 5 nhóm âm cho 1 chính sách khóa + vá `A1` (Attack 3) + vá code `B3` + kiểm quyền tải `Llama-3.1-8B-Instruct`. | Phải xanh toàn bộ kiểm tra giao cụm, confusion matrix và quyền tải HF trước khi bật A100. |
| **2. A100 — `B1`** | Colab A100 (`~1.0–1.5 CU`) | Nạp `Qwen3.5-9B` NF4 1 lần; đo thông lượng thực trên dev; chạy đầy đủ Stage-2 cho **mọi dòng Gate mở** của Attack 1, 2, 3 (đo $N_{0\to 1}$ & $N_{1\to 0}$) + lưu log fallback/latency từng dòng. Giải phóng VRAM. | Hoàn thành 100% trước khi mở bước 3. |
| **3. A100 — `B2`** | Colab A100 (`~1.5–2.0 CU`) | Nếu $CU_{\text{used}} + \hat r(\hat t_{B2} + \hat t_{\text{save}}) \le 6.0$: nạp `Llama-3.1-8B-Instruct` BF16, chấm tập chuyển tiếp `val/test/unseen` + C3 Grounding/Deletion control; refit Platt trên `val_c2_tune`. Giải phóng VRAM. | Vượt dự toán hoặc thiếu quyền HF -> dừng và bỏ claim cross-family. |
| **4. A100 — `B3`** | Colab A100 (`~0.5 CU`) | Nếu vẫn trong trần `<= 6.0 CU`: chạy `TrackB_PreEnt_YearEmail_Ablation` bản đã vá View 2 (~5 phút). **Chạy `colab stop` ngay**, xác nhận `0` VM. | Không đủ CU -> ghi rõ ablation chưa hoàn tất, tắt VM. |
| **5. Local** | CPU (`0 CU`) | Tổng hợp bảng cuối (TP/FP/TN/FN, 5 nhóm âm, paired cluster bootstrap CI, latency p95/p99 có/không XAI, `A3` phụ lục). | Chỉ công bố đúng phạm vi điều kiện đã đo thực tế. |

---

## 4. Yêu Cầu Chốt Vòng 4B Từ Reviewer #2

Trả lời ngắn gọn đúng 2 ý:
1. **Phán quyết từng bước (`Local Audit`, `A1`, `B1`, `B2`, `B3`, `A3`):** `GO` hay `BLOCKED`.
2. **Danh sách điểm chặn còn sót (nếu có):** chỉ nêu lỗi đủ sức làm sai kết luận hoặc vi phạm Zero-Leakage/thống kê trước khi nhóm bấm chạy.
