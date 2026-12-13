# PEER REVIEW PACKET — VÒNG 4D (ĐẶC TẢ KHÓA CUỐI — 100% GPU TRÊN COLAB A100, XỬ LÝ ĐỦ 6/6 ĐIỂM CHẶN VÒNG 4C)

> **CHỈ DẪN CHO REVIEWER #2 (KIỂM ĐỊNH CHỐT CUỐI VÒNG 4D):**
> Bản này vá triệt để **6/6 điểm chặn vòng 4C** và áp ràng buộc phần cứng mới của chủ máy: **TUYỆT ĐỐI KHÔNG DÙNG GPU MÁY LOCAL** (máy local chỉ chạy CPU nhẹ cho kiểm toán dữ liệu & xuất bảng; **100% tác vụ GPU gồm cả `A1`, `B1`, `B2`, `B3` chạy tuần tự trong 1 phiên Colab A100 duy nhất `<= 6 CU`**).
> Nhờ chuyển `A1` lên A100 ngay sau bước chốt cấu hình, **vòng lặp phụ thuộc giữa `A1` và bước chấm bù validation bị xóa bỏ hoàn toàn**.
> Đề nghị Reviewer #2 kiểm tra nhanh 6 điểm vá dưới đây và chốt **`GO` / `BLOCKED`** cho toàn tuyến `Phase 0 (Local CPU) -> Phase 1 (Colab A100: 1A..1F) -> Phase 2 (Local CPU)`.

---

## 1. Bảng Khóa 6 Điểm Vá (Đóng Trực Diện 6/6 Điểm Chặn Vòng 4C)

| Điểm chặn 4C | Cách vá khóa cứng ở Vòng 4D |
|---|---|
| **#1. Chọn chính sách trên `val_c2_thr` gây sai lệch hậu hiệu chuẩn** | **Chuyển 100% bước chọn Gate + Fusion vào trong `val_c2_dev`** bằng 5-fold Cluster-CV OOF + ngưỡng tạm nội bộ trong `val_c2_dev` + lọc `OOF esc <= 3.5%` + quy tắc phá hòa định trước. Đóng băng **duy nhất 1 hàm chấm điểm thắng cuộc** rồi mới dùng phần âm `val_c2_thr` đúng **1 lần duy nhất** để đặt ngưỡng cuối $\tau_{\text{sys}}$. Không đổi ứng viên sau khi xem `val_c2_thr`. |
| **#2. Phân biệt cận cấp cụm với FPR theo email** | Nêu tường minh: `Cluster-CP95` (tính `k` bằng tổng nhị thức chính xác $P[\mathrm{Bin}(n_c, 0.01) \le k] \le 0.05$ từ manifest thật) kiểm soát biến cố *"cụm âm có $\ge 1$ FP"*, khác đại lượng với FPR theo email. Trình bày cả `Cluster-CP95` lẫn `Row-CP95` là **quy tắc đặt ngưỡng bảo thủ** (không tuyên bố định lý i.i.d. sang tập test hay tập shift). Giữ tiêu chí thực nghiệm riêng trên `test` là **`FP <= 151`** trên đủ 5 nhóm âm (`6,968 + 5,748 + 2,110 + 182 + 155 = 15,163`). |
| **#3. `A1` đứng trước bước chốt ngưỡng của chính nó (+ 0% Local GPU)** | **Chuyển toàn bộ `A1` sang chạy trên Colab A100 (Bước 1C, ~1–2 phút)**, thực thi **SAU** khi Bước 1A đã chấm bù `100%` dòng mở Gate trên `val_c2_dev` & `val_c2_thr`, chọn xong chính sách trong `val_c2_dev`, niêm phong `locked_system_config.json` (có SHA-256 của mọi thành phần) và khóa $\tau_{\text{sys}}$ từ `val_c2_thr`. Tuyến chạy trở thành DAG tuyến tính 1 chiều, không có vòng lặp phụ thuộc. |
| **#4. Kiểm `missing_s2` bỏ lọt `NaN`/mất khóa & phạm vi `masked_8llm_zeroshot`** | (a) **Làm rõ phạm vi `masked_8llm_zeroshot` (`25,252`):** xác minh trên đĩa không có cache Stage-2 hay parquet từng dòng cho tập này — giữ `masked_8llm_zeroshot` thuần là **stress test của Stage-1 C1**, không đưa vào bảng C2 Cascade. (b) Với mọi tập C2 (`val_c2_dev`, `val_c2_thr`, `test`, `unseen_8llm_ham`, `C5`), lấy danh sách khóa mở Gate `(row_id, cluster_group_id)` làm bảng trái, **left-join 1:1** với log S2 gắn dấu phiên bản (`model_id`, `prompt_sha256`, `input_text_sha256`), phân loại trước mọi phép điền mặc định và khóa cứng: **`n_open == n_valid + n_fallback + n_missing` AND `n_missing == 0`**. |
| **#5. Định nghĩa $\tau_{\text{closed}}$ và kiểm lỗi fallback không vòng vo** | Khóa thống nhất hệ thống 1 điểm / 1 ngưỡng: **$\tau_{\text{closed}} = \tau_{\text{sys}}$** cho từng chính sách. Cả nhánh đóng gate (`g == 0`) lẫn nhánh fallback (`g == 1 & ~s2_valid`) đều lấy điểm gốc `p1(x)` ở ngưỡng $\tau_{\text{sys}}$. Kiểm chứng không vòng vo bằng cách tính độc lập `d_1_indep = (p1 > tau_sys)` từ file C1 gốc và `d_C_actual = (final_score > tau_sys)` từ vector điểm cuối, rồi assert `d_C_actual == d_1_indep` trên **cả hai nhóm `(g == 0)` và `(g == 1 & ~s2_valid)`**. Tách riêng mốc đối chiếu `Stage1_Only_C1` ở ngưỡng độc lập $\tau_{\text{C1}}$ của riêng C1. |
| **#6. Mẫu số C5 khi S2 sai trên thư gốc & khi không có biến thể hợp lệ** | (a) Trước khi đột biến, lưu cả `clean_c1_pred` lẫn `clean_cascade_pred` (chạy S2 cho mọi thư gốc có `g(orig) == 1` trong 300 cụm). Tách rạch ròi 2 chỉ số: **Recall E2E trên `300` cụm C1 phát hiện được** (ghi rõ điều kiện chọn theo C1) và **Cascade Flip ASR (`clean_cascade == 1 -> adv_cascade == 0`)** trên đúng tập con `n_clean_cascade_detected <= 300` (không gộp lỗi sẵn có thành ca lật). (b) Nếu toàn bộ `48` truy vấn của 1 cụm không tạo được biến thể hợp lệ, **giữ nguyên ID cụm**, gán `status = "no_valid_mutation"`, giữ `orig_text` làm đầu ra (không bỏ ID khỏi mẫu số `300` hay khi bootstrap), và báo rõ `n_no_valid_mut` cho từng điều kiện. |

---

## 2. Tuyến Thực Thi Tuyến Tính Đã Khóa (0% GPU Local — 100% GPU Trên 1 Phiên Colab A100 `<= 6 CU`)

### Phase 0 — Local CPU Only (`0` Local GPU, `0 CU`, ~2 phút)
1. **Kiểm toán nguồn gốc (Provenance Audit):** kiểm giao bằng `0` (`cluster_group_id`, `orig_id`, SHA-256 văn bản trước/sau canonicalization) giữa `train`, `val_dev`, `val_cal_c1`, `val_c2_tune`, `test`, `unseen_8llm_ham`, 6 cụm few-shot; kiểm chứng 16 biến tabular phụ thuộc thuần `text_canonical` (scaler từ `train`).
2. **Tạo và khóa manifest chia cụm (`val_c2_split_manifest.json`, SHA-256):** tách cứng `val_c2_tune` (`4,211` cụm / `6,818` dòng) theo `cluster_group_id` (seed `42`, phân tầng theo `(label, sub_corpus)`) thành `val_c2_dev` (~`2,105` cụm) và `val_c2_thr` (~`2,106` cụm, `0%` giao cụm).
3. **Fit `G4` sơ bộ trong `val_c2_dev` (CPU) & lập hàng đợi chấm bù validation:**
   - Chạy 5-fold Cluster-CV nội bộ trong `val_c2_dev` để lấy OOF `G4` scores (`val_c2_dev`) và fit `G4` cuối trên `val_c2_dev`; khóa ngưỡng Gate cố định từ phân vị `val_c2_dev` ($\tau_{\text{ood},1\%}$, $\tau_{\text{ood},2\%}$, $\tau_{\text{ent},1.5\%}$, quy tắc `>=`).
   - Lập danh sách hợp tất cả dòng mở Gate của **cả 2 ứng viên cổng (`OODGate_1pct ∪ DualRobustGate`)** trên `val_c2_dev` và `val_c2_thr` **trước khi biết ứng viên nào thắng**; left-join với cache S2 hiện có (xác minh khớp `model_id`, `prompt_sha256`, `input_text_sha256`) để xuất `backfill_queue_val.parquet`.
4. **Chuẩn bị cho `B2` & `B3` (CPU):** kiểm quyền tải HF + revision SHA của `meta-llama/Llama-3.1-8B-Instruct`; vá bug View 2 / `text_pre_ent_url_dropped` trong `run_c1_2_1.py` (dòng 309, 371, 378, 1433, 1791) và chạy kiểm chứng khác biệt sau token hóa trên 10 mẫu ngay ở CPU.

---

### Phase 1 — 1 Phiên Google Colab Pro A100 Duy Nhất (`~3.0–4.0 CU`, trần cứng `6.0 CU`)

Mọi bước dùng GPU (`Qwen3.5-9B`, `C1 XLM-R` cho `A1`, `Llama-3.1-8B-Instruct`, `Track B` cho `B3`) đều chạy hoàn toàn trên A100. Trước mỗi bước lớn, đo tốc độ thực $\hat r_{\text{CU/h}}$ và chỉ chạy tiếp nếu $CU_{\text{used}} + \hat r_{\text{CU/h}}(\hat t_{\text{next}} + \hat t_{\text{save}}) \le 6.0$.

- **Bước 1A — `Qwen3.5-9B` NF4: Chấm bù Validation + Chọn & Niêm Phong Hệ Thống Chính (`~1–2 phút`):**
  1. Nạp `Qwen3.5-9B` NF4 1 lần; chấm toàn bộ `backfill_queue_val.parquet` -> xác nhận `n_missing == 0` cho hợp các cổng ứng viên trên cả `val_c2_dev` và `val_c2_thr`.
  2. **Chọn chính sách chính thuần trong `val_c2_dev` (0 đụng `val_c2_thr` hay `test`):** trên dự đoán 5-fold OOF của `val_c2_dev` (fit OOF Platt & OOF Convex $\alpha$ bên trong từng fold; ngưỡng tạm `Cluster-CP95` bên trong `val_c2_dev`), lọc 4 ứng viên `{OODGate_1pct, DualRobustGate} × {PlattReplace, PlattConvexFusion}` theo điều kiện `OOF esc <= 3.5%`. Chọn ứng viên có `val_c2_dev OOF Macro-F1` cao nhất; quy tắc phá hòa định trước (nếu chênh `< 0.001`): ưu tiên tỷ lệ chuyển tiếp thấp hơn -> nếu cùng cổng: `PlattReplace > PlattConvexFusion` -> nếu vẫn hòa: `OODGate_1pct > DualRobustGate`. Nếu không có ứng viên đạt `<= 3.5%`, dừng và báo không có phương án đạt yêu cầu.
  3. Fit final `Platt (a, b)` (và $\alpha$ nếu thắng là `Convex`) trên các dòng `g == 1 & s2_valid` của `val_c2_dev`, đóng băng toàn bộ hàm điểm vào `locked_system_config.json` (lưu đủ SHA-256 của C1, G4, ngưỡng Gate, prompt, checkpoint, Platt, fusion, fallback).
  4. **Đặt ngưỡng cuối 1 lần duy nhất trên `val_c2_thr`:** chạy hàm điểm đã khóa trên `val_c2_thr` (`n_missing == 0`) để khóa $\tau_{\text{sys}}$ (`Cluster-CP95` chính & `Row-CP95` phụ, tính `k` chính xác từ số cụm/dòng thật của manifest, dấu `>`, log `n_boundary_ties`) và khóa riêng $\tau_{\text{C1}}$ cho `Stage1_Only_C1` bằng đúng cùng quy tắc. Xuất `locked_threshold_manifest.json`.

- **Bước 1B — `Qwen3.5-9B` NF4: Chấm bù `test` & `unseen_8llm_ham` (`~2–4 phút`):**
  - Left-join toàn bộ dòng `g == 1` của chính sách chính (và cổng đối chứng phụ nếu đưa vào bảng so sánh) trên `test` (`18,575`) và `unseen_8llm_ham` (`11,202`) -> chấm bổ sung toàn bộ dòng `missing` -> assert `n_open == n_valid + n_fallback` (`n_missing == 0`) trên cả `test` và `unseen_8llm_ham`.
  - *(Chấm bù test/unseen tuyệt đối không thay đổi bất kỳ tham số hay ngưỡng nào đã niêm phong ở Bước 1A.)*

- **Bước 1C — `A1` C5 Adaptive Gate-Evasion trên Colab A100 (`~1–2 phút`, `0` Local GPU):**
  - Rút `300` cụm phishing duy nhất từ `test` thỏa `clean_c1_pred = I[p1(orig) > tau_sys] == 1` (phân tầng theo `sub_corpus`, báo rõ quy mô tập nguồn); chạy `Qwen3.5-9B` trên các thư gốc mở Gate (`g(orig) == 1`) để ghi nhận cả `clean_cascade_pred` trước khi đột biến.
  - Chạy lại đồng bộ **cả 3 điều kiện (`Attack 1: C1+Entropy`, `Attack 2: C1+OOD`, `Attack 3: C1+Primary/DualRobust`)** bằng C1 XLM-R trên A100 dưới **cùng 1 giao thức**: `48` queries/email, `8` toán tử, **reset bandit theo từng email**, biên phạt chuẩn hóa theo ngưỡng, ràng buộc chung `token_retention >= 0.70` AND `len_tokens(mut) <= min(360, 1.5 * len_tokens(orig) + 40)`.
  - Nếu cụm nào không có biến thể hợp lệ sau `48` truy vấn: giữ ID, ghi `status = "no_valid_mutation"`, giữ `orig_text`, log `n_no_valid_mut`. Chọn đúng `1` kết quả cho mỗi `(cluster_group_id, condition)`.

- **Bước 1D — `B1` C5 End-to-End trên `Qwen3.5-9B` NF4 (`~2–4 phút`, model đang sẵn VRAM):**
  - Chấm `Qwen3.5-9B` cho **TẤT CẢ các dòng mở Gate (`g == 1`: cả `FN_open` lẫn `TP_open`)** ở cả 3 điều kiện từ Bước 1C; assert `n_open == n_valid + n_fallback` (`n_missing == 0`).
  - Tính đủ cho từng điều kiện riêng biệt (`300` cụm/điều kiện, không cộng gộp trùng cụm):
    - `FN_1` (tại $\tau_{\text{closed}} = \tau_{\text{sys}}$), `FN_closed` và cận trần recall $(300 - \text{FN}_{\text{closed}})/300$, `FN_open`, `TP_open`, $N_{0 \to 1}$, $N_{1 \to 0}$, `n_fallback`, `n_no_valid_mut`, $FN_C = FN_1 - N_{0\to 1} + N_{1\to 0}$.
    - Báo riêng **Cascade Flip ASR** trên đúng mẫu số `n_clean_cascade_detected <= 300`.
    - Kiểm chứng không vòng vo `d_C_actual == d_1_indep` trên cả `(g == 0)` và `(g == 1 & ~s2_valid)`; tách riêng mốc `Stage1_Only_C1` tại $\tau_{\text{C1}}$; đo C3 Exact Grounding trên mẫu adversarial.
  - Giải phóng sạch `Qwen3.5-9B` khỏi VRAM.

- **Bước 1E — `B2` Cross-Family `Llama-3.1-8B-Instruct` BF16 (`~12–15 phút`, có điều kiện HF & trần `6 CU`):**
  - Dùng **đúng Gate & ngưỡng Gate đã chọn thuần trên `val_c2_dev`** và **đúng phân hoạch `(val_c2_dev, val_c2_thr)`** của Qwen; chấm tất cả dòng `g == 1` trên `val_c2_dev`, `val_c2_thr`, `test`, `unseen_8llm_ham` (`n_missing == 0`).
  - Fit `Platt_Llama` (và `Convex` $\alpha_L$ nếu hệ thống thắng dùng Convex) **thuần trên `val_c2_dev`**, đóng băng, rồi đặt ngưỡng $\tau_{\text{Llama}}$ **1 lần duy nhất trên `val_c2_thr`** theo đúng cùng quy tắc (phép thử phụ: áp giữ nguyên ngưỡng số $\tau_{\text{Qwen}}$ lên điểm Platt của Llama).
  - Đo C3 Exact Grounding + đối chứng xóa đoạn ngẫu nhiên cùng độ dài/vị trí/loại token; ghi rõ giới hạn chênh precision/kiến trúc (Qwen NF4 vs Llama BF16).
  - Giải phóng sạch VRAM.

- **Bước 1F — `B3` `TrackB_PreEnt_YearEmail_Ablation` (`~5 phút`, có điều kiện trần `6 CU`):**
  - In lại log kiểm tra sau token hóa trên 10 mẫu (View 1, View 2, `all_url_dropped`) ngay trước epoch 1 xác nhận chỉ khác mã hóa `<YEAR>/<EMAIL>` vs `<ENT>`.
  - Train & eval độc lập thuần Track B 3-class -> **chạy `colab stop` ngay lập tức, xác nhận `0` VM chạy**.

---

### Phase 2 — Local CPU Only (`0` Local GPU, `0 CU`, ~2 phút)
- Tổng hợp bảng cuối từ toàn bộ log/parquet niêm phong: `TP/FP/TN/FN` nguyên, kiểm `FP <= 151`, bảng 5 nhóm âm tách riêng, `unseen_8llm_ham` (`n_missing == 0`), latency trung bình + p95/p99 tách **chỉ phân loại** và **kèm XAI**, paired stratified cluster bootstrap 95% CI (`B=1,000`, rút cùng ID cụm theo tầng cho cả 3 điều kiện C5, không ghi `p=0.0`, nêu rõ tính hậu nghiệm của vòng chạy 4D).
- Chạy `A3` (phụ lục mô tả Kendall $\tau_b$ / Spearman $\rho$, đảo chiều `1 - FPR` trên danh sách cấu hình hợp lệ chung định trước; bỏ hệ số nếu `< 10` cấu hình chung) + mẫu kiểm tra mù `n = 30` ca C5 bảo toàn ý định (báo rõ tỷ lệ ca không đạt).

---

## 3. Yêu Cầu Chốt Vòng 4D Từ Reviewer #2

Trả lời ngắn gọn đúng 2 ý:
1. **Phán quyết từng giai đoạn (`Phase 0 Local CPU`, `1A-1B Qwen Lock+Backfill`, `1C A1 on A100`, `1D B1 E2E`, `1E B2 Llama`, `1F B3 Track B`, `Phase 2 A3`):** `GO` hay `BLOCKED`.
2. **Còn điểm chặn nào nữa không?** Nếu sạch hoàn toàn, xác nhận duyệt chạy tuần tự từ Phase 0 -> Phase 1 (1 phiên Colab A100).
