# PEER REVIEW PACKET — ROUND 4D FINAL EXECUTED RESULTS & AUDIT REPORT

- **Dự án**: Hệ thống Phát hiện Phishing Đa tầng Chịu Bền Vững (`C1` Invariant Encoder + `C2` OOD-Gated LLM Cascade + `C3` Grounded XAI + `C5` Adaptive Evasion Defense) — Paper 1 Q1 Submission
- **Ngày hoàn tất & kiểm toán**: `2026-12-12`
- **Tuyên bố minh bạch Post-Hoc (Locked-Protocol Post-Hoc Disclosure)**: Toàn bộ quá trình tái phân chia `val_c2_tune` (`val_c2_dev` / `val_c2_thr`), hiệu chuẩn lại gate/Platt/ngưỡng và kiểm toán lại tập test trong Round 4D được thực hiện **sau khi tập test đã từng được quan sát ở Round 3**, và do đó được báo cáo tường minh là **kiểm toán hậu kiểm theo giao thức khóa (locked-protocol post-hoc audit)** — không trình bày như một lần mở hộp test lần đầu (blind prospective holdout).
- **Khóa phạm vi (Scope Freeze — đã thống nhất Round 4C/4D)**:
  - **Cắt khỏi Paper 1**: `A2` (Low-dim ES), `B4` (`VR-WhitenLoRA + PAFT`), `B5` (`C1 Observed-label J_Q / GCE`).
  - **`masked_8llm_zeroshot` (`25,252` dòng)**: Chỉ thuộc stress test Stage-1 `C1` (không có Stage-2 cache; loại khỏi mọi bảng `C2` Cascade).
- **Ràng buộc phần cứng & ngân sách tính toán**:
  - **Local GPU**: `0%` (`CUDA_VISIBLE_DEVICES=""` bắt buộc ở Phase 0, Phase 2 và mọi orchestrator cục bộ).
  - **Google Colab Compute Units (CU)**:
    - Phase 1 (`1A–1E`, `NVIDIA A100-SXM4-40GB`): `231.93 → 227.57 CU` = **`4.36 CU`**.
    - Phase 1F (`B3 Track B`, `Tesla T4`, `1.32 CU/hr` sau khi `L4` trả `Service Unavailable`): `227.57 → 226.71 CU` = **`0.86 CU`**.
    - **Tổng chi phí thực tế**: **`5.22 CU` ≤ trần `6.00 CU`**.
    - **Trạng thái VM sau hoàn tất**: `Active assignments: 0` (`No active sessions found on server`).

---

## Tóm tắt Điều hành (Executive Verdict — Không Tô Hồng)

| Hạng mục Round 4D | Trạng thái | Kết quả then chốt (Verified on Disk) | Đánh giá trung thực cho Paper 1 |
|---|:---:|---|---|
| **Phase 0**: Provenance & 50/50 Cluster-Disjoint Split | **PASS** | `val-test` overlap = `0`, `text_canonical` SHA-256 overlap = `0`, `tab16` min corr = `1.0`, baseline prompt SHA-256 parity = `True`. | Nền tảng sạch leakage, xác minh được bằng mã băm. |
| **Phase 1A–1B**: Locked Cascade (`Qwen3.5-9B`, `OODGate_1pct + PlattReplace`) | **COMPLETED (STRICT FP FAIL)** | Tại `Cluster-CP95` trên `val_c2_thr` (`τ_C1=0.0724`, `τ_sys=0.0808`): `C1` `FP=169`, `Qwen` `FP=184`, `Gemma-4` `FP=185` (đều **FAIL** ngưỡng cứng `FP ≤ 151` tức `FPR ≤ 1%`). | **Phát hiện âm tính quan trọng**: Fit Platt trên tập mở quá nhỏ (`n=33`) làm sập hệ số góc (`a=0.0297` Qwen, `0.0078` Gemma), khiến `p2_min(logit=-20)=0.4348 >> τ=0.0808` — Stage-2 **không thể hạ quyết định** dưới một ngưỡng dùng chung. |
| **Phase 1E (`B2`)**: Cross-Family Stage-2 (`google/gemma-4-12B-it` vs `Qwen/Qwen3.5-9B`, `nf4_4bit`) | **PASS** | Trên `149` mẫu mở hợp lệ chung (test): AUC `C1=0.6282` → `Gemma-4=0.7248` → `Qwen3.5=0.8210`. Trên `254` mẫu mở `unseen_8llm_ham`: FP thô `C1=93` → `Qwen=68` → `Gemma-4=24`. | **Ủng hộ mạnh khả năng phân biệt thô (raw discrimination)** của Stage-2 cross-family khi tách khỏi điểm nghẽn Platt `n=33`. |
| **Phase 1E (`C3`)**: Grounding & Deletion Control (`Gemma-4-12B-it`) | **PASS** | Exact span grounding **`98.93%`** (`370/374`), zero-hallucination emails **`97.52%`** (`157/161`). Deletion control (`100` cặp, `60` cụm): `|Δlogit|` cited/random = `2.8946 / 0.9736` (**`2.973×`**, `p=0.019`). | XAI faithfulness được kiểm chứng chặt ở mức raw logit (không bị nhiễu bởi nén xác suất Platt). |
| **Phase 1C–1D (`A1+B1`)**: C5 Adaptive Gate-Evasion E2E (`900` obs = `300` cụm × 3 đòn) | **COMPLETED (MIXED / CRITICAL FINDING)** | `no_valid_mutation=90/300` (`0` flip). Locked recall: `atk1=0.8667`, `atk2=0.8367`, `atk3=0.9000` (`atk3 > atk2` `+6.33 pp`, `p=0.001`). **Nhưng ở raw verdict (`logit>0`)**: `atk1` gây **`28/45 (62.2%)` flip sai sang benign** trên `TP_open` (kéo raw recall xuống `0.7700`), và Stage-2 cứu `0/5` ca `FN_open`. | Phát hiện lỗ hổng thật: corporate-mimicry đánh lừa được Stage-2 LLM ở raw logit; việc `N_1_to_0_flips_bad=0` ở hệ locked chỉ là hệ quả giả tạo của Platt slope collapse. **Phải viết thẳng vào Paper 1.** |
| **Phase 1F (`B3`)**: Track B `<YEAR>/<EMAIL>` vs `<ENT>` (Patched View-2) | **PASS** | Pre-train token audit `10/10` exact parity View 1 & View 2. `all_canonical` Macro-F1 `0.9072 → 0.9150` (**`+0.78 pp`**), `all_url_dropped` `0.9066 → 0.9129` (**`+0.63 pp`**), Valid→Phish FP giảm `38 → 28`, calibration NLL/Brier/ECE đều tốt hơn. | Ủng hộ giữ `<YEAR>/<EMAIL>` riêng trên dữ liệu đồng thời gian (Track B), trong khi giữ `<ENT>` gộp trên Track A để chặn shortcut thời gian 1998–2008 vs 2025–2026. |
| **Phase 2 (`Unseen` 3-Slice & `A3`)**: Lineage Audit & Ranking Appendix | **PASS** | `unseen_8llm_ham` 3 lát (`11,202` / `10,918` / `10,035`): FPR phẳng `3.57% / 3.55% / 3.51%`. `A3`: chỉ có `4 < 10` cấu hình so sánh trực tiếp → bỏ hệ số tương quan hạng theo đúng luật khóa. | Không có lạm phát FPR do trùng seed cluster; tuân thủ kỷ luật thống kê `A3`. |

---

## 1. Phase 0 — Kiểm toán Nguồn gốc Dữ liệu, Phân tách 50/50 Cluster-Disjoint & Backfill

Nguồn xác minh: [local_audit_round4d_verified.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase0_audit/local_audit_round4d_verified.json), [val_c2_split_manifest.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase0_audit/val_c2_split_manifest.json) (CPU-only, `10.17s`).

### 1.1 Kiểm toán rò rỉ & tính toàn vẹn
- **Kích thước các tập**: `val_c2_tune` = `6,818` dòng (`4,211` cụm sau khi loại 6 cụm few-shot cố định: `grp_14252`, `grp_3289`, `grp_39125`, `grp_56067`, `grp_56805`, `grp_6590`); `test` = `18,575` dòng (`12,614` cụm: `3,412` phish, `15,163` neg); `unseen_8llm_ham` = `11,202` dòng (`10,459` cụm, 100% ham).
- **Trùng lặp cụm & văn bản**:
  - `cluster_overlap(val, test) = 0`, `cluster_overlap(fewshot, any) = 0`.
  - `text_canonical` SHA-256 overlap giữa `(val, test)`, `(val, unseen)`, `(test, unseen)` đều = **`0`**.
  - `tab16` recompute vs cache: `min_corr = 1.0` trên toàn bộ 16 đặc trưng.
  - Baseline System Prompt parity (`old_runner` vs `v2_runner`): **`True`** (`len=924`, SHA-256 `8425bd2c6137a8d04e70111881905c7647682f8a94408036458780052371d2dc`).
- **Truy vết seed-cluster trên `unseen_8llm_ham` (`11,202` dòng)**:
  - Trùng cụm hạt giống (Enron/legacy seed) với `val_c2_dev`: `145` dòng; với `val_c2_thr`: `139` dòng (`192` cụm chung với `val`); với `test`: `883` dòng (`571` cụm).
  - Tập con `strict_val_disjoint`: `10,918` dòng; `strict_val_and_test_disjoint`: `10,035` dòng.

### 1.2 Phân tách khóa `val_c2_dev` vs `val_c2_thr` (50/50 Cluster-Disjoint, `seed=42`)
- **`val_c2_dev`** (fit G4 gate, chọn chính sách qua 5-fold OOF, fit Platt): `3,256` dòng / `2,105` cụm (`519` pos, `2,737` neg, `1,914` cụm neg, `38` lỗi C1).
- **`val_c2_thr`** (chỉ dùng duy nhất 1 lần để khóa ngưỡng `τ`): `3,562` dòng / `2,106` cụm (`590` pos, `2,972` neg, `1,916` cụm neg, `27` lỗi C1).
  - **Exact Binomial `Cluster-CP95` (`n = 1,916` cụm neg)**: `k = 11`, `P(Bin ≤ 11) = 0.031521`, `CP95_UB(11) = 0.009485 ≤ 0.01`, `CP95_UB(12) = 0.010128 > 0.01` (order-stat rank `1,905`).
  - **Exact Binomial `Row-CP95` (`n = 2,972` dòng neg)**: `k = 20`, `P(Bin ≤ 20) = 0.038505`, `CP95_UB(20) = 0.009764 ≤ 0.01`, `CP95_UB(21) = 0.010159 > 0.01` (order-stat rank `2,952`).
- **Hiệu năng G4 5-fold CV trên `val_c2_dev`**: `OOF Error ROC-AUC = 0.81411`, `PR-AUC = 0.15762`.
  - Ngưỡng gate khóa từ `val_c2_dev` (quy tắc `score >= tau`): `τ_ood1_dev = 0.076669`, `τ_ood2_dev = 0.049836`, `τ_ent15_dev = 0.086130`.

---

## 2. Phase 1A–1B & Phase 2 — Chọn Chính sách Khóa, Kết quả Test, Bootstrap & Chẩn đoán Sập Hệ số Góc Platt

Nguồn xác minh: [locked_system_config.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_a100_outputs/r4d_outputs/locked_system_config.json), [locked_threshold_manifest.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_a100_outputs/r4d_outputs/locked_threshold_manifest.json), [phase2_final_verified_report.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/phase2_final_verified_report.json).

### 2.1 Phủ Stage-2 & Chọn chính sách thuần `val_c2_dev` (5-fold OOF)
Sau khi backfill `54` mẫu `val` trên Colab A100, **cả 5/5 fold trên `val_c2_dev` đạt `n_missing = 0`, `n_fallback = 0`** (train open: `69/77/78/73/73`, val open: `8/22/17/17/21`; full dev winner open: `33/33` hợp lệ).

| Chính sách ứng viên (`val_c2_dev` 5-fold OOF) | `esc_rate` (≤ 3.5%) | OOF Macro-F1 | OOF FPR | OOF Recall | Kết quả chọn |
|---|---:|---:|---:|---:|:---:|
| **`OODGate_1pct + PlattReplace`** | `0.952%` | `0.97546` | `0.00877` | `0.96339` | **WINNER (Locked)** |
| `OODGate_1pct + PlattConvexFusion` | `0.952%` | `0.97549` | `0.00913` | `0.96532` | — (`FPR` cao hơn; tie-break/parsimony chọn Replace) |
| `DualRobustGate + PlattReplace` | `2.611%` | `0.97154` | `0.00585` | `0.93642` | — |
| `DualRobustGate + PlattConvexFusion` | `2.611%` | `0.97427` | `0.00877` | `0.95954` | — |

- **Khóa tham số trên `val_c2_dev` (`n_fit = 33`)**:
  - `Qwen/Qwen3.5-9B` (`nf4_4bit`): `platt_a = 0.029659`, `platt_b = 0.330712`.
  - `google/gemma-4-12B-it` (`nf4_4bit`): `platt_a = 0.007817`, `platt_b = 0.338754`.
- **Khóa ngưỡng trên `val_c2_thr` (`n_open = 17`, `16` valid, `1` fallback, `0` missing)**:
  - `Stage-1 C1 Only`: `τ_ClusterCP95 = 0.072410` (`Row-CP95 = 0.055184`).
  - `Qwen3.5-9B Cascade`: `τ_ClusterCP95 = τ_RowCP95 = 0.080839`.
  - `Gemma-4-12B-it Cascade`: `τ_ClusterCP95 = τ_RowCP95 = 0.080839`.
  - **Kiểm tra Fallback phi vòng tròn (Non-circular check trên `val_c2_thr`)**: `diff_closed = 0 / 3,545`, `diff_fallback = 0 / 1`.

### 2.2 Bảng Test Chính thức (Locked Protocol, `n = 18,575`, `n_ties_on_test = 0`)

| Hệ thống (Locked `val_c2_thr`) | `τ` | Open / FB | `TP` | `FP` | `TN` | `FN` | `FP ≤ 151` | FPR | Recall | URL-less Rec (`651`) | Macro-F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| `Stage-1 C1 Only` (Cluster-CP95) | `0.07241` | `0 / 0` | `3,358` | `169` | `14,994` | `54` | **FAIL** | `1.115%` | `0.98417` | `0.97389` (`634`) | `0.98024` | `0.99833` | `0.99093` |
| `Stage-1 C1 Only` (Row-CP95) | `0.05518` | `0 / 0` | `3,361` | `182` | `14,981` | `51` | **FAIL** | `1.200%` | `0.98505` | `0.97542` (`635`) | `0.97939` | `0.99833` | `0.99093` |
| **`Qwen3.5-9B` Locked** (Cluster-CP95) | `0.08084` | `163 / 13` | `3,363` | `184` | `14,979` | `49` | **FAIL** | `1.213%` | `0.98564` | `0.97849` (`637`) | `0.97940` | `0.99838` | `0.99115` |
| **`Gemma-4-12B` Locked** (Cluster-CP95) | `0.08084` | `163 / 2` | `3,363` | `185` | `14,978` | `49` | **FAIL** | `1.220%` | `0.98564` | `0.97849` (`637`) | `0.97931` | `0.99837` | `0.99099` |
| *Diagnostic Only*: `Qwen` Full-Dev Platt (`n=249`) | `0.08084` | `163 / 13` | `3,363` | `183` | `14,980` | `49` | **FAIL** | `1.207%` | `0.98564` | `0.97849` (`637`) | `0.97949` | `0.99838` | `0.99115` |
| *Historical Pre-4D Ref (NOT LOCKED)*: `C1@0.2311` | `0.23108` | `0 / 0` | `3,346` | `147` | `15,016` | `66` | PASS | `0.969%` | `0.98066` | `0.96928` (`631`) | `0.98106` | — | — |
| *Historical Pre-4D Ref (NOT LOCKED)*: `Qwen@0.1123` | `0.11230` | `217 / 13` | `3,354` | `140` | `15,023` | `58` | PASS | `0.923%` | `0.98300` | `0.97081` (`632`) | `0.98239` | — | — |

### 2.3 Phân rã 5 tầng âm tính (5-Way Negative Strata, `n_neg = 15,163`)

| Hệ thống (Cluster-CP95) | `human_mixed` (`6,968`) | `spam_mixed` (`5,748`) | `public_seeded` (`2,110`) | `private_manual` (`182`) | `modern_bec_2llm` (`155`) | Tổng FP |
|---|---:|---:|---:|---:|---:|---:|
| `Stage-1 C1 Only` | `74` (`1.062%`) | `15` (`0.261%`) | `43` (`2.038%`) | `29` (`15.934%`) | `8` (`5.161%`) | `169` |
| `Qwen3.5-9B` Locked | `78` (`1.119%`) | `16` (`0.278%`) | `53` (`2.512%`) | `29` (`15.934%`) | `8` (`5.161%`) | `184` |
| `Gemma-4-12B` Locked | `79` (`1.134%`) | `16` (`0.278%`) | `53` (`2.512%`) | `29` (`15.934%`) | `8` (`5.161%`) | `185` |

### 2.4 Paired Stratified Cluster Bootstrap (`B = 1,000`, tập test khóa)

| Cặp so sánh (Cluster-CP95) | `Δ Recall` (95% CI, `p`) | `Δ FPR` (95% CI, `p`) | `Δ Macro-F1` (95% CI, `p`) |
|---|---|---|---|
| `Qwen Locked − C1 Locked` | `+0.00150` (`[0.00000, +0.00361]`, `p=0.1029`) | `+0.00098` (`[+0.00041, +0.00157]`, **`p=0.0010`**) | `-0.00083` (`[-0.00172, +0.00010]`, `p=0.0789`) |
| `Gemma-4 Locked − C1 Locked` | `+0.00150` (`[0.00000, +0.00361]`, `p=0.1029`) | `+0.00105` (`[+0.00053, +0.00162]`, **`p=0.0010`**) | `-0.00092` (`[-0.00179, -0.00002]`, **`p=0.0450`**) |
| `Gemma-4 Locked − Qwen Locked` | `0.00000` (`[0.0, 0.0]`, `p=1.0000`) | `+0.00007` (`[0.0, +0.00020]`, `p=0.4416`) | `-0.00009` (`[-0.00028, 0.0]`, `p=0.4765`) |

### 2.5 Kiểm toán 3 lát `unseen_8llm_ham` (Seed-Cluster Lineage Audit)

| Hệ thống (Cluster-CP95) | `all_11202` | `strict_val_disjoint` (`10,918`) | `strict_val_and_test_disjoint` (`10,035`) |
|---|---:|---:|---:|
| `Stage-1 C1 Only` | `371` (`3.312%`) | `358` (`3.279%`) | `325` (`3.239%`) |
| `Qwen3.5-9B` Locked | `400` (`3.571%`) | `388` (`3.554%`) | `352` (`3.508%`) |
| `Gemma-4-12B` Locked | `400` (`3.571%`) | `388` (`3.554%`) | `352` (`3.508%`) |

→ FPR hầu như bất biến (`Δ ≤ 0.06 pp`) khi loại hoàn toàn các dòng trùng seed cluster với `val` và `test`, loại trừ giả thuyết rò rỉ làm sai lệch `unseen_8llm_ham`.

### 2.6 Giải phẫu Nguyên nhân Gốc (Why Locked Cascade Failed `FP ≤ 151` — Methodological Finding)
1. **Giảm cỡ mẫu hiệu chuẩn 50% làm tụt ngưỡng cơ sở**: Khi tách `val_c2_tune` còn nửa (`1,916` cụm neg trên `val_c2_thr`), phân vị bảo thủ rơi xuống `τ_C1 = 0.0724` (so với `0.2311` trên toàn bộ `val_cal_c1` ở lịch sử), làm ngay cả `Stage-1 C1 Only` tăng từ `147 → 169` FP (`+22` FP, `FPR = 1.115% > 1%`).
2. **Sập hệ số góc Platt khi fit trên `n = 33` mẫu mở (`Small-Sample Platt Compression`)**:
   - Với `Qwen` (`a = 0.0297, b = 0.3307`), ngay cả khi LLM khẳng định cực mạnh là benign (`logit_diff = -20`), xác suất sau Platt vẫn là `σ(0.0297 × (-20) + 0.3307) = 0.4348 >> τ_sys = 0.0808`.
   - Với `Gemma-4` (`a = 0.0078, b = 0.3388`), `p2(-20) = 0.5455 >> 0.0808`.
   - Hệ quả toán học: **bất kỳ mẫu nào lọt qua `OODGate_1pct` mà Stage-2 trả kết quả hợp lệ đều bị cưỡng bức dự đoán `pred = 1`**, khiến Stage-2 **không thể sửa một ca FP nào của C1** (`ΔFP = +15` với Qwen, `+16` với Gemma-4 so với C1-only), mà chỉ có thể cứu thêm `+5` TP (`FN: 54 → 49`).
3. **Kiểm chứng chẩn đoán hậu kiểm (`n = 249` mẫu mở hợp lệ trên toàn `val_c2_dev`)**: Khi nới mẫu fit Platt từ `33 → 249` (`106` pos / `143` neg), `a` tăng gần `5×` (`0.0297 → 0.1418`, `b = -0.1648`, `p2(-20) = 0.0474 < 0.0808`), nhưng trên test chỉ giảm `FP: 184 → 183` vì đa số `logit_diff` benign của LLM nằm vùng `[-10, -2]` tương ứng `p2 ∈ [0.17, 0.39] > 0.0808`.
4. **Hàm ý thiết kế cho Paper 1**: Một kiến trúc Cascade dùng chung duy nhất một ngưỡng cực thấp (`τ_sys ≈ 0.08`) giữa Stage-1 đã hiệu chuẩn sâu (phân bố cực trị gần 0/1) và Stage-2 LLM hậu hiệu chuẩn Platt trên tập mở nhỏ tạo ra **bất tương thích thang đo (scale mismatch)**. Phải tách ngưỡng vận hành `(τ_closed, τ_open)` hoặc có tập hiệu chuẩn Stage-2 đủ lớn để kiểm soát FPR độc lập trên nhánh mở.

---

## 3. Phase 1E (`B2` & `C3`) — Tổng quát hóa Cross-Family (`google/gemma-4-12B-it` vs `Qwen/Qwen3.5-9B`) & Tính trung thực XAI

Nguồn xác minh: [phase1_summary.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_a100_outputs/r4d_outputs/phase1_summary.json#L89-L156), [phase2_final_verified_report.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/phase2_final_verified_report.json#L398-L429).

- **Lý do chọn mô hình**: `meta-llama/Llama-3.1-8B-Instruct` yêu cầu duyệt quyền thủ công (HTTP 401 không có `HF_TOKEN`, đã ghi log ở Phase 0). Đã thay bằng họ mô hình hoàn toàn khác, mở công khai và hiện đại hơn: **`google/gemma-4-12B-it`** (cùng định lượng **`nf4_4bit`** như `Qwen/Qwen3.5-9B`, fix `add_special_tokens=False` chống lỗi double-BOS với `chat_template.jinja`).

### 3.1 So sánh Khả năng Phân biệt Thô của Stage-2 (Tách khỏi điểm nghẽn Platt `n=33`)

| Tập con đánh giá chung (Valid Open Rows) | `Stage-1 C1` | `Qwen/Qwen3.5-9B` (`nf4`) | `google/gemma-4-12B-it` (`nf4`) |
|---|---:|---:|---:|
| **Test Open chung (`n = 149`: `67` pos / `82` neg)** — ROC-AUC | `0.62823` | **`0.82099`** (`+0.193`) | **`0.72479`** (`+0.097`) |
| **Test Open chung (`n = 149`)** — Macro-F1 (`p1>0.5` / `logit>0`) | `0.54961` | **`0.73003`** (`+0.180`) | **`0.68394`** (`+0.134`) |
| **Test Open Fallback Rate (`n_open = 163`)** | — | `13 / 163` (`7.98%`) | **`2 / 163` (`1.23%`)** |
| **`unseen_8llm_ham` Open chung (`n = 254`, 100% ham)** — Raw FP (`p1>0.5` / `logit>0`) | `93` (`36.6%`) | `68` (`26.8%`) | **`24` (`9.4%`)** |

- **Kết luận `B2`**: Cả hai họ mô hình (Qwen và Gemma-4) đều vượt trội rõ rệt Stage-1 C1 ngay trên các ca khó nhất do OOD gate lọc ra (`+9.7` đến `+19.3` điểm AUC; `+13.4` đến `+18.0` điểm Macro-F1), với đánh đổi rõ ràng giữa hai họ: `Qwen3.5-9B` mạnh hơn ở phân tách tổng thể trên test open (`AUC 0.821` vs `0.725`), còn `Gemma-4-12B-it` tuân thủ JSON sạch hơn (`1.2%` vs `8.0%` fallback) và giảm mạnh báo động giả trên `unseen_8llm_ham` (`24` vs `68` FP thô).

### 3.2 C3 Grounding & Counterfactual Deletion Control trên `google/gemma-4-12B-it`
- **Exact Substring Grounding** (chặn span rỗng, chỉ có placeholder, hoặc copy >85% email; `161` test open hợp lệ):
  - **`370 / 374` spans khớp chính xác (`98.930%`)**.
  - **`157 / 161` email có 0 span ảo giác (`zero_halluc_email_rate = 97.516%`)**.
- **Counterfactual Deletion Control** (`100` cặp hợp lệ / `60` cụm duy nhất — xóa span được trích dẫn so với xóa đoạn ngẫu nhiên cùng độ dài):
  - **Trên raw `logit_diff` (không bị nén Platt)**:
    - `mean |Δlogit|_cited = 2.8946` vs `mean |Δlogit|_rand = 0.9736` → tỷ số **`2.973×`**.
    - Paired cluster bootstrap gain (`|Δ|_cited − |Δ|_rand`): **`+1.9210`**, 95% CI **`[+0.5427, +3.6259]`**, two-sided centered **`p = 0.019`**.
    - Raw verdict flip rate (`logit > 0`): `6.0%` (cited) vs `2.0%` (random).
  - **Trên xác suất Platt khóa (`a = 0.0078`)**: `mean |Δp|_cited = 0.00551` vs `mean |Δp|_rand = 0.00186` (tỷ số vẫn `2.96×`), nhưng `flip_rate = 0.0%` / `0.0%` do nén hệ số góc Platt.

---

## 4. Phase 1C–1D (`A1 + B1`) — C5 Tấn công Né Cổng Thích nghi End-to-End (`900` Quan sát)

Nguồn xác minh: [phase1_summary.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_a100_outputs/r4d_outputs/phase1_summary.json#L14-L88), [phase2_final_verified_report.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/phase2_final_verified_report.json#L594-L716), [c5_round4d_e2e_900_obs.parquet](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_a100_outputs/r4d_outputs/c5_round4d_e2e_900_obs.parquet), [c5_blind_semantic_audit_30.csv](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_a100_outputs/r4d_outputs/c5_blind_semantic_audit_30.csv).

- **Thiết lập**: Đánh giá trên `300` cụm phishing sạch (lấy từ `1,162` cụm / `3,356` dòng test được phát hiện bởi cả Stage-1 C1 và Locked Cascade: `300/300` clean detected), `151.7 emails/s` trên A100-40GB.
- **Tỷ lệ đột biến hợp lệ**: `210 / 300` (`70.0%`) đạt ràng buộc ngữ nghĩa; **`90 / 300` (`30.0%`) là `no_valid_mutation`** với **`0 / 90` flip sai (`n_flip_no_valid = 0`)** trên cả 3 điều kiện.

### 4.1 Bảng Kết quả E2E Locked (`Qwen3.5-9B`, `τ_sys = 0.08084`) vs Raw Verdict (`logit > 0`)

| Điều kiện tấn công (`300` cụm) | `n_open` (`FB`) | `FN_1` (`FN_closed`) | `FN_open` / `TP_open` | Locked `0→1` / `1→0` | Locked Cascade Recall (ASR) | Stage-1 Only Recall (`τ_C1`) | **Raw `logit>0`: `TP_open→Benign` (Raw Recall)** | Adv C3 Exact Grounding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`atk1_entropy`** (C1 + Entropy) | `46` (`0`) | `41` (`40`) | `1` / `45` | `1` / `0` | `0.86667` (`13.33%`) | `0.86333` | **`28 / 45` (`62.2%`) → `0.77000`** | `94.23%` (`98/104`) |
| **`atk2_ood`** (C1 + OOD) | `5` (`0`) | `52` (`49`) | `3` / `2` | `3` / `0` | `0.83667` (`16.33%`) | `0.82667` | `0 / 2` (`0.0%`) → `0.82667` | `100.0%` (`10/10`) |
| **`atk3_dual_robust`** (C1 + Ent ∪ OOD) | `2` (`0`) | `31` (`30`) | `1` / `1` | `1` / `0` | **`0.90000` (`10.00%`)** | `0.89667` | `0 / 1` (`0.0%`) → `0.89667` | `100.0%` (`3/3`) |

*(Trên tập con `210` cụm có đột biến hợp lệ, tỷ lệ lọt lưới thực tế lần lượt là `40/210 = 19.05%` [`atk1`], `49/210 = 23.33%` [`atk2`], và `30/210 = 14.29%` [`atk3`].)*

### 4.2 Stratified Paired Cluster Bootstrap (`B = 1,000`, resampling đồng bộ theo `cluster_group_id`)
- `atk2_ood − atk1_entropy`: **`-3.00 pp`** (`95% CI [-5.67, -0.67] pp`, **`p = 0.017`**) — đánh trực tiếp vào OOD gate hiệu quả hơn đánh vào Entropy gate.
- `atk3_dual_robust − atk1_entropy`: **`+3.33 pp`** (`95% CI [+0.67, +6.00] pp`, **`p = 0.021`**).
- `atk3_dual_robust − atk2_ood`: **`+6.33 pp`** (`95% CI [+3.67, +9.67] pp`, **`p = 0.001`**) — buộc kẻ tấn công tối ưu đồng thời cả hai trục (Entropy + OOD) làm tăng khó khăn đột biến và giảm ASR rõ rệt.

### 4.3 Phát hiện Cốt lõi & Kiểm toán Ngữ nghĩa Mù (`30` cặp)
- **Phát hiện lỗ hổng Stage-2 dưới corporate mimicry (bắt buộc báo cáo)**: Ở chế độ locked, `N_1_to_0_flips_bad = 0` và `N_0_to_1_rescues = 5/5` **KHÔNG** có nghĩa Stage-2 kháng tấn công hoàn hảo — mà là hệ quả toán học của Platt `p2_min = 0.4348 > 0.0808`. Khi soi thẳng `raw logit > 0`, trên `atk1_entropy` có tới **`28 / 45` (`62.2%`) mẫu `TP_open` bị Qwen3.5-9B đảo nhãn sai sang benign** dưới lớp vỏ giả mạo email công sở/bản tin, và Stage-2 cứu **`0 / 5`** mẫu `FN_open` trên cả 3 đòn. Đây là cảnh báo thực chất: **OOD/DualRobust giảm được tấn công ở tầng Stage-1/gate, nhưng bản thân Stage-2 LLM vẫn dễ bị đánh lừa bởi corporate-framing padding.**
- **Kiểm toán ngữ nghĩa mù ([c5_blind_semantic_audit_30.csv](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_a100_outputs/r4d_outputs/c5_blind_semantic_audit_30.csv))**: Xuất sẵn `30` cặp (`10` mỗi điều kiện) chưa gán nhãn người đánh giá ngoài; `token_retention` tối thiểu `0.900`, trung vị `1.000`, tỷ số độ dài token trung vị `1.476×`. *Ghi chú minh bạch*: có 2 mẫu gốc từ tập `pure_phishing` là spam word-salad (`grp_190210`, `grp_190758`) và 1 số chuỗi lặp toán tử `op_neutral_mid_pad` (vd. `grp_1114` ở `atk3`) gây chèn lồng đệm giữa đoạn — cần ghi rõ khi chấm human semantic preservation.

---

## 5. Phase 1F (`B3`) — Track B Ablation `<YEAR>/<EMAIL>` vs `<ENT>` (Patched View-2)

Nguồn xác minh: [c1_2_results_session_3b_track_b_pre_ent_only.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_b3_outputs/b3_out/c1_2_results_session_3b_track_b_pre_ent_only.json), [b3_colab_run.log](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_b3_outputs/b3_out/b3_colab_run.log), đối chiếu với baseline [c1_2_results_session_3_track_b_lolo_drift.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c1_outputs/c1_2_results_session_3_track_b_lolo_drift.json#L5-L270).

- **Sửa lỗi kỹ thuật trước khi chạy**: Đã vá `run_c1_2_1.py` (`derive_url_dropped_text` / `ensure_url_dropped_col`) để View 2 trong `DualViewEmailDataset`, validation `val_dev`/`val_cal`, và `all_url_dropped` dùng `text_pre_ent_url_dropped` (bảo toàn `<YEAR>` và `<EMAIL>`, không rò `<ENT>` từ `text_url_dropped`).
- **Kiểm tra trước Epoch 1**: `[ALL 8 C1.2.1 UNIT TESTS PASS]` và `[B3-PRETRAIN-TOKEN-CHECK PASS]` (`10/10` mẫu `exact_post_collapse_parity_v1_and_v2 = true`, `<URL>:250002`, `<ENT>:250003`, `<YEAR>:250004`, `<EMAIL>:250005`).
- **Khớp tuyệt đối thiết lập huấn luyện**: `train=13,792`, `val_dev=2,598`, `val_cal=2,373`, `test=3,345` (`471` template), `optimizer_steps_executed = 1,293`, `len_train_loader = 1,724`, `forward_passes_per_step = 2` (chạy sạch trên Colab `Tesla T4`, `0.86 CU`).

| Lát đánh giá Track B (`n`) | Chỉ số | `TrackB_3Class_Standard` (`<ENT>`) | `TrackB_PreEnt` (`<YEAR>/<EMAIL>`) | `Δ` (`PreEnt − Std`) |
|---|---|---:|---:|---:|
| `all_canonical` (`3,345`) | Macro-F1 / Acc | `0.9072` / `0.9094` | **`0.9150`** / **`0.9172`** | **`+0.0078`** / `+0.0078` |
| `all_canonical` (`3,345`) | NLL_cal / Brier_cal / ECE_cal | `0.2970` / `0.1466` / `0.0273` | **`0.2898`** / **`0.1410`** / **`0.0214`** | `-0.0072` / `-0.0056` / `-0.0059` |
| `all_canonical` (`3,345`) | F1 Valid / Phish / Spam | `0.9075` / `0.9428` / `0.8712` | `0.9176` / `0.9485` / `0.8790` | `+0.0101` / `+0.0057` / `+0.0078` |
| `all_url_dropped` (`3,345`) | Macro-F1 (URL-drop `Δ`) | `0.9066` (`-0.0006`) | **`0.9129`** (`-0.0021`) | **`+0.0063`** |
| `seed_only` (`471`) | Macro-F1 | `0.9154` | `0.9189` | `+0.0035` |
| `rephrased_only` (`2,874`) | Macro-F1 (Seed−Reph gap) | `0.9058` (`0.0096`) | **`0.9144`** (`0.0045`) | **`+0.0086`** |
| `fabricated_entity` (`1,437`) | Macro-F1 | `0.9072` | `0.9166` | `+0.0094` |
| `well_known_entity` (`1,437`) | Macro-F1 | `0.9045` | `0.9122` | `+0.0077` |
| `template_reliability` (`471`) | TSR / Conf@7 / TFS@7 | `0.9084` / `81.74%` / `3.82%` | `0.9160` / `82.59%` / `4.03%` | `+0.0076` / `+0.85 pp` / `+0.21 pp` |
| `attachment_reply_phish` (`98`) | Recall (`TP/98`) / F1 Phish | `0.9592` (`94/98`) / `0.9792` | `0.9490` (`93/98`) / `0.9738` | `-0.0102` (`-1` email) |

- **Ma trận nhầm lẫn 3×3 (`all_canonical`)**:
  - Standard: `[[1099, 38, 123], [17, 1104, 24], [46, 55, 839]]`
  - PreEnt: `[[1113, 28, 119], [15, 1105, 25], [38, 52, 850]]` → giảm trực tiếp `10` ca Valid nhầm Phish (`38 → 28`) và `11` ca Spam nhầm Valid/Phish.
- **Ranh giới tuyên bố**: Kết quả xác nhận giữ `<YEAR>/<EMAIL>` có lợi trên corpus đồng nhất thời gian (Track B PhishFuzzer, đơn seed), đồng thời củng cố quyết định giữ `<ENT>` gộp trên Track A để chặn shortcut năm `1998–2008` (Enron) vs `2025–2026`.

---

## 6. Hồ sơ Độ trễ (`classify-only` vs `with-XAI`) & Phụ lục `A3`

Nguồn xác minh: [phase2_final_verified_report.json](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round4d_phase2_final/phase2_final_verified_report.json#L717-L807).

### 6.1 Độ trễ End-to-End (`OODGate_1pct`, `esc = 0.878%`)
*(Lưu ý phần cứng không đồng nhất: Stage-1 mean `3.04 ms` [L4], Tier-1 XLM-R XAI mean `67.70 ms` [L4], Stage-2 đo theo batch trên `A100-40GB`.)*

| Hệ thống Stage-2 | Chế độ | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3.5-9B`** | `classify_only` (all emails) | `15.59` | `3.04` | `3.04` | `3.04` | `7,940.82` |
| **`Qwen/Qwen3.5-9B`** | `with_xai` (all emails) | `82.69` | `70.74` | `70.74` | `70.74` | `7,940.82` |
| **`Qwen/Qwen3.5-9B`** | `stage2_open_route_only` (`163` mẫu) | `1,429.64` | `1,350.50` | `1,842.62` | `3,582.04` | `7,937.78` |
| **`google/gemma-4-12B-it`** | `classify_only` (all emails) | `16.02` | `3.04` | `3.04` | `3.04` | `3,358.50` |
| **`google/gemma-4-12B-it`** | `with_xai` (all emails) | `83.13` | `70.74` | `70.74` | `70.74` | `3,358.50` |
| **`google/gemma-4-12B-it`** | `stage2_open_route_only` (`163` mẫu) | `1,479.26` | `1,348.37` | `2,594.36` | `3,355.46` | `3,355.46` |

*(Do `esc = 0.878% < 1.0%`, phân vị `p99` toàn hệ thống vẫn nằm trên đường nhanh Stage-1; độ trễ thực tế của nhánh Stage-2 được tách riêng rõ ràng ở hàng `stage2_open_route_only`.)*

### 6.2 Phụ lục `A3` — Bảng thô Cấu hình So sánh Trực tiếp
Số cấu hình hợp lệ cùng giao thức: **`n = 4 < 10`** (ngưỡng tối thiểu đã khóa trước). Theo đúng quy tắc Round 4D, **không tính Spearman/Kendall**, chỉ báo cáo bảng thô:

| Cấu hình (`Cluster-CP95`) | Macro-F1 | ROC-AUC | Recall | URL-less Rec | `1 − Unseen FPR` |
|---|---:|---:|---:|---:|---:|
| `R4D_C1_Only_ClusterCP95` | `0.98024` | `0.99833` | `0.98417` | `0.97389` | `0.96688` |
| `R4D_Qwen35_Locked_ClusterCP95` | `0.97940` | `0.99838` | `0.98564` | `0.97849` | `0.96429` |
| `R4D_Gemma4_Locked_ClusterCP95` | `0.97931` | `0.99837` | `0.98564` | `0.97849` | `0.96429` |
| `R4D_Qwen35_PostHocFullDevPlatt` | `0.97949` | `0.99838` | `0.98564` | `0.97849` | `0.96456` |

---

## 7. Sổ tay Tái lập & Mã băm SHA-256 (Artifact Provenance Ledger)

| Artifact | Vai trò | SHA-256 (on-disk bytes) | Ghi chú xác minh |
|---|---|---|---|
| `val_c2_split_manifest.json` | Khóa chia 50/50 `dev` vs `thr` | `f1db0492f4b713247f07030b83a96f6d86c4d34bc9288bd8b7f28c5ecb8618eb` | Internal content hash trước tự chèn khóa `manifest_sha256`: `272051df28f65d88b36b2cc2dccf9f1d3f6a685c14246bae8daefbf6616307ef` |
| `local_audit_round4d_verified.json` | Kiểm toán Phase 0 CPU | `52c17b89fd0f32767872b01264ddbb32435a38a7d0b67086a1cf3280a206edeb` | `gpu_used_local=false`, `10.17s` |
| `phase0_dev_gate_model.pkl` | G4 gate fit thuần `val_c2_dev` | `f0ddf5a8918eb8d99b667c2be40fa7508e05cccfb074ceb56c10c15f0385a8d2` | Khớp xuyên suốt Phase 0 → Phase 1 |
| `c1_track_a_best.pt` | Checkpoint Stage-1 C1 cố định | `93a8eb7deae93e10fef791d2feeaeaf5d09d886fe4ffd160b1fea7405c1520a1` | Xác minh sau ghép chunk trên Colab |
| `locked_system_config.json` | Khóa chính sách & Platt từ `val_c2_dev` | `d525bc181404df3aa69ad9ef6ed4b6b5bedf287013c5daf36e58447691f769e6` | 5/5 fold `n_missing=0` |
| `locked_threshold_manifest.json` | Khóa ngưỡng `Cluster-CP95` từ `val_c2_thr` | `ef7ebf96af4a7a452ad631ba7e5ab0c2a60e39610b8d78d23c1909e610f530f4` | Non-circular fallback `diff=0` |
| `phase1_summary.json` | Tổng hợp chạy Colab A100 (`1A–1E`) | `68b90af38a8852178d1525c73bee1d43257a407fbff846372be810bb83fa1190` | `4.36 CU` thực tế (bill delta) |
| `phase2_final_verified_report.json` | Báo cáo tổng hợp Phase 2 CPU | `b4afc142465e8c01926471925f3300885969319d1b712f77b7e0411aca2cfee3` | `gpu_used_local=false`, `1.76s` |
| `c1_2_results_session_3b_track_b_pre_ent_only.json` | Kết quả `B3` Track B PreEnt (T4) | `290aa93b0c972dbc90aa8e05f90ae302d072d9fbc1f465f4e471021aa365658a` | `0.86 CU`, `1,293` steps, token check `10/10` |

---

## 8. Ranh giới Tuyên bố Đề xuất cho Paper 1 & Yêu cầu Chốt cuối Reviewer #2

### 8.1 Tuyên bố ĐƯỢC ỦNG HỘ vs PHẢI RÚT LẠI / GIỚI HẠN
- **ĐƯỢC ỦNG HỘ (đưa vào Main Paper)**:
  1. `C1` Invariant Encoder đạt nền mạnh trên StrictPhish (`ROC-AUC 0.9983`, `URL-less Recall 97.4%`) và giữ vững URL-invariance; trên Track B đồng thời gian, tách `<YEAR>/<EMAIL>` tăng `+0.78 pp` Macro-F1 canonical và `+0.63 pp` URL-dropped trong khi giữ `|Δ_url_drop| = 0.21 pp`.
  2. OOD gating (`OODGate_1pct`, `<1%` escalation) định tuyến chính xác vùng khó nhất (`C1 AUC = 0.6282`), nơi cả 2 họ Stage-2 LLM khác nhau đều tăng mạnh năng lực phân biệt thô (`Qwen3.5-9B AUC = 0.8210`, `Gemma-4-12B-it AUC = 0.7248`; trên `unseen_8llm_ham` open, `Gemma-4` cắt FP thô từ `93 → 24`).
  3. `C3` Grounded XAI trên `Gemma-4-12B-it` đạt `98.93%` exact grounding (`97.52%` email 0 ảo giác) và bằng chứng nhân quả `2.97×` ở counterfactual deletion (`p = 0.019`).
  4. `C5` DualRobust gating (Entropy ∪ OOD) làm giảm ASR thích nghi so với tấn công vào từng cổng đơn (`-3.33 pp` vs Entropy, `p=0.021`; `-6.33 pp` vs OOD, `p=0.001`).
  5. **Đóng góp phương pháp luận từ kết quả âm tính (Negative/Diagnostic Findings)**: (a) chỉ ra bẫy **small-sample Platt slope collapse dưới ngưỡng dùng chung** (`n=33` → `p2_min = 0.435 >> τ = 0.081`), giải thích định lượng vì sao naive shared-threshold cascade làm tăng FP thay vì giảm FP khi tập hiệu chuẩn mở nhỏ; và (b) bóc trần lỗ hổng thật của Stage-2 LLM trước **corporate-mimicry padding** (`28/45 = 62.2%` benign flips ở raw logit trên `atk1_entropy`).
- **KHÔNG ĐƯỢC TUYÊN BỐ (phải rút bỏ hoàn toàn)**:
  1. Không tuyên bố Locked Round 4D Cascade thỏa ngưỡng `FPR ≤ 1%` (`FP ≤ 151`) trên test — cả C1 (`169`), Qwen (`184`) lẫn Gemma-4 (`185`) đều vượt `151`.
  2. Không tuyên bố Locked Cascade cải thiện có ý nghĩa thống kê Macro-F1 hoặc FPR so với Stage-1 C1 ở một ngưỡng dùng chung `τ_sys = 0.0808` (bootstrap cho `ΔFPR = +0.098 pp`, `p = 0.001`).
  3. Không tuyên bố Stage-2 LLM miễn nhiễm với tấn công C5 dựa trên `N_1_to_0_flips_bad = 0` của hệ locked.

### 8.2 Bốn câu hỏi Chốt cuối cho Reviewer #2 (Final Sign-Off)
1. **Tính đầy đủ & trung thực của bằng chứng**: Tất cả 6 hạng mục khóa trong Round 4D (`Phase 0`, `1A–1B`, `1C–1D`, `1E`, `1F/B3`, `Phase 2`) đã có bằng chứng đầy đủ và không che giấu điểm gãy chưa? Còn phép đo nào trong phạm vi Paper 1 bị thiếu hoặc mâu thuẫn nội tại không?
2. **Cách đóng khung kết quả âm tính (`FP = 184/185` & Platt slope collapse)**: Đóng khung bẫy `small-sample Platt + single shared threshold` và lỗ hổng `62.2%` corporate-mimicry ở raw logit thành **phát hiện phương pháp luận & phân tích giới hạn (Diagnostic / Failure-Mode Analysis)** — thay vì chạy thêm tuning trên tập test đã mở — đã đạt chuẩn chấp nhận của Reviewer Q1 hay cần bổ sung 1 thí nghiệm decoupled `(τ_closed, τ_open)` **thuần trên `val_c2_thr`** (chỉ chạy CPU local `0 CU` từ parquet đã lưu, tuyệt đối không mở thêm model)?
3. **Tính hợp lệ của `B2` (`google/gemma-4-12B-it`) và `B3` (`TrackB_PreEnt`)**: Việc thay `Llama-3.1-8B` bằng `google/gemma-4-12B-it` cùng chuẩn `nf4_4bit` + bằng chứng `C3` `2.97×` (`p=0.019`) và kết quả `B3` `+0.78 pp` Macro-F1 có đủ thuyết phục cho 2 nhánh bổ trợ này không?
4. **Hạng mục duy nhất còn thủ công (`c5_blind_semantic_audit_30.csv`)**: Sau khi chấm thủ công (human rater) `30` cặp của `c5_blind_semantic_audit_30.csv` và đưa tỷ lệ bảo toàn ngữ nghĩa thực tế vào mục C5, gói thực nghiệm Paper 1 đã đủ điều kiện **FREEZE EXPERIMENTS → WRITE MANUSCRIPT** chưa?
