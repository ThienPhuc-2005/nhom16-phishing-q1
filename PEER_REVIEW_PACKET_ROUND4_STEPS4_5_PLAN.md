# PEER REVIEW PACKET — VÒNG 4 (KIỂM ĐỊNH KẾ HOẠCH NÂNG CẤP STEPS 4–5 TRƯỚC KHI CHẠY LOCAL & COLAB A100)

> **CHỈ DẪN BẮT BUỘC CHO CHAT PHẢN BIỆN ĐỘC LẬP (REVIEWER #2):**
> Hãy đóng vai **Reviewer phản biện khó tính hạng Q1** (*Computers & Security* / *IEEE TIFS* / *ESWA*).
> - **KHÔNG khen xã giao, KHÔNG tóm tắt lại đề bài.**
> - Tập trung **bắt lỗi rò rỉ dữ liệu (data/cluster/split leakage), sai lệch thống kê, xung đột kiến trúc GPU/quantization, lỗi giả định thuật toán, rủi ro overfit, và scope creep**.
> - Với mỗi hạng mục (`A1..A3`, `B1..B5`), hãy phán quyết dứt khoát **`GO` / `FIX FIRST` / `CUT`** kèm lý do kỹ thuật và công thức/cách sửa cụ thể.
> - Cuối bài, trả về đúng **Khung đầu ra ở Mục 6** để nhóm chốt bản vá trước khi đốt GPU Colab A100.

---

## 1. Bối Cảnh Đề Tài & Ràng Buộc Khoa Học Bất Khả Xâm Phạm (V2.5.1)

- **Đề tài (Nhóm 16):** Hệ thống phát hiện email phishing & BEC không chứa URL / sinh bởi LLM hiện đại ở tốc độ production (`~3–41 ms/email`) kèm giải thích kiểm chứng nhân quả:
  `Sanitizer (C5) -> Stage-1 Dual-View Invariant XLM-RoBERTa + 16 Tabular (C1) -> OOD/DualRobust Uncertainty Gate + Platt/Monotonic Fusion (C2) -> 4-bit LLM Adjudicator + Grounded/Counterfactual XAI (C2+C3)`
- **5 luật cứng tuyệt đối (vi phạm 1 luật = REJECT):**
  1. **Zero Data Leakage:** Khóa chết `test` (`18,575` dòng, `12,614` clusters: `3,412` phish / `15,163` non-phish) và `val_cal_c1` (`11,971` dòng, `8,395` clusters). Mọi fine-tune chỉ dùng `train` (`74,646` dòng / `49,855` clusters; `train_balanced = 36,769`); mọi tune gate/threshold/fusion chỉ dùng `val_c2_tune` (`6,818` dòng sau khi tách 6 clusters cho 6-shot).
  2. **Cluster-Disjoint 100%:** Tách tuyệt đối theo `cluster_group_id`. Mọi kiểm định ý nghĩa dùng **Paired Cluster Bootstrap (`B=1,000`)**.
  3. **Zero Metadata Leakage tại inference:** Không bao giờ đưa `dataset`, `source`, `sub_corpus` vào model hay gate; chỉ dùng `text_canonical` (`<URL>`, `<ENT>`) + output đóng băng của C1.
  4. **Operating Point thực tế:** Phải đạt **strict `Test FPR <= 1.00%`** bằng ngưỡng đặt thuần trên `val` (không nhìn `test`), tách riêng **5 nhóm âm (5-way negative strata)** + tập `unseen_8llm_ham` (`11,202` email ham từ 8 LLM chưa từng gặp) + `masked_8llm_zeroshot` (`25,252` email).
  5. **Ngân sách tài nguyên thực tế:** Hiện còn **`231.93 CU`** Google Colab Pro (`0` VM đang chạy), muốn gom phần GPU vào **1 phiên A100 duy nhất (~45–60 phút, ~5–6 CU)** sau khi chốt phản biện này.

---

## 2. Hiện Trạng Thực Nghiệm ĐÃ CHẠY XONG & VERIFIED TRÊN ĐĨA (Baseline Cần Bảo Toàn / Vượt Qua)

### 2.1. C1 — Stage-1 Invariant Encoder (`SESSION_0..3`, đồng bộ đúng `3,447` steps)
| Mô hình | Test Macro-F1 (`18,575`) | ROC-AUC | Rec@ValFPR1% (FPR thực) | Naturally URL-less (`651`) | `unseen_8llm_ham` FPR@1% (`11,202`) | `masked_8llm_zeroshot` AUC / FPR@1% (`25,252`) |
|---|---:|---:|---:|---:|---:|---:|
| **M1 TextOnly CE** | `0.9821` | `0.9979` | `0.9766` (`0.74%`) | `0.9631` | `6.70%` | `0.7118` / `43.59%` |
| **M2b DualView AugOnly** | `0.9808` | `0.9965` | `0.9757` (`0.88%`) | `0.9647` | `3.45%` | `0.8868` / `9.28%` |
| **M3 Full C1 Invariant (Chốt)** (`3.04 ms`) | **`0.9812`** (`211` lỗi) | **`0.9983`** | **`0.9807`** (`0.97%`, `p=0.002` vs M2b) | **`0.9693`** | **`2.57%`** (`@0.5: 2.11%`) | **`0.9159` / `4.85%`** (`9.0×` ít FP vs M1) |
| *M3 TrackA WithWeak8LLM (CE + LS=0.05)* | `0.9797` | `0.9985` | `0.9654` (`0.67%`, **`-1.53%`**) | `0.9585` | `0.47%` *(đã thấy)* | `0.9994` / `0.64%` *(đã thấy)* |

- **Các kết quả C1 khác đã xong:** Track B 3-class Standard `Macro-F1 = 0.9072` (`Pub->Priv Zero-Shot` sụp `0.4470`); LOLO 8-LLM 7 họ TB **`0.9842`** (`0.9697–0.9899`); Synthetic BEC shift `0.7493 / 0.7835`; Temporal shift Legacy `1998–2008` -> `2025–2026` sụp `0.6961` (`FPR 33.1%–35.5%`).
- **Điểm khuyết duy nhất ở C1 so với `DE_XUAT_Q1.md`:** Chưa bật cờ `C12_RUN_PRE_ENT_ABL=1` để chạy `TrackB_PreEnt_YearEmail_Ablation` (`run_c1_2_1.py` dòng 1826–1834, mất ~5 phút).

### 2.2. C2 V2 + Patch 1 CPU Verified (`Qwen3.5-9B` 4-bit & `Nanbeige4.3-3B` bf16)
- **OOD-Aware Gate `G4`** (`val_c2_tune` 5-fold Cluster-CV, 0 metadata): ROC-AUC bắt lỗi C1 tăng `0.6797 -> 0.8437`, giảm rác Enron/Spam ở Top-3% từ `44.9% -> 22.9%`.
- **Platt 2-param (`a=0.1229, b=-0.5920`)** sửa dứt điểm sign-inversion bug (`w2 < 0` cũ) -> trọng số LLM đảo dương mạnh (`Convex: 38.9% S1 + 61.1% S2`).
- **Kết quả `@0.5` (`test 18,575`):**
  - `OODGate_1pct + PlattReplace` (`1.17%` esc, `19.84 ms`, `72.5×`): **`Macro-F1 = 0.9838`** (`181` lỗi, `-30`, **`p = 0.013`**), `private_manual 0.7727`, `unseen_8llm FP 236 -> 190`.
  - `DualRobust (Ent1.5 ∪ OOD2.0) + PlattConvexFusion` (`2.65%` esc, `41.22 ms`, `34.9×`): **`Macro-F1 = 0.9831`** (`189` lỗi, **`p = 0.003`**), `PR-AUC 0.9940`.
  - `DualRobust + PlattReplace`: **`private_manual = 0.8015`** (`+4.49%` vs Stage-1 `0.7566`).
- **Patch 1 (`patch1_strict_fpr1_conformal_and_shortcut_audit.json`, `0 CU`, ĐÃ XONG):**
  - **Vá cứng `Test FPR <= 1.00%` (CP95 trên `val_c2_tune`):** `OODGate_1pct + PlattReplace` đạt **`test FPR = 0.89% <= 1.00%`**, `Rec = 0.9830`, `URL-less = 0.9708`, **`Macro-F1 = 0.9828`** (`+0.36%` vs Stage-1 CP95, **`p = 0.000`**). Tại ngưỡng khóa `val_cal_c1` (`thr=0.2311`): `test FPR = 0.71%` (`-26.8%` FP vs Stage-1 `0.97%`), `192` lỗi vs `213`. `DualRobust + PlattReplace` CP95: **`test FPR = 0.73% <= 1.00%`**.
  - **Split Conformal Prediction ĐÃ KHÔI PHỤC:** Giải thích toán học vì sao $\alpha=0.025$ cũ sinh `set_size_2=0` (vì lỗi C1 chỉ `1.14%`). Tại `alpha=0.0075` (`row_exchangeable`): `test_row_cov = 99.20%`, `test_cluster_all_cov = 99.41%`, `set_size_2 = 0.732%` (`136` email), bắt `29.38%` lỗi C1, `100%` trùng `DualRobustGate`, **`F1 = 0.9823`**. Tại `alpha=0.005` (`cluster_max_conservative`): `row_cov = 99.12%`, `clu_cov = 99.34%`, `set_size_2 = 97`, `F1 = 0.9819`.
  - **NeuralBench-Style Shortcut Audit (từ `universal-brain` Table S2):** Trên `Full Test` gộp, **Source-Only Shortcut (đọc 0 chữ email!) đạt `AUC 0.9663 / F1 0.8452`**. Trên 3 tập Within-Source Balanced (`modern_bec_2llm`, `private_manual`, `public_seeded`), Source-Only sụp về **`AUC 0.5000`**, còn C1 Zero-Metadata đạt **`0.9877 / 0.8909 / 0.9975`**.

### 2.3. C3 XAI & C5 Adaptive Attacks ĐÃ XONG
- **C3 XAI:** Tier-1 `XLM-R` `24.45×` random (`67.7 ms`); Tier-2 `Qwen3.5-9B` Exact Grounding **`97.64%`**, Causal Gain **`+0.0810` (`p=0.0`)**, Flip `30.0% vs 11.33%`; `Nanbeige4.3-3B` `97.78%` / `p=0.0`.
- **C5 Gate-Evasion (`300` clusters, 48 queries/email):** Attack 1 (nhắm S1+Entropy) `75/300 (25.0%)` thoát S1; Attack 2 (nhắm S1+`G4_OOD`) `57/300 (19.0%)` thoát S1, `G4_OOD` đơn lẻ bị mimicry bypass `17.0%` -> **`DualRobustGate` cắt xuống `6.0%`**. *(Điểm khuyết chưa xong: `75+57=132` mẫu thoát S1 mới đo ở mức Gate Bypass, chưa chạy End-to-End qua Stage-2 LLM!)*
- **C5 Indirect Prompt Injection (`Qwen3.5-9B`, `300` clusters × 5 họ + `100` benign):** Hardened prompt kéo ASR **`36.00% -> 2.33%`** (`p=0.0`), Decoy Citation `39.33% -> 3.33%`, không tăng benign FPR (`12% -> 11%`).

---

## 3. Tóm Tắt 6 Bài Báo Tham Khảo Đã Đọc 100% (Nguồn Của Các Đề Xuất Nâng Cấp)

1. **`arXiv:2604.25907` ($J_Q$ Loss Continuum — GARL & PAFT, Google, 40p):** Tsallis $q$-log loss $\ell_q(\theta) = \frac{1-P_\theta^{1-q}}{1-q}$ nội suy RLVR ($q=0$) và SFT/MLE ($q=1$). Tại $q=0.75$ chống nhiễu nhãn 20% mạnh (`<1` pt tụt vs `6-7` pts của $q=1$), PAFT (Algorithm 2) huấn luyện không cần nhãn rationale, Table 5 cut-off masking gán $w_m=0$ cho trajectory cắt cụt, Cor. C.3 nhắc bắt buộc calibration hậu kiểm.
2. **`arXiv:2612.12461` (`VR_WhitenLoRA`, Wang & Ma, 22p):** Sửa bẫy truncated outlier-variance trên SwiGLU `down_proj` (`64%-75%` phương sai bị rank-$k$ FD bỏ sót) bằng 4 shared input streams/block (`~211 MiB` state FP32, `N_cal=384` pass ~12s, `t=1` anchor pass Sec 5), khôi phục diagonal residual $\rho_{<t}$ và gập associative right-whitening vào $A_{\text{eff}}$ (`O(r k d_in)`, `<=0.6%` step overhead, `<16 GiB` VRAM, **static merge = `0 ms` inference**).
3. **`facebookresearch/universal-brain` (`NeuralBench`, Meta FAIR, 59p):** Bỏ model EEG/fMRI; lấy 3 chuẩn kiểm định Q1: Shortcut Table (đã chạy), Multi-Metric Ranking Robustness (Sec B.7.3), trích dẫn Unseen Degradation Ranking Reversal (Sec B.4).
4. **`arXiv:2509.19349` (`ShinkaEvolve`, Sakana AI, ICLR 2026, 52p):** Lấy đủ 3 cơ chế tối ưu hiệu quả mẫu: Weighted Parent Sampling, Exp Relative-Gain UCB1, Embedding Cosine `> 0.95` Rejection Sampling. Bỏ AIME 7-call scaffold & MoE load-balance.
5. **`arXiv:2509.24372` (`Evolution Strategies at Scale`, ICML 2026, 29p):** Bỏ full-param 9B ES (cần `3M–64M` lượt sinh); chỉ lấy Algorithm 2 ES cho bài toán thấp chiều tối ưu C2 Gate/Fusion dưới hàm thưởng không khả vi.
6. **`arXiv:2612.11280` (`AutoSim`, Sakana AI, 59p):** Bỏ code/agent Julia PDE; chỉ trích dẫn 2 bài học (Static Persistence Trap App. F.2 + 13-Scientist Interviews Sec 4.4 cho C3 XAI).

---

## 4. Chi Tiết Bản Kế Hoạch Chạy Tiếp Cần Reviewer Kiểm Định (Steps 4–5)

### Giai đoạn A — Chạy Local CPU (`0 CU`, ~5 phút)

- **Hạng mục `A1` — Nâng cấp C5 Red-Team chuẩn `ShinkaEvolve` (3 cơ chế gốc):**
  - Hiện tại `run_c5_gate_evasion.py` chỉ dùng UCB1 đơn giản + Jaccard text.
  - Dự kiến nâng cấp: (1) Weighted Parent Sampling $w_i = \sigma(\lambda(F_i - \text{median})) / (1 + N_{\text{offspring}})$; (2) Exp Relative-Gain UCB1 $r_i^u = \exp(\max(r_i - \max(r_{\text{parent}}, r_{\text{init}}), 0)) - 1$; (3) Embedding Cosine `> 0.95` Rejection Sampling dùng chính embedding 256-d của C1.
  - **Mở rộng đang cân nhắc:** Bổ sung **Attack 3 (White-box adaptive nhắm thẳng vào `DualRobustGate = Ent1.5 ∪ OOD2.0`)**, không chỉ đánh `G4_OOD` đơn lẻ.

- **Hạng mục `A2` — Tối ưu thấp chiều C2 Gate/Fusion bằng `ES` (`2509.24372` Algorithm 2):**
  - Dự kiến dùng ES (`N=30`) tìm tham số ngưỡng + trọng số fusion (~10–20 biến) trên `val_c2_tune` dưới hàm mục tiêu bảo mật không khả vi:
    `R(theta) = MacroF1_val(theta) - lam1 * max(0, ValFPR_CP95(theta) - 0.01) - lam2 * MimicryBypass_val(theta)`
    đánh giá bằng nested 5-fold Cluster-CV trên `val_c2_tune` trước khi chấm 1 lần trên `test`.

- **Hạng mục `A3` — Multi-Metric Ranking Robustness Check (`universal-brain` Sec B.7.3):**
  - Tính Kendall's $\tau$ & Spearman's $\rho$ cho bảng xếp hạng các cấu hình C1/C2 trên 6 trục (`Macro-F1`, `PR-AUC`, `Rec@FPR<=1%`, `URL-less Rec`, `unseen_8llm FPR`, `private_manual F1`).

---

### Giai đoạn B — 1 Phiên Colab Pro A100 Duy Nhất (~45–60 phút, ~5–6 CU)

- **Hạng mục `B1` (Patch 2A) — C5 Gate-Evasion End-to-End:**
  - Lấy toàn bộ mẫu vượt Stage-1 (`132` mẫu cũ trong `c5_gate_evasion_samples.parquet` + mẫu mới nếu chạy `A1`) đẩy qua Stage-2 `Qwen3.5-9B` Hardened Prompt + Platt để đo **End-to-End Cascade Recall Recovery** trên cả nhóm bị Gate tóm lẫn nhóm lọt Gate.

- **Hạng mục `B2` (Patch 2B) — Đối chứng Stage-2 Cross-Family (phá nghi ngại cùng họ Qwen):**
  - Hiện mới có `Qwen3.5-9B` (9B) và `Nanbeige4.3-3B` (3B looped, thua rõ).
  - Dự kiến chạy thêm 1 model khác họ hoàn toàn: ưu tiên **`Gemma 4`** (nếu open/không bị gate chặn trên HF & refusal rate thấp trên 50 mẫu `val_c2_tune`), fallback **`Llama-3.1-8B-Instruct`** (dense 8B chuẩn) trên vùng xám `val_c2_tune` + `test` + `unseen_8llm_ham` + kiểm định C3 Exact Grounding.

- **Hạng mục `B3` (Patch 2C) — `TrackB_PreEnt_YearEmail_Ablation` (~5 phút):**
  - Chạy đúng block sẵn có tại `kaggle_notebook/c1_invariant_encoder/run_c1_2_1.py` dòng 1826–1834 (`C12_RUN_PRE_ENT_ABL=1`) so `<ENT>` gộp vs giữ `<YEAR>/<EMAIL>` trên Track B 3-class để đóng 100% nợ từ `DE_XUAT_Q1.md`.

- **Hạng mục `B4` (WOW #1A) — Rehearsal-Free Continual Stage-2: `VR-WhitenLoRA` (`2612.12461`) + `Grounding-Gated PAFT (J_Q, q=0.75)` (`2604.25907`):**
  - Ý tưởng cốt lõi: Cập nhật Stage-2 theo 2 đợt sóng phishing mà **không được lưu email thô cũ (GDPR/privacy-safe)** và **không cần nhãn giải thích từ người**:
    - **Anchor pass (`t=1`, ~12s, `N_cal=384` mẫu an toàn):** email ham doanh nghiệp + mẫu C3 grounding tốt + mẫu phòng thủ Prompt Injection (lấy tách cụm, 0% trùng `val`/`test`).
    - **Wave 1:** `train` Legacy + PhishFuzzer public.
    - **Wave 2:** `train` Modern BEC (`modern_bec_2llm`) + hard negatives (newsletter/Enron dễ báo nhầm).
    - **Loss Grounding-Gated PAFT (`q=0.75`, `M=4..8`):** Lấy mẫu $M$ JSON rationales từ model, gán $w_m = 0$ nếu JSON lỗi / cắt cụt / `evidence_spans` không phải exact substring của `text_canonical`; còn lại $w_m = p_\theta(y^* \mid x, z^{(m)})$ và cập nhật LoRA theo gradient làm dịu $(\bar{w}_M)^{1-q}/M^q$.
    - **Đối chứng cùng budget:** `Zero/6-Shot Base` vs `Standard Sequential LoRA (CE/PAFT)` vs **`VR-WhitenLoRA + Grounding-Gated PAFT (q=0.75)`** đo đủ 4 trục: (1) Wave 1 Backward Retention, (2) Wave 2 Forward Plasticity (`modern_bec` & `private_manual`), (3) C3 Exact Grounding & Counterfactual Faithfulness, (4) C5 Prompt-Injection ASR, và `0 ms` inference overhead sau static merge.

- **Hạng mục `B5` (WOW #1B) — Observed-label $J_Q$ ($q=0.75$, bỏ `LABEL_SMOOTHING=0.05`) trên C1 `WithWeak8LLM`:**
  - Chạy lại `M3_TrackA_WithWeak8LLM` đúng `3,447` optimizer steps, thay `CE + LS=0.05` bằng Tsallis $q$-log loss $J_Q$ (`q=0.75`, $M=1$, không label smoothing) + giữ Dual-View KL/Cos + hiệu chuẩn Temperature Scaling trên `val_cal_c1` (theo Cor. C.3).
  - Kiểm chứng: (i) có gỡ được mức tụt `-1.53% Rec@1%` (`0.9807 -> 0.9654`) khi trộn nhãn yếu 8-LLM không, và (ii) có xóa sàn xác suất `0.0129` cho Split Conformal không.

---

## 5. 8 Điểm Rủi Ro Cao Nhờ Reviewer "Đánh Phá" Thẳng Tay (Red-Team Questions)

1. **[Xung đột kiến trúc & Quantization ở `B4` — RẤT QUAN TRỌNG]:**
   - `Qwen3.5-9B` là kiến trúc lai **Gated DeltaNet** (chỉ 1 phần là full attention) và đang chạy **4-bit NF4**. Trong khi `VR-WhitenLoRA` (`2612.12461`) dùng 4 stream dense chuẩn (`q/k/v`, `o`, `gate/up`, `down`) và **merge tĩnh vào trọng số BF16/FP16** (trên A100 40GB/80GB, mô hình 8B BF16 tốn ~16 GB VRAM — hoàn toàn vừa `<16 GiB` overhead của paper!).
   - **Hỏi Reviewer:** Có nên bỏ ý định ép `VR-WhitenLoRA` lên `Qwen3.5-9B` 4-bit, mà dùng **cùng 1 backbone dense BF16** (ví dụ **`Llama-3.1-8B-Instruct`** hoặc **`Gemma 4` dense**) làm **CHUNG cho cả `B2` (Cross-Family 6-shot Baseline) lẫn `B4` (Continual `VR-WhitenLoRA + PAFT`)** để vừa sạch kiến trúc, vừa không mất isometry do NF4 dequant/requant, vừa tiết kiệm thời gian load model?
2. **[Bẫy tốc độ & suy biến gradient của online PAFT `M=4..8` ở `B4`]:**
   - Nếu sinh online `M=4..8` JSON rationales (~150 tokens/rollout) bằng HF `.generate()` trong từng bước train thì `1,000` email × `4` rollouts sẽ tốn ~40–60 phút chỉ riêng sampling! Ngoài ra, nếu cả $M$ rollouts của 1 email đều sai grounding (`w_m = 0`), $\bar{w}_M = 0$ sẽ làm nổ mẫu số hoặc chết gradient.
   - **Hỏi Reviewer:** Có nên chuyển `Grounding-Gated PAFT` sang dạng **offline/iterative batched rollout (2–3 rounds: generate batch nhanh bằng vLLM/batched-BF16 -> lọc grounding + tính teacher-forced $w_m$ -> cập nhật LoRA theo trọng số $J_Q$ với $\epsilon$-floor và clip)** thay vì online per-step? Công thức weight nào giữ đúng tính chất toán học của PAFT (`q=0.75`) mà ổn định trên tập train 1,000–2,000 mẫu?
3. **[Thiết kế Wave 1 -> Wave 2 & Anchor Set ở `B4` tránh leakage & tránh thí nghiệm "quá dễ"]:**
   - Trong `train` (`74,646` mẫu), `modern_bec_2llm` thực tế chỉ có cỡ ~1,300 mẫu (`qwen3-30b` + `deepseek-v4-flash` tổng corpus có 2,000 mẫu chia đều các split). Nếu Wave 2 chỉ có quá ít mẫu hoặc quá giống Wave 1, `Standard LoRA` có thể không bị quên đủ rõ để thấy lợi thế của `VR-WhitenLoRA`. Ngược lại, nếu dùng mẫu C5 Prompt Injection test làm Anchor thì **bị rò rỉ dữ liệu**!
   - **Hỏi Reviewer:** Nên thiết kế chính xác `Anchor (384)` / `Wave 1` / `Wave 2` (số mẫu, nguồn, số epoch, rank `r`, tập đánh giá retention/plasticity) thế nào để (a) 0% rò rỉ `val`/`test`/C5 templates, (b) phản ánh đúng drift thực tế và tạo đủ áp lực quên lên `Standard LoRA`?
4. **[Rủi ro Overfit & thiếu dữ liệu Stage-2 cho `A2` (Low-dim ES trên `val_c2_tune`)]:**
   - Trên `val_c2_tune` (`6,818` dòng), hiện mới chỉ có các dòng lọt vào tập union Gate (~`400–600` dòng) được chạy qua Stage-2 `Qwen3.5-9B` (các dòng ngoài union chưa có điểm Stage-2!). Đồng thời, hiện **chưa có tập mimicry attack riêng sinh từ `val_c2_tune`** (300 cụm C5 hiện tại rút từ `test`!).
   - **Hỏi Reviewer:** Nếu dùng `A2` (ES tối ưu `MimicryBypass` + `ValFPR`), có phải **BẮT BUỘC** sinh mimicry attack thuần trên `val_c2_tune` và chỉ tối ưu tham số trên không gian đã có Stage-2 score, hay **`A2` thực chất dễ overfit `val_c2_tune` và nên CẮT/HẠ bậc** để giữ `DualRobustGate + Platt` đơn giản, minh bạch?
5. **[Thiếu đối chứng sạch & xung đột thang đo loss ở `B5` (C1 `J_Q` trên `WithWeak8LLM`)]:**
   - Trong C1 `M3`, tổng loss là `L_cls + lambda_kl * L_jsd + lambda_cos * L_cos`. Khi thay `CE` bằng Tsallis $q$-log loss $\ell_q = (1 - p_y^{1-q})/(1-q)$ (có giá trị nằm trong `[0, 4]` khi `q=0.75`, khác hẳn `CE` có thể lên tới `10+`), tỷ lệ hiệu dụng với `lambda_kl` và `lambda_cos` sẽ thay đổi!
   - Ngoài ra, nếu chỉ chạy `J_Q` trên `WithWeak8LLM` mà không chạy thêm 1 run control **`StrictPhish + J_Q (q=0.75)`** (hoặc `WithWeak8LLM + CE không label smoothing`), reviewer có thể hỏi: *"cải thiện là nhờ $J_Q$ hay chỉ nhờ tắt `LABEL_SMOOTHING=0.05`?"*
   - **Hỏi Reviewer:** Cần thêm control run nào để cô lập sạch hiệu ứng `J_Q` vs tắt `LABEL_SMOOTHING`, và cần chuẩn hóa thang đo `L_jq` vs `lambda_kl` thế nào?
6. **[C5 Gate-Evasion (`A1` + `B1`): Thiếu Attack 3 nhắm trực tiếp `DualRobustGate`]:**
   - Hiện Attack 1 nhắm `S1+Entropy`, Attack 2 nhắm `S1+G4_OOD` -> `DualRobustGate` thắng đậm (`17% -> 6%`). Nhưng reviewer bảo mật Q1 chắc chắn sẽ hỏi: *"Chuyện gì xảy ra nếu kẻ tấn công biết bạn dùng `DualRobustGate` và tối ưu trực tiếp chống lại `DualRobustGate` (Attack 3)?"*
   - **Hỏi Reviewer:** Đánh giá kế hoạch bổ sung **Attack 3 (adaptive trực tiếp trên `DualRobustGate`)** bằng `ShinkaEvolve` 3 cơ chế (`A1`) + đẩy toàn bộ mẫu thoát S1 sang Stage-2 E2E (`B1`).
7. **[Chọn model cho `B2` (`Gemma 4` vs `Llama-3.1-8B-Instruct` vs `Qwen2.5-7B`)]:**
   - `Gemma 4` mới và xuất hiện trong Paper 1 (`2604.25907`), nhưng rủi ro gated/refusal trên email lừa đảo (nhạy cảm về nội dung lừa đảo/tiền bạc) hoặc VRAM nếu bản 12B BF16. `Llama-3.1-8B-Instruct` lại cực chuẩn trong `VR-WhitenLoRA` (`2612.12461`) và dễ so sánh cross-family với `Qwen3.5-9B`.
   - **Hỏi Reviewer:** Chọn model nào cho `B2` (và có gộp dùng chung cho `B4` không)?
8. **[Quản trị Scope Creep cho 1 bài báo Q1 hoàn chỉnh]:**
   - Bài hiện đã rất dày (C1–C5 đều đã có số liệu thật + kiểm định thống kê mạnh + Patch 1 đã vá `Test FPR <= 1%`, Conformal và Shortcut Audit).
   - **Hỏi Reviewer:** Nếu mục tiêu là **1 bài báo Q1 chặt chẽ, sắc nét, không bị loãng thành 2 bài ghép lại**, thì trong 8 hạng mục `{A1, A2, A3, B1, B2, B3, B4, B5}`: cái nào là **BẮT BUỘC CHẠY (Must-Have)**, cái nào là **NÊN GỘP / RÚT GỌN**, và cái nào nên **CẮT HẲN** sang paper sau?

---

## 6. Khung Đầu Ra Yêu Cầu Từ Chat Phản Biện

Nhờ Reviewer #2 trả lời ngắn gọn, thẳng thắn theo đúng 4 phần sau:

1. **Bảng phán quyết từng hạng mục (`A1..A3`, `B1..B5`):** `GO` / `FIX FIRST` / `CUT` + 1–2 dòng lý do kỹ thuật sắc nét.
2. **Danh sách lỗi chặn đường (`BLOCKING FIX-FIRST`):** Mọi lỗi rò rỉ dữ liệu, lỗi toán học/loss scaling, lỗi kiến trúc GPU/quantization, hoặc thiếu control baseline phải sửa trước khi viết code.
3. **Bản thiết kế đã tinh chỉnh cho 2 hạng mục cốt lõi (`B4 VR-WhitenLoRA + PAFT` và `B5 C1 J_Q`):** Backbone đề xuất, cấu trúc Wave 1/Wave 2/Anchor, công thức loss/sampling, và bảng đối chứng bắt buộc.
4. **Thứ tự chạy tối ưu trong ngân sách <= 6–8 CU trên Colab A100** (tách rõ phần bắt buộc cho bài báo Q1 này vs phần nên giữ lại cho bài sau).
