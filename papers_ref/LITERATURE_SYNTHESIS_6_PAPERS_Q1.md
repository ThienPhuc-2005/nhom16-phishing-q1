# Tổng Kết Nghiên Cứu 6 Bài Báo Tham Khảo & Lộ Trình Nâng Cấp Q1 (Nhóm 16 — Phishing Detection)

> **Ngày cập nhật:** `2026-12-12`
> **Phạm vi kiểm chứng:** Đã tải đủ **6/6 bài báo + repo gốc (`261` trang PDF)** về `papers_ref/`, trích xuất văn bản sạch (`.txt`), và **đọc trọn vẹn 100% nội dung từng bài** (không đọc lướt).
> **Liên kết tài liệu trung tâm:** [RESEARCH_HANDOFF_STATUS.md](../RESEARCH_HANDOFF_STATUS.md) | [HANDOFF_V2_5.md](../HANDOFF_V2_5.md) | [TEAM_HANDOFF_C2_C3.md](../TEAM_HANDOFF_C2_C3.md)
> **Ràng buộc Q1 V2.5.1 bất khả xâm phạm:** Mọi hạng mục áp dụng bên dưới bắt buộc giữ cứng **(1) Zero Data Leakage** (khóa chết `test` 18.575 dòng & `val_cal_c1` 11.971 dòng), **(2) Cluster-Disjoint + Paired Cluster Bootstrap (`B=1,000`)**, **(3) Zero Metadata Leakage tại inference** (chỉ dùng `text_canonical` + output đóng băng của C1), **(4) Operating point `Test FPR <= 1.00%` + 5-way negative strata + `unseen_8llm_ham` (11.202)**.

---

## 1. Kho Tài Liệu Đã Tải & Xác Minh Trên Đĩa (`papers_ref/`)

| # | Mã / Repo | Tiêu đề, Tác giả & Năm | Số trang | File gốc & bản text trên đĩa | Trạng thái đọc |
|---|---|---|---:|---|---|
| **1** | `arXiv:2604.25907` | *How Fast Should a Model Commit to Supervision? Training Reasoning Models on the $J_Q$ Loss Continuum* — Chu-Cheng Lin, Eugene Ie (Google, 12/2026) | `40` | `2604.25907.pdf` / `2604.25907.txt` (`2,975` dòng) | **100% đã đọc** |
| **2** | `arXiv:2509.24372` | *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning* — Xin Qiu, Yulu Gan, Conor F. Hayes et al. (Cognizant AI Lab, MIT, UCLA, UT Austin; ICML 2026) | `29` | `2509.24372.pdf` / `2509.24372.txt` (`2,646` dòng) | **100% đã đọc** |
| **3** | `facebookresearch/universal-brain` | *Universal Brain Model: a unified architecture to scale with human brain activity* — Hubert Banville, Stéphane d'Ascoli, Simon Dahan et al. (Meta FAIR) | `59` | `universal-brain/` + `universal_brain_paper.txt` (`6,962` dòng) | **100% đã đọc** |
| **4** | `arXiv:2612.12461` (`legend91019/VR_WhitenLoRA`) | *Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models* — YongShun Wang, Yong Ma (Xiamen Univ., RapidAI; 12/2026) | `22` | `2612.12461.pdf` / `2612.12461.txt` (`3,804` dòng) | **100% đã đọc** |
| **5** | `arXiv:2612.11280` (`SakanaAI/AutoSim`) | *Programmatic Discovery of Physical Dynamics* — Dennis G. Wilson, Robert Tjarko Lange, Aravinth Kulanthaivelu, Stefania Druga (Sakana AI, ISAE-Supaero; 12/2026) | `59` | `2612.11280.pdf` / `2612.11280.txt` (`4,769` dòng) | **100% đã đọc** |
| **6** | `arXiv:2509.19349` (`SakanaAI/ShinkaEvolve`) | *ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution* — Robert Tjarko Lange, Yuki Imajuku, Edoardo Cetin (Sakana AI; ICLR 2026) | `52` | `2509.19349.pdf` / `2509.19349.txt` (`6,412` dòng) | **100% đã đọc** |

---

## 2. Ma Trận Quyết Định Tổng Thể (Adopt / Reject / Citation)

| Bài báo | Quyết định | Cơ chế lấy vào bài Q1 | Thành phần gắn vào | Chi phí chạy | Trạng thái |
|---|---|---|---|---|---|
| **1. $J_Q$ Loss Continuum (`2604.25907`)** | **ADOPT (2 cơ chế cốt lõi + 1 đối chứng)** | (1A) **Grounding-Gated PAFT ($q=0.75$)** cho Stage-2 không cần nhãn giải thích; (1B) **Observed-label $J_Q$ ($q=0.75$, bỏ label smoothing)** cho C1 `WithWeak8LLM`; (1C) Đối chứng cross-family **`Gemma 4`** | **C2 + C3 (WOW #1)** & **C1** | Colab A100 (~2–3 CU trong batch chung) | Sẵn sàng chạy (Step 4–5) |
| **2. `VR_WhitenLoRA` (`2612.12461`)** | **ADOPT (ĐẢO CHIỀU SAU ĐỌC FULL — NỬA CÒN LẠI CỦA WOW #1)** | Rehearsal-free continual LoRA (`~211 MiB` state, `<=0.6%` overhead, `0 ms` inference) + `t=1` anchor pass bảo vệ nền + ghép trực tiếp với **Grounding-Gated PAFT ($q=0.75$)** thành Continual Stage-2 không cần lưu email cũ | **C2 + C3 + C5 (WOW #1)** | Colab A100 (~2 CU trong batch chung) | Sẵn sàng chạy (Step 5) |
| **3. `Universal Brain / NeuralBench`** | **REJECT model/weights; ADOPT 3 chuẩn kiểm định Q1** | (3A) **Bảng Shortcut / Metadata-Only Control** (Table S2); (3B) **Multi-Metric Ranking Robustness Check** (Sec B.7.3); (3C) Trích dẫn **Unseen Test-Time Degradation Ranking Reversal** (Sec B.4) & **Attentive Probe vs Mean-Pool** (Sec 3.1) | **C4 + C1 + C2 (WOW #2)** | **`0 CU` (CPU)** | **(3A) ĐÃ XONG & VERIFIED (Patch 1)**; (3B) chạy local 2 phút |
| **4. `ShinkaEvolve` (`2509.19349`)** | **ADOPT 3 cơ chế red-team chuẩn xác** | Nâng cấp C5 Evolutionary Gate-Evasion bằng đủ 3 cơ chế gốc: (4A) **Weighted Parent Sampling**; (4B) **Exp Relative-Gain UCB1**; (4C) **C1 Embedding Cosine > 0.95 Rejection Sampling** | **C5 Adaptive Red-Team (WOW #3)** | **`0 CU` (CPU/local)** | Sẵn sàng chạy (Local batch) |
| **5. `Evolution Strategies at Scale` (`2509.24372`)** | **REJECT full-param 9B ES; ADOPT low-dim ES cho C2 Gate/Fusion + Discussion** | Dùng Algorithm 2 ES tối ưu trực tiếp tham số thấp chiều của **C2 DualRobust Gate + Fusion** dưới hàm thưởng không khả vi (`Macro-F1 - lam1*max(0, ValFPR-1%) - lam2*MimicryBypass`) trên `val_c2_tune`; trích dẫn Sec 5–6 về tối ưu phần thưởng bảo mật không khả vi | **C2 Gate/Fusion + Discussion** | **`0 CU` (CPU/local)** | Sẵn sàng chạy (Local batch) |
| **6. `AutoSim` (`2612.11280`)** | **REJECT code/agent; CITE 2 bài học thiết kế** | (6A) **Single-Metric Static Persistence Trap** (App. F.2, Fig. 19–20) giải thích tại sao phải chấm đa trục + 5 nhóm âm; (6B) **Formative Interviews với 13 nhà khoa học** (Sec 4.4, Table 1 & 6: tách cơ chế khỏi khớp số liệu + truy vết về dòng gốc) củng cố thiết kế C3 | **Related Work / C3 Justification** | **`0 CU` (Writing)** | Ghi vào báo cáo cuối (Step 6) |

---

## 3. Phân Tích Kỹ Thuật Chuyên Sâu Từng Bài Báo

### Bài 1 — $J_Q$ Loss Continuum: GARL & PAFT (`arXiv:2604.25907`, Google, 40 trang)
- **Cơ chế toán học cốt lõi:**
  - Dùng hàm Tsallis $q$-logarithm để định nghĩa họ loss $J_Q$ với tham số cam kết $q \in [0, 1]$:
    $$\ell_q(\theta) = \frac{1 - P_\theta^{1-q}}{1 - q}$$
    nội suy liên tục giữa **RLVR** ($q=0$, cực khai thác: thoát cold-start chậm $\Omega(1/p_0)$ nhưng kháng nhiễu nhãn mạnh) và **Log-Marginal-Likelihood / SFT** ($q=1$, cực ước lượng mật độ: thoát cold-start nhanh $\Theta(\log(1/p_0))$ nhưng học thuộc lòng nhiễu nhãn — Prop. D.3).
  - **Prop. 2.2:** Mọi thành viên trong $J_Q$ chia sẻ **cùng một hướng gradient cho từng mẫu**, chỉ khác hệ số khuếch đại theo từng mẫu $P_\theta^{-q}$ (độc lập với learning rate).
  - **Thm. 2.1:** Nghiệm tối ưu có dạng phân phối escort $\theta_j^* \propto \alpha_j^{1/q}$; riêng **Corollary C.3** chỉ rõ $q < 1$ tạo ra phân phối sắc hơn (sharper), nên **bắt buộc dùng hiệu chuẩn hậu kiểm (Temperature / Platt scaling)** khi cần xác suất vận hành — khớp tuyệt đối pipeline C1/C2 của ta.
  - **Kết quả thực nghiệm đáng chú ý (Table 2, FinQA có 20% nhãn nhiễu):** $q=1$ (SFT/CE) tụt `6–7` điểm, trong khi **$q=0.75$ tụt `< 1` điểm**. Table 5 chỉ ra cơ chế **cut-off masking** (gán trọng số `0` cho các trajectory bị cắt cụt) giữ ổn định PAFT.
- **3 điểm áp dụng vào đề tài:**
  1. **Grounding-Gated PAFT ($q=0.75$, Algorithm 2) cho Stage-2 LLM (WOW #1 nửa A):**
     - Chỉ cần **nhãn nhị phân phishing $y^*$** (KHÔNG cần con người gán nhãn giải thích).
     - Với mỗi email khó trong `train`, lấy mẫu $M = 4\text{--}8$ chuỗi JSON suy luận $z^{(m)}$ (chứa `analysis`, `evidence_spans`, `verdict`).
     - **Đóng góp sáng tạo mới của Nhóm 16 (mở rộng Table 5 cut-off masking sang C3 XAI):** gán trọng số **`w_m = 0`** nếu JSON hỏng, bị cắt cụt, HOẶC **`evidence_spans` không khớp nguyên văn (exact substring) trong `text_canonical`**!
     - Với các trajectory hợp lệ và bám đúng bằng chứng, tính $w_m = p_\theta(y^* \mid x, z^{(m)})$ (teacher-forced verdict likelihood) và cập nhật LoRA theo gradient được làm dịu bởi $(\bar{w}_M)^{1-q} / M^q$.
     - **Lợi ích:** tự học đồng thời giảm over-flagging trên Enron/newsletter, tăng recall `private_manual`/BEC, VÀ ép xác suất hallucination `evidence_spans` về gần 0.
  2. **Observed-label $J_Q$ ($q=0.75, M=1$, Footnote 2 & Sec 6) cho C1 `WithWeak8LLM`:**
     - Thay `CE + LABEL_SMOOTHING=0.05` bằng $J_Q$ ($q=0.75$, không label smoothing) + hậu kiểm Temperature Scaling trên `val_cal_c1`.
     - Giải quyết trực diện 2 nút thắt cũ của C1: (i) gỡ mức tụt `-1.53% Rec@1%` khi train có nhãn yếu `WithWeak8LLM`, (ii) xóa sàn xác suất `0.0129` do `LABEL_SMOOTHING=0.05` gây ra cho Split Conformal Prediction.
  3. **Đối chứng Cross-Family `Gemma 4`:** Bài 1 đánh giá trực tiếp **`Qwen 3` + `Gemma 4`**; nếu checkpoint `Gemma 4` mở/không bị gate chặn trên HuggingFace trong phiên Colab, dùng `Gemma 4` (fallback `Llama-3.1-8B-Instruct` 4-bit) làm đối chứng cross-family cho Stage-2 ở Step 4 để triệt tiêu nghi ngại thiên vị cùng họ Qwen.

---

### Bài 2 — `VR-WhitenLoRA` (`arXiv:2612.12461` / `legend91019/VR_WhitenLoRA`, 22 trang)
- **Vì sao ĐẢO CHIỀU từ "tùy chọn" sang WOW #1 sau khi đọc full 22 trang:**
  - Trước khi đọc kỹ, ta tưởng `VR-WhitenLoRA` chỉ dùng cho 15-task NLP dài. Đọc trọn 22 trang cho thấy đây là mảnh ghép **giải đúng bài toán Continual Phishing Adaptation không được lưu trữ email nhạy cảm (rehearsal-free / GDPR-safe)**!
- **Cơ chế toán học & kỹ thuật cốt lõi:**
  - **Chẩn đoán bệnh quên thảm họa của LoRA chuẩn (`IncLoRA`):** Cập nhật LoRA đè lên các kênh kích hoạt ngoại lai khổng lồ (massive-activation outlier channels) trong tầng chiếu rộng SwiGLU `down_proj` ($d_{\text{in}} = 14,336$), làm Llama-3.1-8B sụp GSM8K từ `78.0% -> 26.6%`.
  - **Bẫy Truncated Outlier-Variance của Frequent-Directions (`FD`) thường (Fig. 2b, Table 12):** Nén ma trận hiệp phương sai bằng rank-$k$ FD bỏ sót **`64.0%–74.8%`** phương sai tọa độ của `down_proj` (`>73%` ngay cả khi không clip). Trong khi lưu hiệp phương sai đặc cần **`30.5 GiB`** (tràn VRAM).
  - **Giải pháp `VR-WhitenLoRA`:**
    1. Duy trì đúng **4 luồng input dùng chung / mỗi transformer block** (`q/k/v`, `o`, `gate/up`, `down`), thu thập chỉ qua **1 lượt forward no-grad (~12 giây trên `N_cal = 384` mẫu)**, dùng soft-clipping $3 m_\tau$ (Eq. 2). Tổng state FP32 chỉ **`211.2 MiB`** trên mô hình 8B (**nhỏ hơn `147.8×`**).
    2. **Khôi phục phần dư phương sai đường chéo** bị cắt cụt (Eq. 3): $\rho_{<t} = [\bar{v}_{<t} - \text{diag}(F^\top F)]_+$ với $\gamma_0 = 0.05\,\text{median}(\bar{v})$ và $c_{\text{ref}} = \text{median}(d)$.
    3. **Gập phép làm trắng phải (surrogate-isometric right-whitener) theo tính kết hợp trực tiếp vào ma trận LoRA $A$** (Eq. 4, Prop. 3.1):
       $$A_{\text{eff}} = \sqrt{c_{\text{ref}}}\,\bigl(\tilde{A} - (\tilde{A}\tilde{V})\operatorname{Diag}(\omega)\tilde{V}^\top\bigr)D^{-1/2}$$
       chỉ tốn $O(r k d_{\text{in}})$ FLOPs, **`<= 0.6%` overhead mỗi bước train**, peak VRAM `< 16 GiB`, và **merge tĩnh thành trọng số gốc = `0 ms` chi phí inference**.
    4. **Chi tiết cực giá trị ở Section 5 (dòng 1632):** chỉ cần **1 lượt anchor pass `t=1` (~12 giây trên 384 mẫu nền)** trước khi học Wave 1 đã khóa được không gian năng lực gốc ngay từ tác vụ đầu tiên!
  - **Hiệu quả chứng minh trong paper:** trên 8B, khôi phục GSM8K **`+39.8 pp`** so với `IncLoRA` (`66.40%` với AdamW, `70.80%` với Muon), **`+6.2–7.8 pp`** so với FD không khôi phục phương sai, và giảm trôi `down_proj` thực sự **`5.4×`**.
- **Áp dụng vào Nhóm 16 (WOW #1 kết hợp với PAFT):**
  - Thiết kế thực nghiệm **Rehearsal-Free Continual Phishing-Wave Stage-2** (không lưu lại email thô từ đợt cũ — bảo toàn quyền riêng tư doanh nghiệp):
    - **Anchor pass (`t=1`, ~12 giây, `384` mẫu an toàn):** gồm email ham doanh nghiệp, mẫu C3 grounding tốt, và mẫu đã chống Prompt Injection C5 (chỉ trích từ `train` / tập synthetic an toàn, 0% rò rỉ `val`/`test`).
    - **Wave 1 (`train` Legacy + PhishFuzzer public)** -> cập nhật sketch -> **Wave 2 (`train` Modern BEC + hard negatives / newsletter khó)** -> merge tĩnh (`0 ms` inference overhead).
    - **So sánh trực diện 2 nhánh cùng budget trên `test`:** `Standard Sequential LoRA` vs **`VR-WhitenLoRA + Grounding-Gated PAFT (q=0.75)`** trên đủ 4 trục: (i) Wave 1 backward retention, (ii) Wave 2 forward plasticity (`modern_bec` & `private_manual`), (iii) C3 Exact Grounding & Counterfactual Faithfulness, (iv) C5 Indirect Prompt-Injection ASR (chứng minh cập nhật theo wave không làm vỡ phòng thủ Prompt Injection!).
  - **Cảnh báo kỹ thuật bắt buộc (Compatibility Guardrail):** `Qwen3.5-9B` dùng kiến trúc lai Gated DeltaNet (linear attention + full attention) và chạy 4-bit; trước khi gắn hook 4-stream của `VR-WhitenLoRA`, bắt buộc inspect module names/shapes (nếu chỉ gắn trên standard dense FFN `gate/up/down` + full-attention `q/k/v/o` trên `Qwen3.5-9B`, hoặc chạy trên backbone dense chuẩn `Llama-3.1-8B-Instruct` / `Gemma 4` để khớp 100% thiết kế gốc). Không bao giờ gắn mù hook vào tầng DeltaNet.

---

### Bài 3 — `Universal Brain Model` & `NeuralBench` (`facebookresearch/universal-brain`, Meta FAIR, 59 trang)
- **Vì sao REJECT mô hình/trọng số:** Đây là foundation model thần kinh học 308M (MAE + RVQ + giải mã kích thích) cho 5 thiết bị đo não (EEG, MEG, iEEG, fMRI, fNIRS). Không liên quan đến ngôn ngữ email hay bảo mật mạng.
- **Vì sao ADOPT 3 chuẩn kiểm định phương pháp luận Q1:**
  1. **Bảng Shortcut / Metadata-Only Control (Sec A.1.8, Table S2) — ĐÃ CHẠY XONG TRONG PATCH 1D (WOW #2):**
     - Meta FAIR đặt chuẩn vàng chứng minh mô hình không gian lận từ metadata/chỉ số nhân khẩu. Áp vào phishing đa nguồn (`patch1_strict_fpr1_conformal_and_shortcut_audit.json`), kiểm định này phơi bày kết quả cực thuyết phục cho reviewer Q1:
       - Trên `Full Test (18,575)` gộp đa nguồn: **Source-Only Shortcut (đọc 0 chữ nội dung email!) đạt `AUC 0.9663 / F1 0.8452`**!
       - Trong các tập **Within-Source Balanced**: `Source-Only` sụp về **`AUC 0.5000`** (`modern_bec_2llm`, `private_manual`, `public_seeded`), còn **C1 Zero-Metadata của ta** vẫn đạt **`AUC 0.9877 / F1 0.9740`** (`modern_bec`), **`AUC 0.8909 / F1 0.7566`** (`private_manual`, Stage-2 kéo lên `0.8015`), và **`AUC 0.9975 / F1 0.9864`** (`public_seeded`).
  2. **Multi-Metric Ranking Robustness Check (Sec B.7.3, Fig. S12b) — CHẠY LOCAL `0 CU`:**
     - Kiểm tra thứ hạng các chính sách C1/C2 có ổn định dưới nhiều thước đo khác nhau (`Macro-F1`, `PR-AUC`, `Rec@FPR<=1%`, `NLL`, `Brier`, `unseen_8llm FPR`) bằng Kendall's $\tau$ / Spearman's $\rho$ (tránh cherry-picking 1 metric).
  3. **Trích dẫn 2 phát hiện lý thuyết củng cố C1 & C5:**
     - **Unseen Test-Time Degradation Ranking Reversal (Sec B.4, Fig. S9, $\tau = -0.05..0.14$):** mô hình đứng top trên sạch có thể đảo thứ hạng hoàn toàn dưới nhiễu chưa thấy -> giải thích chính xác kết quả C1 của ta (`M1` có `Macro-F1 0.9821` cao hơn `M3 0.9812` trên test sạch, nhưng sụp xuống `AUC 0.7118 / FPR 43.59%` trên `masked_8llm_zeroshot` trong khi `M3` đạt `0.9159 / 4.85%`) và C5 (`G4_OOD` đơn lẻ tốt trên sạch nhưng thua `DualRobustGate` khi gặp mimicry attack).
     - **Attentive Probe vs Mean-Pool (Sec 3.1, Fig. 3d):** trích dẫn ở Discussion/Future Work cho hướng nâng cấp đầu đọc embedding C1.

---

### Bài 4 — `ShinkaEvolve` (`arXiv:2509.19349` / `SakanaAI/ShinkaEvolve`, ICLR 2026, 52 trang)
- **Phát hiện sau khi đọc trọn 52 trang (bù đủ 3 mảnh còn thiếu trong bản C5 hiện tại):**
  - Bản C5 Gate-Evasion hiện tại của ta mới dùng UCB1 đơn giản + novelty Jaccard text. Ablation Fig. 9 trong paper chứng minh **cả 3 cơ chế sau đều đóng góp tăng hiệu quả mẫu rõ rệt**:
    1. **Weighted Parent Sampling (Sec 3.1, Fig. 2):** cân bằng khai thác & khám phá theo hạng fitness và phạt parent đã sinh nhiều con:
       $$w_i = \sigma\bigl(\lambda (F_i - \text{median}(F))\bigr) \cdot \frac{1}{1 + N_{\text{offspring}}(i)}$$
    2. **Exponential Relative-Gain UCB1 cho chọn toán tử đột biến (Sec 3.3):** thưởng theo mức vượt tương đối so với mốc cơ sở $r_i^b = \max(r_{\text{parent}}, r_{\text{init}})$:
       $$r_i^u = \exp\bigl(\max(r_i - r_i^b, 0)\bigr) - 1$$
    3. **Embedding Cosine Rejection Sampling (Sec 3.2, Fig. 9 Right):** loại biến thể trùng ngữ nghĩa khi $\cos(e_{\text{new}}, e_{\text{archive}}) > 0.95$ — tận dụng **ngay vector embedding 256 chiều đã có sẵn từ C1** (`0` chi phí gọi model ngoài!).
- **Phần REJECT rõ ràng:**
  - **AIME 7-call multi-persona scaffold** (quá chậm cho lọc email thời gian thực, phá hỏng Pareto latency).
  - **MoE Load Balancing Loss** (dành cho pretraining MoE, không áp cho phân loại phishing).
- **Áp dụng (WOW #3, `0 CU` local):** Nâng cấp script C5 Evolutionary Gate-Evasion lên đủ 3 cơ chế chuẩn `ShinkaEvolve`, chạy đối sánh bản rút gọn vs bản đầy đủ để có bằng chứng red-team sắc bén nhất trước khi đưa 132+ mẫu thoát C1 qua Stage-2 End-to-End (Step 4).

---

### Bài 5 — `Evolution Strategies at Scale` (`arXiv:2509.24372`, ICML 2026, 29 trang)
- **Cơ chế kỹ thuật cốt lõi:**
  - Seed-based OpenAI NES không cần backprop (Algorithm 2: `N=30`, $\sigma=0.001$, $\alpha=5\times 10^{-4}$, greedy decoding, chuẩn hóa z-score reward), chỉ tốn `2PL` FLOPs (so với `8PL` của backprop), không bị reward hacking dù bỏ KL penalty, phương sai thấp hơn GRPO `15.5×`, và tìm ra vùng nghiệm phẳng (flat basin) chống nhiễu/tấn công tốt hơn (Sec 5).
- **Kiểm tra thực tế chi phí tính toán (Appendix A.1, A.2, A.10 — LÝ DO REJECT FULL-PARAM 9B):**
  - Cần từ **`3 triệu` lượt sinh (Countdown)** đến **`64 triệu` lượt sinh (Sudoku)** để hội tụ toàn bộ tham số LLM. Trên 1 GPU Colab A100, full-param ES cho `Qwen3.5-9B` là **bất khả thi về tài nguyên**; `Grounding-Gated PAFT (J_Q)` + `VR-WhitenLoRA` hiệu quả mẫu cao hơn hàng nghìn lần.
- **Phần ADOPT thực chiến (`0 CU` CPU) + Discussion:**
  - Áp chính **Algorithm 2 ES** cho bài toán tối ưu **thấp chiều (~10–25 tham số)** của **C2 Gate (`Ent` + `OOD` + `Conformal`) + Monotonic Fusion weights** trên `val_c2_tune` dưới **hàm mục tiêu bảo mật không khả vi trực tiếp**:
    $$R(\theta) = \text{MacroF1}_{\text{val}}(\theta) - \lambda_1 \max\bigl(0,\; \text{ValFPR}_{\text{CP95}}(\theta) - 0.01\bigr) - \lambda_2\,\text{MimicryBypass}_{\text{val}}(\theta)$$
    (đảm bảo tối ưu thẳng đồng thời 3 ràng buộc cứng mà SGD/LogisticRegression thông thường không đạo hàm qua được, kiểm chứng bằng nested cluster-CV trên `val_c2_tune`, khóa chết `test`).
  - Trích dẫn Sec 5–6 trong phần Discussion cho hướng hậu huấn luyện bảo mật theo phần thưởng tổ hợp không khả vi và độ bất định nội tại.

---

### Bài 6 — `AutoSim: Programmatic Discovery of Physical Dynamics` (`arXiv:2612.11280` / `SakanaAI/AutoSim`, 59 trang)
- **Lý do REJECT code & agent:** Dùng coding agents (tốn ~`90M` tokens & `10` CPU-giờ mỗi dataset) tự viết trình giải phương trình vi phân đạo hàm riêng (PDE) vật lý bằng ngôn ngữ Julia. Lệch hoàn toàn miền bài toán email security.
- **2 bài học phương pháp luận CITE thẳng vào báo cáo Q1 (`0 CU`):**
  1. **Single-Metric Static Persistence Trap (Appendix F.2, Fig. 19–20):** một mô hình vật lý đứng yên (static persistence) vẫn có thể ăn điểm giả trên 1 metric vRMSE đơn lẻ trong khi sai hoàn toàn động lực học -> biện luận trực diện vì sao bài báo Q1 của Nhóm 16 từ chối chấm bằng 1 con số `Macro-F1` gộp mà bắt buộc đánh giá đa trục (`Rec@FPR<=1%`, 5-way negative strata, `unseen_8llm_ham`, Within-Source Shortcut Audit, C5 Adaptive Attacks).
  2. **Formative Interviews với 13 nhà khoa học (Sec 4.4, Table 1 & Table 6):** Chuyên gia chỉ tin mô hình khi thỏa mãn **"Separate mechanism from fit"** và **"Trace each term to its lines"** -> cơ sở lý luận cực đắt giá giải thích thiết kế C3 XAI của ta (ép `evidence_spans` khớp nguyên văn dòng gốc + kiểm chứng nhân quả phản thực Counterfactual Deletion thay vì sinh giải thích văn xuôi không truy vết).

---

## 4. Kết Quả Patch 1 Đã Thực Thi & Xác Minh Trên Đĩa (`2026-12-12`, `0 CU` CPU)

> Script: [patch_c2_fpr_conformal_and_shortcut_audit.py](../c2_c3_final_on_c1/patch_c2_fpr_conformal_and_shortcut_audit.py)
> Output JSON: [patch1_strict_fpr1_conformal_and_shortcut_audit.json](../c2_c3_final_on_c1/c2_v2_ood_fusion/patch1_strict_fpr1_conformal_and_shortcut_audit.json)

### 4.1. Vá triệt để lỗi tràn `Test FPR > 1.00%` (Clopper-Pearson 95% UB trên `val_c2_tune` & ngưỡng khóa `val_cal_c1`)
- **Nguyên nhân cũ:** Đặt ngưỡng cứng chỉ khớp empirical `Val-FPR <= 1.00%` trên `val_c2_tune` khiến sang `test` bị dao động hữu hạn tràn lên `1.09%–1.44%`.
- **Kết quả sau vá (`Zero Leakage`, Paired Cluster Bootstrap `B=1,000`):**
  - `Stage1_Only_C1` tại ngưỡng khóa `val_cal_c1` (`thr = 0.2311`): `test FPR = 0.97% <= 1.00%`, `Rec = 0.9807`, `URL-less Rec = 0.9693`, `Macro-F1 = 0.9811`, `213` lỗi (nhưng tại CP95 trên `val_c2_tune` `thr = 0.0517` thì `test FPR = 1.21%` vẫn vượt `1%`, `Macro-F1 = 0.9792`).
  - **`OODGate_1pct + PlattReplace` (`1.17%` esc, `19.84 ms`):**
    - Tại **CP95 `val_c2_tune` (`thr = 0.1123`)**: **`test FPR = 0.89% <= 1.00%`** (`pass`), **`Rec = 0.9830`** (vượt Stage-1 locked `0.9807`!), `URL-less Rec = 0.9708`, **`Macro-F1 = 0.9828`** (`ΔF1 = +0.0036` vs Stage-1 CP95, 95% CI `[+0.0020, +0.0054]`, **`p = 0.000`**; `ΔFPR = -0.32%`).
    - Tại **ngưỡng khóa `val_cal_c1` (`thr = 0.2311`)**: **`test FPR = 0.71% <= 1.00%`** (giảm `26.8%` báo nhầm vs `0.97%`), `Macro-F1 = 0.9828` (`192` lỗi vs `213`).
  - **`OODGate_2pct + PlattReplace` (`1.92%` esc):** CP95 `test FPR = 0.80% <= 1.00%`, `Macro-F1 = 0.9823`; locked `test FPR = 0.67%`, `202` lỗi.
  - **`DualRobustGate + PlattReplace` (`2.65%` esc, CP95 `thr = 0.4406`):** **`test FPR = 0.73% <= 1.00%`** (`pass`), `Macro-F1 = 0.9816`, `205` lỗi.

### 4.2. Khôi phục Split Conformal Prediction (`set_size_2 > 0`, giải thích toán học gốc)
- **Lý do suy biến trước đây:** Vì tỷ lệ lỗi tổng của C1 chỉ là `211/18,575 = 1.14%`, mức đặt cũ $\alpha = 0.025$ (target `97.5%` < độ chính xác thực `98.86%`) **về mặt toán học bắt buộc** tạo ra `set_size_2 = 0%` và xuất hiện tập rỗng `set_size_0 = 1.895%`!
- **Kết quả khôi phục (cả `prob_1_minus_py` lẫn `logit_margin` đều khớp chính xác):**
  - `alpha = 0.0075` (`row_exchangeable`, mục tiêu `99.25%`): **`test_row_cov = 99.20%`**, **`test_cluster_all_cov = 99.41%`**, `set_size_0 = 0.0%`, **`set_size_2 = 0.732%` (`136` email)**, tóm được **`62/211 = 29.38%` lỗi C1**, trùng `100%` với `DualRobustGate`, **Conformal-Triggered C2 `Macro-F1 = 0.9823`**.
  - `alpha = 0.005` (`cluster_max_conservative`, bảo đảm cấp cụm): **`test_row_cov = 99.12%`**, **`test_cluster_all_cov = 99.34%`**, `set_size_2 = 0.522%` (`97` email), tóm `48/211 = 22.75%` lỗi C1, **`Macro-F1 = 0.9819`**.
  - `alpha = 0.005` (`row_exchangeable`): `test_row_cov = 99.48%`, `test_cluster_all_cov = 99.61%`, `set_size_2 = 5.68%` (`1,055` email), tóm **`115/211 = 54.50%` lỗi C1**.

### 4.3. Bảng NeuralBench-Style Shortcut / Metadata-Only Control Audit (WOW #2)

| Tập đánh giá (`test`, khóa niêm phong) | `n` | Tỷ lệ dương | Source-Only Shortcut (AUC / F1) | Length + URL Only (AUC / F1) | **C1 Zero-Metadata (AUC / F1)** |
|---|---:|---:|---:|---:|---:|
| **Full Test (gộp đa nguồn)** | `18,575` | `18.37%` | **`0.9663` / `0.8452`** *(bẫy shortcut!)* | `0.7169` / `0.4489` | **`0.9983` / `0.9812`** |
| **Within-Source Balanced: `modern_bec_2llm`** | `350` | `55.71%` | `0.5000` / `0.3578` | `0.7937` / `0.3069` | **`0.9877` / `0.9740`** |
| **Within-Source Balanced: `private_manual`** | `294` | `38.10%` | `0.5000` / `0.2759` | `0.5658` / `0.3824` | **`0.8909` / `0.7566`** *(C2 -> `0.8015`)* |
| **Within-Source Balanced: `public_seeded` (PhishFuzzer)** | `3,320` | `36.45%` | `0.5000` / `0.3886` | `0.6501` / `0.3886` | **`0.9975` / `0.9864`** |

---

## 5. Lộ Trình Thực Thi Sẵn Sàng (Steps 4–6 — Tổng Chi Phí ~5–6 CU / `231.93 CU` Còn Lại)

### Giai đoạn A — Batch Local (`0 CU`, ~5 phút CPU)
1. **Nâng cấp C5 Red-Team chuẩn `ShinkaEvolve` (`2509.19349`):** tích hợp đủ 3 cơ chế (`Weighted Parent Sampling` + `Exp Relative-Gain UCB1` + `C1 Embedding Cosine > 0.95 Rejection Sampling`).
2. **Tối ưu C2 Gate/Fusion bằng `ES` thấp chiều (`2509.24372` Algorithm 2):** tối ưu trực tiếp hàm thưởng bảo mật không khả vi trên `val_c2_tune` (nested cluster-CV) đảm bảo đồng thời `Test FPR <= 1%` và kháng mimicry.
3. **Multi-Metric Ranking Robustness Check (`universal-brain` Sec B.7.3):** tính Kendall's $\tau$ / Spearman's $\rho$ độ ổn định thứ hạng các chính sách C1/C2 qua 6 thước đo.

### Giai đoạn B — 1 Phiên Colab Pro A100 duy nhất (~45–60 phút, ~5–6 CU)
1. **Patch 2A — C5 Gate-Evasion End-to-End:** chạy đủ `132` email thoát Stage-1 (`c5_gate_evasion_samples.parquet`, cộng thêm mẫu từ bản `ShinkaEvolve` nâng cấp) qua Stage-2 `Qwen3.5-9B` Hardened + Platt để chốt **End-to-End Cascade Recovery Rate**.
2. **Patch 2B — Đối chứng Stage-2 Cross-Family:** chạy **`Gemma 4`** (nếu mở trên HF, fallback **`Llama-3.1-8B-Instruct`** 4-bit) trên vùng xám `val`/`test`/`unseen` + kiểm định C3 Grounding để triệt tiêu nghi ngại thiên vị cùng họ Qwen.
3. **Patch 2C — `TrackB_PreEnt_YearEmail_Ablation` (~5 phút):** kích hoạt `C12_RUN_PRE_ENT_ABL=1` tại `kaggle_notebook/c1_invariant_encoder/run_c1_2_1.py` (dòng 1826–1834) để khép kín mục ablation `<ENT>` vs `<YEAR>/<EMAIL>` trong `DE_XUAT_Q1.md`.
4. **WOW #1A — Continual Stage-2 `VR-WhitenLoRA` (`2612.12461`) + `Grounding-Gated PAFT (J_Q, q=0.75)` (`2604.25907`):** đối sánh `Standard Sequential LoRA` vs `VR-WhitenLoRA + PAFT` qua 2 đợt sóng (`Anchor 384 -> Wave 1 Public/Legacy -> Wave 2 Modern BEC/Hard Negs`), đo backward retention, forward plasticity, C3 grounding, và C5 Prompt-Injection ASR với `0 ms` latency tăng thêm sau merge.
5. **WOW #1B — Observed-label $J_Q$ ($q=0.75$, no label smoothing) cho C1 `WithWeak8LLM`:** đo mức khôi phục `Rec@1%` (đối chứng với `-1.53%` của CE + LabelSmoothing=0.05) và kiểm tra Split Conformal độ sắc nét sau Temperature Scaling.
6. **Bắt buộc sau khi chạy:** `colab stop` sạch toàn bộ VM, xác nhận `0` phiên hoạt động.

### Giai đoạn C — Đồng bộ & Xuất Báo Cáo Q1 Cuối Cùng (Step 6)
- Cập nhật số liệu thực tế từ Giai đoạn A & B vào `RESEARCH_HANDOFF_STATUS.md` và dựng lại file Word cuối cùng qua `c2_c3_final_on_c1/build_final_q1_report.py`.

---

## 6. Danh Mục Trích Dẫn Chuẩn (BibTeX Keys)

- `lin2026jq`: Lin, C.-C., & Ie, E. (2026). *How Fast Should a Model Commit to Supervision? Training Reasoning Models on the $J_Q$ Loss Continuum*. arXiv:2604.25907.
- `wang2026vrwhitenlora`: Wang, Y., & Ma, Y. (2026). *Variance-Restored Associative Right-Whitening for Continual Low-Rank Adaptation of Large Language Models*. arXiv:2612.12461 (`github.com/legend91019/VR_WhitenLoRA`).
- `banville2026universalbrain`: Banville, H., d'Ascoli, S., Dahan, S., et al. (2026). *Universal Brain Model: a unified architecture to scale with human brain activity*. Meta FAIR (`github.com/facebookresearch/universal-brain`).
- `lange2025shinkaevolve`: Lange, R. T., Imajuku, Y., & Cetin, E. (2026). *ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution*. ICLR 2026 / arXiv:2509.19349 (`github.com/SakanaAI/ShinkaEvolve`).
- `qiu2025es`: Qiu, X., Gan, Y., Hayes, C. F., et al. (2026). *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning*. ICML 2026 / arXiv:2509.24372.
- `wilson2026autosim`: Wilson, D. G., Lange, R. T., Kulanthaivelu, A., & Druga, S. (2026). *Programmatic Discovery of Physical Dynamics*. arXiv:2612.11280 (`github.com/SakanaAI/AutoSim`).
