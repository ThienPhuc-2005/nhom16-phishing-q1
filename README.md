# Nhóm 16 — Auditing Selective Phishing Email Detection Under a False-Positive Budget (Round 6 Complete)

> **Trạng thái hiện tại (`2026-12-14`):** Toàn bộ thực nghiệm GPU (`Round 4D + Round 5 + Round 6`), kiểm định thống kê (`B = 5,000 × 3 seeds`), bài báo chuẩn **Springer Nature LNCS (15 trang)**, và **Google Colab Master Notebook** đã hoàn thành 100% và đồng bộ lên GitHub.

## 1. Mở nhanh (1 bấm)
- **Mở Google Colab (kèm sẵn 6/6 cell output thật + 3 biểu đồ Q1):**  
  https://colab.research.google.com/github/ThienPhuc-2005/nhom16-phishing-q1/blob/main/Nhom16_Colab_Master_3Family_Round6.ipynb
- **Bài báo Springer Nature LNCS (PDF 15 trang, `0` lỗi):** `paper_lncs/main.pdf` · gói tải thẳng lên Overleaf: `Nhom16_Paper1_LNCS_Overleaf.zip`
- **Báo cáo chốt Round 6 (3 họ LLM + Cổng Bất Đối Xứng):** `ROUND6_3FAMILY_ASYMMETRIC_GATE_REPORT.md`
- **Phiếu thuyết trình & Q&A bảo vệ 2 phút:** `SAN_SANG_BAO_VE_SANG_MAI.md`
- **Bàn giao chi tiết cho phiên AI mới:** `RESEARCH_HANDOFF_STATUS.md` · `PAPER1_Q1_MASTER_BLUEPRINT.md`

## 2. Tóm tắt kiến trúc & kết quả đã xác minh (0% rò rỉ dữ liệu)
- **Tầng 0 (`C5` Sanitizer V2.5.1):** chuẩn hóa NFKC/homoglyph/zero-width, che `<URL>` và `<ENT>` đối xứng cho cả 2 lớp, trích 16 đặc trưng văn phong thuần nội dung (`Tab16`).
- **Tầng 1 (`C1`):** `XLM-RoBERTa-base` (278M, Meta) + nhánh `Tab16` Gated Fusion, fine-tune Dual-View (`20.1 ms/email` trên NVIDIA L4 `batch=1`).
- **Tầng 2 (`C2`, 3 họ LLM độc lập 4-bit NF4, 6-shot):**
  - `Qwen/Qwen3.5-9B` (Alibaba): `5,940 ms` L4 `batch=1`, `99.66%` hợp lệ.
  - `google/gemma-4-12B-it` (Google): `8,776 ms` L4 `batch=1`, `100.00%` hợp lệ.
  - `mistralai/Ministral-3-8B-Instruct-2512-BF16` (Mistral AI, 12/2025): **`5,351 ms` L4 `batch=1` (nhanh nhất)**, `97.07%` hợp lệ, dẫn đầu Macro-F1 trên `test` (**`98.40%`**), blind `PhishPLENS` (**`87.25%`** ở `G4_5pct`) và blind `PhishVal v3` (**`77.62%`**).
- **Phát hiện lõi:**
  1. Platt Scaling trên tập mở nhỏ (`n=32–33`) dưới ngưỡng chung `τ_sys = 0.080839` bị sập ở **cả 3/3 họ LLM** (`ℓ* = -93.1 / -354.3 / -351.6`), biến mọi LLM thành luật hằng `Rule A`.
  2. Tách ngưỡng (`closed 0.080839 | open logit > 0`) + **Cổng Bất Đối Xứng (`Asym_Pos30/Pos50`)** phá vỡ sàn báo nhầm nhánh đóng `>1%` trên `unseen_8llm_ham` (`10,035` tách 5 vai trò) xuống **`0.68%` (Gemma-4)** và **`0.92%` (Ministral-3)** ở `3.19%` mở cổng (`p=0.0002`, ít GPU hơn cổng đối xứng 5% tốn `4.13%`).

## 3. Tự kiểm chứng số liệu (không cần GPU hay văn bản email)
```bash
python c2_c3_final_on_c1/kiem_tra_so_lieu_Nhom16.py
python c2_c3_final_on_c1/kiem_tra_so_lieu_Nhom16_r6.py
```

## 4. Việc còn lại (chỉ dành cho con người — 0 tác vụ GPU còn thiếu)
1. Điền tên thật & email 2 bạn cùng nhóm tại dòng 23 `paper_lncs/main.tex` rồi tải `Nhom16_Paper1_LNCS_Overleaf.zip` lên Overleaf.
2. *(Tùy chọn cho Appendix B C5)* Chấm tay `c2_c3_final_on_c1/round4d_phase2_final/c5_blind_rater_sheet_30_NO_LABELS.csv` (`0/30`).
3. *(Tùy chọn cho hiệu chuẩn nhãn tay)* Rater 2 hoàn thành `manual_audit_eval_250.csv`.
