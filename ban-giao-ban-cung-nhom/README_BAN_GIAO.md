# BÀN GIAO SOURCE CODE — NHÓM 16 (HỌC MÁY CHO BẢO MẬT / PHISHING Q1)

**Ngày bàn giao:** `2026-12-07`  
**Đề tài:** *URL-Invariant Dual-View Representation, Calibrated Cost-Efficient Cascade, and Evidence-Grounded Explainability for LLM-Generated and URL-less Phishing Detection under Cross-Generator and Surface-Evasion Shifts*  
**Kiến trúc 4 tầng:** `Input Sanitizer (C5) -> Invariant Dual-View Encoder (C1) -> Calibrated Uncertainty Gate (C2) -> Evidence-Grounded 4-bit LLM Adjudicator (C2 + C3)`

---

## 1. Cấu trúc thư mục bàn giao

```text
ban-giao-ban-cung-nhom/
├── README_BAN_GIAO.md                      <-- File này (đọc đầu tiên)
├── docs/
│   ├── DE_XUAT_Q1.md                       <-- Đề xuất đầy đủ 5 Contribution (C1–C5)
│   ├── TEAM_HANDOFF_C2_C3.md               <-- Hợp đồng 17 cột + luật chống rò rỉ + đầu việc chi tiết
│   ├── HANDOFF_V2_5.md                     <-- Tiến độ tổng hợp & nhật ký kiểm toán dữ liệu V2.5.1
│   ├── BAO_CAO_CHUAN_C2_C3.md              <-- Báo cáo kết quả thực nghiệm C2 & C3 (Markdown)
│   └── Nhom16_BaoCao_C2_C3_Visual.docx     <-- Báo cáo Word bản đẹp đầy đủ bảng & sơ đồ
├── 01_data_pipeline_v2_5/
│   ├── phishing-q1-data-pipeline.ipynb     <-- Pipeline tiền xử lý V2.5.1 (ĐÃ CHẠY COMPLETE trên Kaggle CPU)
│   ├── kernel-metadata.json                <-- Metadata kernel Kaggle CPU
│   ├── audit_report_v2_5.json              <-- Báo cáo kiểm toán JSON thật (400.604 -> 233.676 dòng sạch)
│   └── lolo_generator_breakdown.csv        <-- Thống kê LOLO từng LLM generator (n_rows & n_clusters)
├── 02_c1_invariant_encoder/
│   ├── phishing-q1-c1-invariant-encoder.ipynb <-- Code C1.2.1 (XLM-RoBERTa Dual-View, đã smoke test, chưa push GPU)
│   └── kernel-metadata.json                <-- Metadata kernel Kaggle T4
├── 03_c2_c3_strong_qwen3_8b/
│   ├── Nhom16_C2_C3_Qwen3_8B_Colab.ipynb   <-- Notebook Colab chính (6 cells, nhúng sẵn 4 biểu đồ PNG)
│   ├── run_colab_strong.py                 <-- Script chạy full C2+C3 Qwen3-8B trên Colab T4
│   ├── run_colab_strong_warm.py            <-- Script chạy warm-session single-pass exact logit (BS=6)
│   ├── build_colab_ipynb_nhom16.py         <-- Script tạo notebook Colab từ source + output thật
│   ├── build_visual_report_nhom16.py       <-- Script tạo báo cáo Word + 4 hình tổng hợp tiếng Việt
│   ├── c2_c3_strong_results.json           <-- JSON kết quả C2 + C3 bản Qwen3-8B
│   ├── c2_strong_results.json              <-- JSON chi tiết C2 bản Qwen3-8B
│   ├── c2_pareto_strong.png                <-- Biểu đồ Pareto C2 (Qwen3-8B)
│   ├── c3_faithfulness_strong.png          <-- Biểu đồ XAI Faithfulness C3 (Qwen3-8B)
│   └── visual_report_nhom16/               <-- 4 hình PNG tiếng Việt khớp Word & Colab
├── 04_c2_c3_baseline_m0_qwen35_4b/
│   ├── build_stage1_m0_and_tier1_xai.py    <-- Code dựng Stage-1 M0 (TF-IDF+16 features+LR) + Tier-1 XAI
│   ├── colab_pro_c2_c3_qwen35_4b.ipynb     <-- Notebook vòng 1 (Qwen3.5-4B Zero-Shot + Fusion)
│   ├── build_colab_c2_c3_nb.py             <-- Script dựng notebook vòng 1
│   ├── run_colab_c2_c3_qwen35.py           <-- Script chạy vòng 1 trên Colab
│   ├── run_colab_c2_c3_fast.py             <-- Bản tối ưu tốc độ vòng 1
│   ├── stage1_m0_and_tier1_xai_results.json<-- JSON kết quả Stage-1 M0 + Tier-1 XAI
│   ├── c2_c3_colab_results.json            <-- JSON kết quả vòng 1 (Qwen3.5-4B)
│   ├── c2_results.json                     <-- JSON chi tiết C2 vòng 1
│   ├── c2_pareto_curve.png                 <-- Biểu đồ Pareto vòng 1
│   ├── c3_faithfulness_chart.png           <-- Biểu đồ XAI vòng 1
│   ├── stage1_m0_val_c2_pilot_300.parquet  <-- Dữ liệu đầu vào val pilot (549 KB) để chạy lại ngay trên Colab
│   └── stage1_m0_test_pilot_1000.parquet   <-- Dữ liệu đầu vào test pilot (1,39 MB) để chạy lại ngay trên Colab
└── 05_manual_audit_blind/
    ├── manual_audit_dev_50.csv             <-- 50 cụm luyện tay từ val_c2_tune (chấm trước để thống nhất rubric)
    └── manual_audit_eval_250.csv           <-- 250 cụm mù 100% từ test (KHÔNG kèm đáp án mật để tính Cohen's kappa)
```

> **Lưu ý về dữ liệu lớn (không đóng gói vào `.zip` để gửi nhẹ ~5 MB):**
> - **3 bộ dataset gốc public trên Kaggle:**
>   1. https://www.kaggle.com/datasets/thienphucnguyenvan/legacy-multi-source-phishing-email-dataset
>   2. https://www.kaggle.com/datasets/thienphucnguyenvan/anti-pluto-multi-llm-phishing-email-corpus
>   3. https://www.kaggle.com/datasets/thienphucnguyenvan/phishfuzzer-machine-wars-email-dataset-2026
> - **50 file parquet sạch V2.5.1 (`892 MB`, đã chạy xong `COMPLETE`):** lấy trực tiếp từ Output của kernel https://www.kaggle.com/code/thienphucnguyenvan/phishing-q1-data-audit-and-leakage-free-splits

---

## 2. Tóm tắt tiến độ hiện tại (tính tới `2026-12-07`)

| Hạng mục | Trạng thái | Điểm nhấn số liệu thật |
|---|---|---|
| **Data Pipeline V2.5.1 (C4 + C5 Sanitizer)** | **XONG** (`COMPLETE` Kaggle CPU v2) | `400.604` thô → `233.676` sạch; Track A `StrictPhish` `123.651` dòng (`83.480` cụm) chia 5 vai rời cụm 100%; `all_hard_assertions_passed: true`. |
| **C1.2.1 (`XLM-RoBERTa-base` Dual-View)** | **Đã code + smoke test**, chưa push GPU T4 | Đang chờ chạy kiểm chứng Gate #2 (`M0a..M0d`) rồi train 4 phiên T4 → sẽ giao 3 file parquet/checkpoint thật 17 cột. |
| **C2 (Cascade 2 tầng + Fusion)** | **Đã chạy thật 2 vòng trên Colab T4** (Stage-1 `M0`) | Top `4,76%` entropy gom vùng lỗi gấp **`34,3×`** (`20,94%` vs `0,61%`). Bản **`Qwen3-8B` 4-Shot + CoT + Exact Logit** (đẩy `15%`): `Macro-F1 0,9122 → 0,9212`, `Non-Qwen 0,8855 → 0,8985`, `Private/Manual OOD 0,7172 → 0,7948`, `Unseen 8-LLM Ham FPR 12% → 2%`, latency `492,8 ms/email` (**nhanh `6,67×`** LLM 100%). |
| **C3 (Two-Tier Grounded & Counterfactual XAI)** | **Đã chạy thật 2 vòng trên Colab T4** | Tier-1 (`2,25 ms`): `Comp 0,1377` vs `0,0065` rand (**`21,2×`**). Tier-2 (`Qwen3-8B`): `Exact Grounding 97,0%`, `Counterfactual Δp 0,2802` vs `0,1634` (`Causal Gain +0,1168`, `95% CI [+0,0258, +0,2416]`, `Flip 40,0%` vs `22,9%`). Vòng 1 bắt sống lỗi Clever-Hans `<ENT>` và chữa dứt điểm ở vòng 2. |
| **Đồng kiểm nhãn mù (`50 dev / 250 eval`)** | **Sẵn sàng chấm** | Đã tách sẵn trong `05_manual_audit_blind/`. |
| **C5 Adaptive Attacks (Prompt Injection + Gating-Bypass)** | **Chưa code** | Làm tiếp sau khi nắm code C2 hiện tại, và chạy số chốt khi có checkpoint C1.2.1. |

---

## 3. Cách chạy lại ngay trên Google Colab (T4 GPU, 0 USD)

1. Mở https://colab.research.google.com → **File → Upload notebook** → chọn `03_c2_c3_strong_qwen3_8b/Nhom16_C2_C3_Qwen3_8B_Colab.ipynb`.
   - Nếu chỉ cần xem code + log chạy thật + 4 biểu đồ kết quả: **mở lên là thấy ngay**, không cần chạy lại.
2. Nếu muốn **tự bấm `Run all`** chạy lại toàn bộ `Qwen/Qwen3-8B` 4-bit (~18–22 phút):
   - Đổi runtime: **Runtime → Change runtime type → T4 GPU**.
   - Khi Cell 1 hiện hộp thoại upload, chọn 2 file trong `04_c2_c3_baseline_m0_qwen35_4b/`:
     - `stage1_m0_val_c2_pilot_300.parquet` (`549 KB`)
     - `stage1_m0_test_pilot_1000.parquet` (`1,39 MB`)

---

## 4. 4 việc bạn cần làm tiếp (ưu tiên từ trên xuống)

1. **Chấm nhãn mù bộ kiểm toán (làm ngay, không cần GPU):**
   - Mở `05_manual_audit_blind/manual_audit_dev_50.csv` chấm nháp 50 email để khớp tiêu chí 4 nhãn (`phishing`, `commercial_spam`, `legitimate`, `insufficient_evidence`).
   - Chấm độc lập `05_manual_audit_blind/manual_audit_eval_250.csv` → lưu thành `manual_audit_rater2.csv` gửi lại để ghép tính **Cohen's $\kappa$**.
2. **Nâng cấp C2/C3 trên source hiện có (`03_c2_c3_strong_qwen3_8b/`):**
   - Bổ sung 2 ví dụ BEC tinh vi (rút rời cụm từ `val_c2_tune`, bắt buộc `assert` 0% giao cụm với `val/test`) thành **6-shot** để kéo nhánh `modern_bec_2llm` (đang ở `59,68%`).
   - Chạy thêm 1 cấu hình đối chứng khác họ (`meta-llama/Llama-3.1-8B-Instruct` 4-bit hoặc `Mistral`) để loại trừ hoàn toàn nghi ngại *self-family bias*.
3. **Code nửa sau C5 (`c5_adaptive_attacks.ipynb`):**
   - Trên `300–500` email phishing test: dựng **Indirect Prompt Injection** (Baseline Prompt vs Hardened XML Delimiter Prompt) và **Gating-Bypass Attack** (benign padding kéo entropy dưới ngưỡng `τ`). Chi tiết ở Gói 4 trong `docs/TEAM_HANDOFF_C2_C3.md`.
4. **Cắm dữ liệu thật của C1.2.1 khi train xong T4:**
   - Giữ đúng **Hợp đồng 17 cột** (xem `docs/TEAM_HANDOFF_C2_C3.md`). Khi nhận 3 file thật của `XLM-RoBERTa`, chỉ thay đường dẫn parquet đầu vào để tune `α` & `thr@FPR≤1%` trên đủ `6.827` mẫu `val_c2_tune` và nâng Tier-1 XAI sang `XLM-RoBERTa`.

---

## 5. 5 Luật cứng chống rò rỉ (Bắt buộc giữ nguyên)

1. **Không tune bất kỳ tham số nào trên `test` hoặc `val_cal_c1`:** prompt, few-shot, ngưỡng `τ/δ`, hệ số trộn `α` chỉ được lấy từ `val_c2_tune` (và few-shot phải `assert` 0% giao `cluster_group_id` với cả `val` đánh giá lẫn `test`).
2. **Chỉ dùng LLM open-weight 4-bit chạy được trên T4 15 GB** (không dùng API đóng cho Tầng 2 chính).
3. **Không ghi đè cột dữ liệu của C1** — xuất file mới giữ nguyên `row_id` và `cluster_group_id`.
4. **Mọi 95% Bootstrap CI phải gom theo `cluster_group_id`**, không lấy mẫu theo từng dòng đơn lẻ.
5. **Luôn báo tách riêng `Ham FPR` và `Commercial Spam FPR`**.
