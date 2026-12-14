# PHIẾU BẢO VỆ NHANH SÁNG 14/12/2026 — NHÓM 16 (KHỚP ĐỦ ROUND 6)

> **Bản chốt mới nhất:** Đủ **3 họ LLM độc lập** (`Qwen/Qwen3.5-9B` Trung Quốc · `google/gemma-4-12B-it` Mỹ · `mistralai/Ministral-3-8B-Instruct-2512` Châu Âu), **Cổng Bất Đối Xứng phá vỡ sàn báo nhầm 1%**, **2 tập thi mù 2026**, và bài báo **Springer Nature LNCS** sẵn sàng đẩy lên Overleaf (`Nhom16_Paper1_LNCS_Overleaf.zip`).

---

## 1. Kịch bản nói miệng 90 giây (thuộc 5 ý theo thứ tự nhân quả)

1. **Bài toán & vì sao cần 2 tầng:**
   *"Email lừa đảo hiện đại (BEC không link, thư do AI viết) đánh lừa các bộ lọc nhỏ trên miền mới, nhưng đẩy 100% email lên LLM thì chậm hơn 260–440 lần (~5,35–8,78 giây/thư trên GPU L4) và dễ bị Prompt Injection. Vì vậy nhóm xây dựng **kiến trúc thác đổ 2 tầng có chọn lọc** dưới ngân sách báo nhầm doanh nghiệp **FPR ≤ 1%**."*
2. **Dữ liệu chống rò rỉ (KHÔNG phải 1 bộ!):**
   *"Nhóm tổng hợp hơn **10 nguồn dữ liệu** từ cổ điển (Enron, Nazario, SpamAssassin...) tới 2025–2026 (`PhishFuzzer`, `Modern BEC`), gom cụm chống trùng 0% thành **5 ngăn tách biệt (`123.651` thư)**, thử chéo trên **8 họ AI chưa từng gặp (`10.035` thư sạch)**, và chốt kiểm định mù khóa SHA-256 trên **2 bộ thực tế mới công bố cuối 2026**: `PhishPLENS` (`755` thư đại học thật đa ngữ Ba Lan + Anh) và `PhishVal v3` (`2.000` thư tiếng Anh)."*
3. **Tầng 1 (model Meta + 16 đặc trưng văn phong):**
   *"Tầng 1 dùng **`XLM-RoBERTa-base`** của Meta (278M tham số, đọc đa ngôn ngữ) ghép song song với nhánh đọc **16 đặc trưng văn phong** (độ dài, tỷ lệ in hoa, đại từ, 4 nhóm từ khóa kêu gọi hành động) qua cổng trộn học được, rồi fine-tune đồng thời theo **2 góc nhìn (có `<URL>` và xóa `<URL>`)** để bắt lừa đảo theo ý đồ thay vì bám link."*
4. **Phát hiện lõi ở Tầng 2 (xác nhận trên đủ 3 họ LLM):**
   *"Nhóm kiểm toán trên **3 họ LLM 4-bit độc lập**: `Qwen3.5-9B`, `Gemma-4-12B-it` và **`Ministral-3-8B-Instruct-2512`**. Phát hiện 1: nếu cân chỉnh Platt trên tập mở nhỏ rồi dùng chung ngưỡng `0,0808` thì hệ số góc Platt bị sập trên cả 3 họ → vô hiệu hóa LLM thành luật hằng `Rule A`. Khi **tách ngưỡng (`logit > 0`)**, `Ministral-3-8B` vừa **nhanh nhất (`5,35 s` trên L4)** vừa đạt **Macro-F1 cao nhất** trên `test` (**`98,40%`**), `PhishPLENS` (**`87,25%`**) và `PhishVal v3` (**`77,62%`**)."*
5. **Vá lỗ hổng cổng 1% bằng Cổng Bất Đối Xứng:**
   *"Phát hiện 2: cổng 1% đối xứng bị kẹt 'sàn báo nhầm nhánh đóng' (`1,23%` trên `unseen_8llm_ham`, `22/29` ca lỗi `private_manual`). Nhóm đề xuất **Cổng Kiểm Duyệt Bất Đối Xứng** (chỉ duyệt lại nhóm bị Tầng 1 gắn cờ Lừa), tốn chỉ **`2,9%–3,2%`** (ít hơn cổng đối xứng 5% tốn `4,13%`) nhưng **phá vỡ trần báo nhầm 1%** xuống còn **`0,68%` (Gemma-4)** và **`0,92%` (Ministral-3)** (`p = 0,0002`, Bootstrap 5.000 lần × 3 seed)."*

---

## 2. Top 6 câu hội đồng chắc chắn xoáy + câu đỡ 2 dòng

| Câu hỏi xoáy | Trả lời thẳng (2 dòng) |
|---|---|
| **1. "Sao chỉ đẩy 1% lên Tầng 2 — ít quá thì cứu được gì?"** | *"Không cố định 1% ạ: nhóm đã quét đường cong **1%–5%** và **Cổng Bất Đối Xứng**. Trong miền quen, `1%` là đỉnh Macro-F1 (`98,40%`, `p99 = 59 ms`); sang miền mới OOD cổng tự giãn lên `13%–18%` đẩy `PhishPLENS` lên `87,25%`, còn Cổng Bất Đối Xứng (`3,2%`) phá luôn sàn báo nhầm `1%` trên `unseen_8llm_ham` (`0,68%–0,92%`)."* |
| **2. "Tầng 1 ghép 16 đặc trưng là sửa ruột XLM-R à?"** | *"Không sửa ruột `XLM-RoBERTa` của Meta ạ: đây là mạng 2 nhánh song song — nhánh chữ của Meta + nhánh nhỏ đọc 16 số văn phong thuần văn bản (không header/IP) — trộn bằng cổng trọng số học được rồi fine-tune đồng thời."* |
| **3. "Chứng minh gì không rò rỉ dữ liệu hay học tủ nguồn?"** | *"Ba lớp khóa cứng: (i) gom cụm 0% trùng trên 5 ngăn tách biệt; (ii) đối chứng `Source-Only` đọc 0 chữ sụp từ `0,9663` về `0,5000` trong khi C1 giữ `0,89–0,99`; (iii) khóa SHA-256 trước khi chạy mù trên 2 bộ dữ liệu thật mới công bố cuối 2026 (`0` thư trùng)."* |
| **4. "Tại sao không chạy mỗi LLM hoặc không fine-tune LLM?"** | *"Chạy 100% LLM tốn `5,35–8,78 s/thư` trên L4 (chậm hơn Tầng 1 `260–440×`), còn trên thư quen LLM 0-finetune kém Tầng 1 (~82% vs 98%). Dùng 6-shot giữ tính tổng quát đa ngôn ngữ (Ba Lan + Anh trên `PhishPLENS`) không cần train lại."* |
| **5. "Chạy 3 model Tầng 2 có khác nhau không — chọn con nào?"** | *"Cả 3 họ độc lập (Alibaba `Qwen3.5-9B`, Google `Gemma-4-12B`, Mistral `Ministral-3-8B`) đều tái lập đúng cơ chế. Thực chiến chọn **`Ministral-3-8B`** khi cần cân bằng tốc độ (`5,35 s`, nhanh nhất) và Macro-F1 cao nhất (`98,40%` / `87,25%` / `77,62%`), còn **`Gemma-4-12B`** khi cần ép báo nhầm thấp nhất (`0,68%` unseen, `4,76%` PhishPLENS)."* |
| **6. "Hạn chế thật sự của hệ thống là gì?"** | *"Nhóm báo cáo thẳng 3 giới hạn: (i) khi dịch miền đa ngữ quá mạnh (`PhishPLENS`), sàn nhánh đóng vẫn còn `2,65%–7,67%` nên cần cập nhật Tầng 1 định kỳ; (ii) mỗi ca mở cổng đơn lẻ tốn `5,3–8,8 s` nên phù hợp hàng đợi cách ly bất đồng bộ; (iii) 2 bảng chấm tay người làm (`C5` 30 cặp & kiểm nhiễu nhãn) giữ trung thực chưa tự điền thay người."* |
