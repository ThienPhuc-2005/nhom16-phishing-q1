# HANDOFF & RED-TEAM AUDIT BRIEF — Task 2 (Tiền xử lý chuẩn hóa + Contribution 1)

## 1. Mục tiêu hiện tại (Task 2 của giảng viên Đỗ Minh Tiến)
- **Yêu cầu:** *"Xử lý và chuẩn hóa dữ liệu, sau đó tiến hành giải quyết contribution thứ nhất (C1)."*
- **Trạng thái:** ĐÃ hoàn tất upload 3 bộ dataset `Public` lên Kaggle + chạy nháp Notebook tiền xử lý Version 1, **NHƯNG phát hiện nhiều lỗ hổng dữ liệu nghiêm trọng** nên **CHƯA nâng cấp Version 2 và CHƯA train C1**. Cần phiên mới kiểm toán độc lập lại từ đầu (red-team), tìm tiếp các lỗ hổng còn sót (nếu có), sau đó mới chốt thiết kế Version 2 và giải quyết C1.

---

## 2. Tài nguyên hiện có (đã xác minh live)

- **Kaggle CLI:** đã kết nối sẵn (`Kaggle CLI 2.2.5`, account `thienphucnguyenvan`, `ACCESS_TOKEN` tại `C:\Users\atlan\.kaggle\access_token`).
- **3 Dataset Public trên Kaggle (`ready`):**
  1. https://www.kaggle.com/datasets/thienphucnguyenvan/legacy-multi-source-phishing-email-dataset
     - Local: `C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat\datasets\01-legacy-phishing-emails` (6 CSV nguồn + 1 CSV gộp = `82.486` dòng).
  2. https://www.kaggle.com/datasets/thienphucnguyenvan/anti-pluto-multi-llm-phishing-email-corpus
     - Local: `C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat\datasets\02-anti-pluto-multi-llm-emails` (8 JSONL: `preprocessed/` & `masked/`, `215.471` human benign, `45.547` human phishing, `17.000` LLM benign, `17.000` LLM phishing từ 10 LLM 2025–2026).
  3. https://www.kaggle.com/datasets/thienphucnguyenvan/phishfuzzer-machine-wars-email-dataset-2026
     - Local: `C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat\datasets\03-phishfuzzer-machine-wars-2026` (`3.300` seed + `19.800` rephrased = `23.100` dòng, 3 lớp `Valid / Phishing / Spam`, CYBERSEC 2026 / `arXiv:2511.21448`, `Rebeka Toth, Nils Gruschka & Tamas Bisztray`, `CC BY-NC 4.0`).
- **Đề xuất Q1 hiện tại (CHƯA sửa lại con số `16.717` → `5.049` URL-less):**
  - `C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat\DE_XUAT_Q1.md`
- **Notebook tiền xử lý Version 1 (ĐANG CÓ LỖI — CHƯA VÁ):**
  - Kaggle: https://www.kaggle.com/code/thienphucnguyenvan/phishing-q1-data-audit-and-leakage-free-splits
  - Local: `C:\dev\iot-hoc\tai-lieu-truong\02-hoc-may-cho-bao-mat\kaggle_notebook\phishing-q1-data-pipeline.ipynb`

---

## 3. Các lỗ hổng ĐÃ phát hiện ở Version 1 (chưa sửa)

1. **Bẫy Clever-Hans #1 — `[ACTION_LINK]` trong `Anti-PLUTO LLM`:**
   - `11.737/17.000` LLM-phishing (69,0%) chứa literal `[ACTION_LINK]` (`12.001` lần), trong khi LLM-benign có **`0` lần** (benign lại chứa `http` thật `1.727` lần).
   - Vì vậy số LLM-phishing **thực sự không có link (`TRULY_URL_LESS`)** chỉ là **`5.049` mẫu (29,7%)**, **KHÔNG PHẢI `16.717`** như đang ghi trong `DE_XUAT_Q1.md`.
2. **Bẫy Clever-Hans #2 — Địa chỉ honeypot `jose@monkey.org` trong `PhishFuzzer`:**
   - Top từ khóa phishing của `PhishFuzzer` dính `jose`, `monkey`, `monkey org`, `jose monkey`.
3. **Bẫy Clever-Hans #3 — Dấu vết nguồn `enron`, `2001`, `713`, `energy`, `gas` (benign) & `replica`, `watch` (spam-mixed Legacy):**
   - Xuất hiện ngay trong Top-15 TF-IDF của cả `Legacy` lẫn `Anti-PLUTO LLM Benign`.
4. **Lọt 15.822 near-duplicate chéo 3 bộ qua `SHA-256`:**
   - `Legacy ∩ Anti-PLUTO Human = 13.806`, `PhishFuzzer ∩ Legacy = 1.230`, trùng cả 3 bộ = `744`, `Human ∩ LLM = 38`.
5. **Sampling Bias do cắt `max_rows=80000` đầu file `human_written_benign.jsonl`:**
   - 80.000 dòng đầu là **100% `enron`**, mất sạch `trec07` (`17.298`) và `spamassassin` (`1.386`).
6. **Xung đột `seed_idx` trong `Anti-PLUTO LLM`:**
   - `llm_generated_benign` và `llm_generated_phishing` dùng chung bộ đếm `0..2399`; đặt `group_id = antipluto_llm_seed_{seed_idx}` (thiếu `label`) làm gộp nhầm 1 ham và 1 phishing vào cùng 1 group.
7. **Chia tập bằng `GroupShuffleSplit` (không phân tầng) + tỷ trọng nguồn lệch (>85% legacy nếu gộp hết `Anti-PLUTO Human`).**
8. **Rác định dạng chưa xử lý:** `Anti-PLUTO Human` có **5,9% HTML**; `PhishFuzzer` có **3,5% Mojibake** + **2,7% HTML**; `Legacy` có **1,4% MIME** + **0,9% Quoted-Printable (`=3D`/`=20`)**; **154 email `< 20` ký tự**; **4 nhóm near-dup xung đột nhãn (0 & 1)**.
9. **Thiếu đầu vào trực tiếp cho C1:** chưa xuất `masked_train` cho Consistency Loss, chưa trích & scale 18 đặc trưng số (fit `StandardScaler` độc quyền trên `train`), cần backbone đa ngôn ngữ (`xlm-roberta-base` / `mdeberta-v3-base`, KHÔNG dùng `deberta-v3` thuần Anh vì có ~3,2% đa ngôn ngữ) và cần **Head + Tail truncation** cho email dài.

---

## 4. Những thứ phiên mới BẮT BUỘC tự kiểm toán lại độc lập (Red-Team Checklist)
- Kiểm tra xem còn **shortcut ẩn** nào khác không (vd: tên LLM/format markdown `**Subject:**` trong LLM email, định dạng ngày/header, phân bố `masked/` vs `preprocessed/` trên `Anti-PLUTO`, rò `seed_idx` giữa `Anti-PLUTO Human` và `Anti-PLUTO LLM` — **chưa kiểm tra xem `seed_idx` của LLM có trỏ thẳng tới dòng số `seed_idx` trong `human_written_*` hay không!!**).
- Kiểm tra **near-duplicate cấp thân bài (`body-only` MinHash/SimHash)** ngoài prefix 250 ký tự.
- Kiểm tra tính hợp lệ của **3-class `PhishFuzzer`** (`Valid` vs `Spam` vs `Phishing` — có bị `jose@monkey.org` hay `unsubscribe`/`2025` làm shortcut không?).
- Kiểm tra thiết kế **C1 (`Invariant Dual-View + Consistency Loss`)** có thực sự sạch 100% không rò rỉ khi chạy trên GPU T4 Kaggle trước khi code Version 2 & Notebook C1.
