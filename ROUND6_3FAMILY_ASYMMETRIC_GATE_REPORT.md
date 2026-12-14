# ROUND 6 — BÁO CÁO CHỐT 3 HỌ LLM ĐỘC LẬP & CỔNG BẤT ĐỐI XỨNG (PARETO 1%–5%)

> **Nguồn xác minh 100% từ đĩa:** [`round6_protocol_lock.json`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round6_outputs/round6_protocol_lock.json) (`sha256 = c991489470383a92...`) · [`round6_complete_verified_report.json`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round6_outputs/round6_complete_verified_report.json)  
> **Hình camera-ready (300 DPI PNG + Vector PDF):** [`fig5_round6_3family_asymmetric_pareto.png`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round6_outputs/figures/fig5_round6_3family_asymmetric_pareto.png) · [`fig5_round6_3family_asymmetric_pareto.pdf`](file:///C:/dev/iot-hoc/tai-lieu-truong/02-hoc-may-cho-bao-mat/c2_c3_final_on_c1/round6_outputs/figures/fig5_round6_3family_asymmetric_pareto.pdf)  
> **Tài nguyên Colab Pro:** Chạy trên cùng phần cứng **`NVIDIA L4` (23,7 GB)** như Round 5; tổng chi phí `5,29 CU` (`3,18 + 2,11 CU`; số dư còn `206,03 CU`; `Active assignments: 0`).

---

## 1. Đủ 3 họ LLM độc lập đời mới (2025–2026) — cùng lượng tử NF4 4-bit, cùng GPU NVIDIA L4

| Họ LLM (Khu vực) | Checkpoint HuggingFace | Cỡ | Tỷ lệ hợp lệ Round 6 | Độ trễ `batch=1` trên `NVIDIA L4` (`n=50`, `cuda.synchronize()`) | Platt `val_c2_dev` (`n=32–33`) |
|---|---|---:|---:|---:|---|
| **Alibaba (Trung Quốc)** | `Qwen/Qwen3.5-9B` | 9B | `875/878` (`99,66%`) | `5.939,8 ms` (`p50 5.596`, `p99 10.122`) | Sập (`a=0,0297`, `ℓ*=-93,1`) → `Rule A` |
| **Google (Mỹ)** | `google/gemma-4-12B-it` | 12B | `1.247/1.247` (`100,00%`) | `8.776,2 ms` (`p50 8.343`, `p99 14.698`) | Sập (`a=0,0078`, `ℓ*=-354,3`) → `Rule A` |
| **Mistral AI (Châu Âu — MỚI)** | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | 8B | `1.888/1.945` (`97,07%`) | **`5.351,1 ms`** (`p50 5.172`, `p99 7.241`) — **NHANH NHẤT** | **Sập (`a=0,0077`, `ℓ*=-351,6`, `min p2=0,5306`) → `Rule A`** |

→ **Chứng minh xuyên 3 họ kiến trúc độc lập:**
1. Hiện tượng **Platt collapse** (fit trên tập mở nhỏ rồi dùng chung ngưỡng `τ_sys = 0,080839` làm vô hiệu hóa LLM) xảy ra **100% ở cả 3/3 họ LLM**.
2. Khi **tách ngưỡng (`Decoupled: closed τ=0,080839 | open logit>0`)**, **`Ministral-3-8B` đạt Macro-F1 cao nhất trong cả 3 họ trên 3/4 tập đánh giá** đồng thời có độ trễ thấp nhất (`5,35 s` vs `5,94 s` Qwen và `8,78 s` Gemma).

---

## 2. Kết quả chi tiết trên 4 tập đánh giá (tất cả ngưỡng khớp thuần trên `val_c2_dev`, 0% rò rỉ)

### 2.1. Track A Test nội bộ (`18.575` email, `12.614` cụm)
- **Trên `145` ca mở chung `G4_1pct`:** Raw ROC-AUC `C1 = 0,6202` vs **`Qwen = 0,8147`**, **`Ministral-3 = 0,7915`**, `Gemma-4 = 0,7132`.

| Cổng (khớp `val_c2_dev`) | Tỷ lệ mở | `Two-Thr C1` (0-LLM) FPR / MF1 | `Qwen3.5-9B` FPR / MF1 | `Gemma-4-12B` FPR / MF1 | **`Ministral-3-8B`** FPR / MF1 |
|---|---:|---:|---:|---:|---:|
| `G4_1pct` | `0,88%` | `0,94%` / `98,09%` | `0,76%` / `98,31%` | `0,63%` / `98,37%` | **`0,65%` / `98,40%`** *(p=0,005–0,008 vs 2Thr)* |
| `G4_2pct` | `1,35%` | `0,92%` / `98,12%` | `0,74%` / `98,23%` | `0,57%` / `98,29%` | `0,61%` / `98,32%` |
| `G4_3pct` | `2,07%` | `0,92%` / `98,12%` | `0,74%` / `98,10%` | `0,52%` / `98,11%` | `0,60%` / `98,15%` |
| `G4_5pct` (đối xứng) | `3,60%` | `0,92%` / `98,12%` | `0,77%` / `97,86%` | `0,52%` / `97,69%` | `0,63%` / `97,80%` |
| `Asym_Pos10` (bất đối xứng) | `1,15%` | `0,92%` / `98,12%` | `0,72%` / `98,23%` | `0,56%` / `98,28%` | **`0,59%` / `98,31%`** |
| `Asym_Pos20` (bất đối xứng) | `2,22%` | `0,92%` / `98,12%` | `0,63%` / `97,97%` | `0,46%` / `97,75%` | `0,50%` / `97,91%` |
| **`Asym_Pos30` (bất đối xứng)** | **`3,18%`** | `0,92%` / `98,12%` | **`0,59%`** / `97,72%` | **`0,41%`** / `97,30%` | **`0,46%`** / `97,60%` |

- **Ý nghĩa khoa học cực rõ (trả lời thẳng câu bắt bẻ "tại sao 1%?"):**
  - Trong miền quen thuộc (`test`), **`G4_1pct` / `Asym_Pos10` (`0,88%–1,15%`) chính là đỉnh tối ưu Macro-F1 (`98,31%–98,40%`)** — không phải chọn đại! Mở rộng hơn nữa cắt FPR cực mạnh (`0,41%–0,59%`, `p = 0,0002`) nhưng bắt đầu đánh đổi Recall vì LLM 0-finetune thận trọng hơn C1 trên thư quen.
  - Ở **cùng mức chi phí thấp hơn** (`Asym_Pos30: 3,18%` < `G4_5pct: 3,60%`), Cổng Bất Đối Xứng cắt Row-FPR sâu hơn hẳn Cổng Đối Xứng trên cả 3 họ (`p = 0,0002–0,0006`).
- **Nhóm siêu khó `private_manual` (`182` thư sạch):** `C1@081` báo nhầm `28` ca (`15,38%`); `G4_1pct` (`7` mở) chỉ hạ được về `22–23` ca; **`Asym_Pos30` chỉ mở `23` ca (bằng nửa `G4_5pct` `47` ca) nhưng cắt báo nhầm xuống `15` ca (`8,24%` Gemma) / `16` ca (`8,79%` Ministral) / `17` ca (`9,34%` Qwen)**.

---

### 2.2. `unseen_8llm_ham` (`10.035` thư sạch tách tuyệt đối cả 5 vai trò) — PHÁ VỠ SÀN BÁO NHẦM `> 1%`!

| Cổng | Tỷ lệ mở | `Two-Thr C1` FPR | `Qwen3.5-9B` FPR | **`Gemma-4-12B` FPR** | **`Ministral-3-8B` FPR** |
|---|---:|---:|---:|---:|---:|
| `G4_1pct` *(sàn đóng cũ `1,23%`)* | `2,28%` | `2,04%` | `1,88%` | `1,47%` | `1,62%` |
| `G4_5pct` *(đối xứng — tốn nhất)* | `4,13%` | `2,01%` | `1,79%` | `1,05%` *(vẫn > 1%!)* | `1,32%` *(vẫn > 1%!)* |
| `Asym_Pos20` *(bất đối xứng)* | `2,73%` | `2,01%` | `1,59%` | `1,06%` | `1,27%` |
| **`Asym_Pos30` *(bất đối xứng)*** | **`2,89%`** | `2,01%` | `1,50%` | **`0,92% ≤ 1%`** | `1,14%` |
| **`Asym_Pos50` *(bất đối xứng)*** | **`3,19%`** | `2,01%` | **`1,33%`** | **`0,68% ≤ 1%`** | **`0,92% ≤ 1%`** |

→ **Bước ngoặt thực nghiệm:** Mọi cổng đối xứng (`G4_1pct → 5pct`, tốn tới `4,13%`) đều **thất bại** dưới trần `1%` vì bị khóa bởi sàn nhánh đóng. Chỉ cần **`Asym_Pos30–Pos50` (`2,89%–3,19%` — ít tốn GPU hơn `G4_5pct`!)**, cả **`Gemma-4` (`0,68%`, `p=0,0002`)** và **`Ministral-3-8B` (`0,92%`, `p=0,0002`)** đều **phá vỡ sàn nhánh đóng và kéo tổng FPR xuống dưới ngân sách `1,0%`**!

---

### 2.3. Hai bộ đề thi mù thực tế cuối 2026 (`PhishPLENS 755` & `PhishVal v3 2.000`)

**A. `PhishPLENS` (`755` `.eml` đại học thật, đa ngữ Ba Lan + Anh, `600` cụm):**
- Trên `74` ca mở chung `G4_1pct`: Raw AUC `C1 = 0,4548` vs **`Gemma-4 = 0,8489`**, **`Ministral-3 = 0,7868`**, **`Qwen = 0,7739`**.

| Cổng | Tỷ lệ mở | `Two-Thr C1` FPR / MF1 | `Qwen3.5-9B` FPR / MF1 | `Gemma-4-12B` FPR / MF1 | **`Ministral-3-8B`** FPR / MF1 |
|---|---:|---:|---:|---:|---:|
| `G4_1pct` | `10,60%` | `14,02%` / `84,23%` | `11,38%` / `86,48%` | `7,94%` / `86,58%` | `9,52%` / `86,33%` *(p=0,004 vs 2Thr)* |
| `G4_3pct` | `16,16%` | `14,02%` / `84,23%` | `10,32%` / `86,74%` | `5,82%` / `87,09%` | `7,67%` / `86,98%` |
| **`G4_5pct` *(đỉnh MF1)*** | **`18,15%`** | `14,02%` / `84,23%` | `10,05%` / `87,14%` | `5,56%` / `87,08%` | **`7,41%` / `87,25%`** *(+3,01 pp vs 2Thr)* |
| **`Asym_Pos30` *(đỉnh cắt FPR)*** | **`17,75%`** | `14,02%` / `84,23%` | `9,52%` / `86,20%` | **`4,76%`** / `86,25%` | **`6,61%` / `86,69%`** *(p=0,008 vs 2Thr)* |
| `Asym_Pos50` *(quá tay → lộ tradeoff)* | `30,20%` | `14,02%` / `84,23%` | `8,99%` / `84,84%` | `3,70%` / `83,16%` | `5,56%` / `84,48%` |

**B. `PhishVal v3` (`2.000` thư tiếng Anh, `72` cụm):**
- Trên `167` ca mở chung `G4_1pct`: Raw AUC `C1 = 0,6040` vs **`Ministral-3 = 1,0000`**, **`Gemma-4 = 1,0000`**, **`Qwen = 0,9901`**!
- `G4_1pct` (`8,40%` open): cả 3 họ kéo FPR về **`0,80% ≤ 1%`** (`Two-Thr C1 = 1,60%`); Macro-F1 **`Ministral-3 = 76,27%`** (`+4,95 pp, p=0,0002`), `Qwen = 76,10%`, `Gemma = 75,57%`.
- **`G4_5pct` (`13,50%` open):** cả 3 họ kéo FPR về **`0,50%`**, Macro-F1 nhảy lên **`77,62%` (`Ministral-3`)** / `77,51%` (`Qwen`) / `76,70%` (`Gemma`)!
- **`Asym_Pos30` (`12,95%` open):** cả 3 họ kéo FPR xuống sát đáy **`0,30%`** (giảm `5,3×` so với `Two-Thr C1 1,50%`!), Macro-F1 `76,45%` (`Ministral-3`, `+5,88 pp, p=0,0002`).

---

## 3. Khung trả lời hội đồng "không thể bắt bẻ" về tỷ lệ mở cổng (thay thế câu trả lời cũ về 1%)

Thay vì cố bảo vệ cứng 1 con số `1%`, trình bày **3 chế độ vận hành đã chứng minh bằng đường cong Pareto trên 3 họ LLM**:
1. **Chế độ Tốc độ cao trong miền (`G4_1pct` / `Asym_Pos10` — `0,9%–1,2%` mở cổng):** `p99 = 59 ms`, đạt đỉnh Macro-F1 nội bộ **`98,40%`** (`Ministral-3-8B`). Thực nghiệm chứng minh mở rộng thêm trên miền quen sẽ giảm FPR nhưng bắt đầu đánh đổi Recall.
2. **Chế độ Cân bằng đa miền (`G4_3pct–G4_5pct` — `2%–3,6%` nội bộ, tự giãn `13%–18%` khi ra OOD):** trên dữ liệu thực tế hoàn toàn mới (`PhishPLENS`, `PhishVal v3`), mở rộng đối xứng giúp **tăng đồng thời cả Recall lẫn giảm FPR** (`Ministral-3-8B` đạt đỉnh `87,25%` và `77,62%`).
3. **Chế độ Siêu chống báo nhầm (`Asym_Pos30–Pos50` — chỉ duyệt lại nhóm bị Tầng 1 gắn cờ Lừa):** chi phí nhỏ (`2,9%–3,2%` trên `unseen_8llm_ham`) nhưng **phá vỡ sàn báo nhầm `1%` mà cổng đối xứng không làm nổi** (`Gemma 0,68%`, `Ministral 0,92%`), đồng thời cắt FPR trên `PhishPLENS` xuống `4,76%–6,61%` và `PhishVal v3` xuống `0,30%`.
