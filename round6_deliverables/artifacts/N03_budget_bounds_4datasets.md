# N03 — Giới hạn sai số hai nhánh với cổng và quy tắc dự phòng cố định

- **Kiểm thử biên tự động:** `4/4` PASS (gồm $B < 0$, $B = 0$, tập thuần âm $N_1 = 0$ có dự phòng, không tách khối đồng điểm, đối chiếu vét cạn).

## Bảng giới hạn tại ngân sách $\alpha = 1\%$ theo email
| Tập | LLM | $N_0$ / $N_1$ | FP đóng + dự phòng | FN đóng + dự phòng | FP cho phép | Ngân sách còn $B$ | $\text{FPR}_{\min}$ lý tưởng | $\text{Recall}_{\max}$ lý tưởng | Khả thi FP 1% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Nội bộ | Qwen | 15,163 / 3,412 | 90 + 11 | 49 + 0 | 151 | **50** | 0.666% | 98.56% | Còn khả năng |
| Nội bộ | Gemma | 15,163 / 3,412 | 90 + 1 | 49 + 0 | 151 | **60** | 0.600% | 98.56% | Còn khả năng |
| PhishPLENS | Qwen | 378 / 377 | 29 + 0 | 53 + 0 | 3 | **-26** | 7.672% | 85.94% | **Bất khả thi** |
| PhishPLENS | Gemma | 378 / 377 | 29 + 0 | 53 + 0 | 3 | **-26** | 7.672% | 85.94% | **Bất khả thi** |
| PhishVal v3 | Qwen | 1,000 / 1,000 | 8 + 0 | 444 + 0 | 10 | **2** | 0.800% | 55.60% | Còn khả năng |
| PhishVal v3 | Gemma | 1,000 / 1,000 | 8 + 0 | 444 + 0 | 10 | **2** | 0.800% | 55.60% | Còn khả năng |
| 8-LLM âm (10.035) | Qwen | 10,035 / 0 | 123 + 0 | 0 + 0 | 100 | **-23** | 1.226% | n.a. | **Bất khả thi** |
| 8-LLM âm (10.035) | Gemma | 10,035 / 0 | 123 + 0 | 0 + 0 | 100 | **-23** | 1.226% | n.a. | **Bất khả thi** |
