# N05 — Đường biên ngưỡng đồng điểm và đối chứng xáo điểm (1.000 hoán vị)

## 1. Đường biên ngưỡng bảo toàn khối đồng điểm (đối chiếu vét cạn 100% khớp)
| Tập | LLM | Mức điểm (đỉnh khối đồng điểm; bão hòa ±20) | $B$ (1%) | TP cố định | TP thực tế ($z>0$) | TP tối đa theo điểm | TP lý tưởng $V$ | Khoảng cách thứ tự điểm | Khoảng cách chọn ngưỡng |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Nội bộ | Qwen | 77 (max 6; +20:0, -20:0) | 50 | 3296 | 3338 | 3361 | 3363 | 2 | 23 |
| Nội bộ | Gemma | 24 (max 115; +20:24, -20:115) | 60 | 3296 | 3325 | 3332 | 3363 | 31 | 7 |
| PhishPLENS | Qwen | 56 (max 3; +20:0, -20:0) | -26 | 278 | 318 | bất khả thi | 324 | n.a. | n.a. |
| PhishPLENS | Gemma | 23 (max 44; +20:13, -20:44) | -26 | 278 | 306 | bất khả thi | 324 | n.a. | n.a. |
| PhishVal v3 | Qwen | 62 (max 10; +20:0, -20:0) | 2 | 406 | 553 | 553 | 556 | 3 | 0 |
| PhishVal v3 | Gemma | 43 (max 109; +20:109, -20:15) | 2 | 406 | 544 | 556 | 556 | 0 | 12 |

## 2. Đối chứng xáo điểm trên $V$ (`1.000` hoán vị, seed `20261213`, giữ nguyên lượng cảnh báo tại $z>0$)
> **Lưu ý:** Hoán vị từng dòng phá cấu trúc cụm; cột tỷ lệ đuôi chỉ dùng mô tả khả năng phân hạng của điểm số trên $V$, không làm kiểm định ý nghĩa theo cụm.

| Tập | LLM | $|V|$ (dương / âm) | Cảnh báo $z>0$ | $\text{TP}_V$ quan sát | Xáo toàn $V$: TB ± SD (đuôi ≥ quan sát) | Xáo theo nguồn con: TB ± SD (đuôi ≥ quan sát) |
|---|---|---:|---:|---:|---|---|
| Nội bộ | Qwen | 150 (67 / 83) | 56 | **42** | 24.96 ± 2.93 (`0.0000`) | 32.66 ± 2.32 (`0.0000`) |
| Nội bộ | Gemma | 161 (67 / 94) | 33 | **29** | 13.79 ± 2.45 (`0.0000`) | 22.50 ± 2.02 (`0.0010`) |
| PhishPLENS | Qwen | 80 (46 / 34) | 54 | **40** | 31.09 ± 2.08 (`0.0000`) | 32.06 ± 1.97 (`0.0000`) |
| PhishPLENS | Gemma | 80 (46 / 34) | 29 | **28** | 16.68 ± 2.15 (`0.0000`) | 16.70 ± 2.09 (`0.0000`) |
| PhishVal v3 | Qwen | 168 (150 / 18) | 147 | **147** | 131.18 ± 1.34 (`0.0000`) | 137.27 ± 0.96 (`0.0000`) |
| PhishVal v3 | Gemma | 168 (150 / 18) | 138 | **138** | 123.17 ± 1.56 (`0.0000`) | 128.69 ± 1.14 (`0.0000`) |
