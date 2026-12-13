# X04 — Kết quả kiểm định xác nhận ngoài mẫu trên nguồn mới `E-PhishLLM` (khóa TSA DigiCert trước tải)

- **Nguồn dữ liệu mới:** `E-PhishLLM` (Pajola et al., ACM CCS AISec 2025, CC BY 4.0) — chưa từng xuất hiện trong Round 1–5.
- **Bằng chứng dấu thời gian độc lập RFC 3161:** `http://timestamp.digicert.com` · `Time stamp: Dec 13 12:22:56 2026 GMT` · `openssl ts -verify`: **`True`** · SHA-256 tệp khóa: `2b0e9d2db56d5bc4657e1e9b0547886679f11af287257d5a3bd23489500f8fd3`.
- **Mẫu xác nhận khóa theo hash cụm:** `2,000` thư trên `1,999` cụm (`1,029` cụm thuần âm, `0` cụm hỗn hợp, `0` trùng lặp băm cục bộ; đa ngôn ngữ `en` / `it` / `de`...).
- **Kiểm định xác nhận chính H1 (`Qwen tách − C1 hai ngưỡng`):** $\Delta\text{Macro-F1} = +3.29$ điểm %, KTC 95% (`B = 50.000` cụm): `[+2.19, +4.40]` (`129` cụm bất đồng); $\Delta\text{FP} = -65$, $\Delta\text{FN} = -2$.
- **Chứng nhận ngân sách 1% theo cụm thuần âm (CP95 một phía $\le 1\%$):** `Qwen tách` = `KHÔNG ĐẠT` (`34/1029`, CP95 UB = `4.375%`); `C1 hai ngưỡng` = `KHÔNG ĐẠT` (`99/1029`, CP95 UB = `11.269%`). Kiểm định recall điều kiện tại ngân sách chung: `KHÔNG ĐỦ ĐIỀU KIỆN — công bố trung thực không đạt trần 1%`.

## Bảng ma trận nhầm lẫn và chứng nhận CP95 cụm trên `E-PhishLLM` (`2.000` thư)
| Chính sách khóa | TP | FP | TN | FN | FPR thư | FPR cụm thuần âm (CP95 UB) | Recall | Macro-F1 | Sai khác `Luật A` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `C1_0.072410` | 790 | 170 | 859 | 181 | 16.52% | 16.52% (`UB 18.54%`) | 81.36% | 82.43% | 67 |
| `C1_0.080839` | 788 | 161 | 868 | 183 | 15.65% | 15.65% (`UB 17.63%`) | 81.15% | 82.77% | 78 |
| `C1_0.231081` | 758 | 121 | 908 | 213 | 11.76% | 11.76% (`UB 13.54%`) | 78.06% | 83.21% | 148 |
| `Rule_A` | 805 | 222 | 807 | 166 | 21.57% | 21.57% (`UB 23.79%`) | 82.90% | 80.60% | 0 |
| `Qwen_Locked` | 805 | 222 | 807 | 166 | 21.57% | 21.57% (`UB 23.79%`) | 82.90% | 80.60% | 0 |
| `Gemma_Locked` | 805 | 222 | 807 | 166 | 21.57% | 21.57% (`UB 23.79%`) | 82.90% | 80.60% | 0 |
| `TwoThr_C1` | 739 | 99 | 930 | 232 | 9.62% | 9.62% (`UB 11.27%`) | 76.11% | 83.30% | 189 |
| `Qwen_Decoupled` | 741 | 34 | 995 | 230 | 3.30% | 3.30% (`UB 4.37%`) | 76.31% | 86.58% | 252 |
| `Gemma_Decoupled` | 749 | 32 | 997 | 222 | 3.11% | 3.11% (`UB 4.15%`) | 77.14% | 87.10% | 246 |
