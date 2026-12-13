# N02 — Mệnh đề về miền điểm bị chặn và bộ kiểm thử biên

## Mệnh đề (Kiểm tra khả năng sinh đủ hai nhãn trước suy luận)
Xét bộ hiệu chuẩn Platt $p(z) = \sigma(az + b)$ với $z \in [L, U]$ ($L \le U$) và quy tắc quyết định nhị phân $\hat{y}(z) = \mathbb{I}[p(z) > \tau]$ với $\tau \in (0, 1)$. Đặt:
$$p_{\min} = \min\bigl(\sigma(aL+b),\, \sigma(aU+b)\bigr), \qquad p_{\max} = \max\bigl(\sigma(aL+b),\, \sigma(aU+b)\bigr).$$
Vì $\sigma(\cdot)$ đồng biến nghiêm ngặt và $z \mapsto az + b$ đơn điệu trên $[L, U]$:
1. Nếu $p_{\min} > \tau$ thì mọi ca hợp lệ $i \in V$ đều cho $\hat{y}_i = 1$ (tương đương tất định 100% với `Luật A` trên $V$; mọi sai khác toàn tập nếu có chỉ phát sinh từ nhánh dự phòng $O \setminus V$).
2. Nếu $p_{\max} \le \tau$ thì mọi ca hợp lệ $i \in V$ đều cho $\hat{y}_i = 0$ (kể cả dấu bằng $p_{\max} = \tau$ do quy tắc bất đẳng thức nghiêm ngặt `>`).
3. Khi $p_{\min} \le \tau < p_{\max}$, miền điểm cắt cho phép cả hai nhãn về mặt lý thuyết (dù một mẫu hữu hạn vẫn có thể rơi về một phía).

- **Kiểm thử biên tự động:** `12/12` PASS (gồm $a>0$, $a=0$, $a<0$, $\tau = p_{\min}$, $\tau = p_{\max}$, toàn bộ dự phòng $V=\emptyset$, phản ví dụ $a=1, b=0, \tau=0{,}5$).
- **Lưu ý phương pháp:** Chỉ lập luận trên miền điểm bị cắt `[-20, 20]` trong mã, không khôi phục điểm trước cắt từ giá trị bão hòa; không quy nguyên nhân nhân quả duy nhất cho $n=33$ khi chưa chạy đối chứng cỡ mẫu (`X01`).

## Xác minh thực nghiệm trên 4 tập dữ liệu
| Tập | LLM | $p_{\min}$ lý thuyết | $p_{\min}$ quan sát trên $V$ | $\tau_{\text{sys}}$ | $V$ / $FB$ | Sai khác `Luật A` trên $V$ | Sai khác `Luật A` toàn tập |
|---|---|---:|---:|---:|---:|---:|---:|
| Nội bộ | Qwen | `0.434757` | `0.455816` | `0.080839` | 150 / 13 | **0** | 1 |
| Nội bộ | Gemma | `0.545478` | `0.545478` | `0.080839` | 161 / 2 | **0** | 0 |
| PhishPLENS | Qwen | `0.434757` | `0.475184` | `0.080839` | 80 / 0 | **0** | 0 |
| PhishPLENS | Gemma | `0.545478` | `0.545478` | `0.080839` | 80 / 0 | **0** | 0 |
| PhishVal v3 | Qwen | `0.434757` | `0.491848` | `0.080839` | 168 / 0 | **0** | 0 |
| PhishVal v3 | Gemma | `0.545478` | `0.545478` | `0.080839` | 168 / 0 | **0** | 0 |
| 8-LLM âm (10.035) | Qwen | `0.434757` | `0.461799` | `0.080839` | 229 / 0 | **0** | 0 |
| 8-LLM âm (10.035) | Gemma | `0.545478` | `0.545478` | `0.080839` | 229 / 0 | **0** | 0 |
