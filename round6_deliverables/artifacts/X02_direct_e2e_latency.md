# X02 — Đo độ trễ đầu cuối trực tiếp từng email trên cùng 1 GPU (`batch = 1`, `C1 + LLM` cùng nạp VRAM, 0 lấy mẫu lại)

- **Phần cứng:** `NVIDIA L4` (`23.66 GB VRAM`), `batch_size = 1`, `torch.cuda.synchronize()` trước/sau mỗi thư, `co_resident_c1_plus_llm = True`, `zero_xai_resampling = True`.

| Đường chạy đo trực tiếp từng thư | Số thư (mở / tỷ lệ) | Trung bình (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Riêng nhánh mở: TB / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---|
| Nội bộ `Qwen` — chỉ phân loại | 1000 (9 / 0.90%) | **74.22** | 20.01 | 38.98 | **59.67** | 8259.6 | 5826.0 / 7427.5 |
| Nội bộ `Qwen` — kèm XAI trực tiếp | 1000 (9 / 0.90%) | **125.51** | 77.75 | 123.25 | **203.21** | 8259.6 | 5826.0 / 7427.5 |
| Nội bộ `Gemma` — chỉ phân loại | 1000 (9 / 0.90%) | **103.63** | 20.73 | 35.74 | **59.32** | 10401.9 | 9073.2 / 10125.2 |
| Nội bộ `Gemma` — kèm XAI trực tiếp | 1000 (9 / 0.90%) | **155.52** | 77.75 | 126.92 | **221.16** | 10401.9 | 9073.2 / 10125.2 |
| `E-PhishLLM` OOD `Qwen` — chỉ phân loại | 200 (31 / 15.50%) | **832.08** | 17.41 | 5480.19 | **5922.40** | 6158.4 | 5270.7 / 5972.7 |
