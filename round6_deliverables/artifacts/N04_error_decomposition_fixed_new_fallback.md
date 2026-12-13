# N04 — Phân rã lỗi sửa được, lỗi gây mới và phần do dự phòng

Đối chứng triển khai không LLM là `C1 hai ngưỡng` (nhánh đóng `0,080839`, nhánh mở `0,5`). Đối chứng chẩn đoán dùng cùng mặt nạ hợp lệ của LLM được tách riêng và **không** được gọi là hệ thống miễn chi phí.

## Bảng phân rã theo nhánh và theo nhãn (so với `C1 hai ngưỡng`)
| Tập | LLM | Nhánh $V$: Sửa FP / Mới FP / Sửa FN / Mới FN | Nhánh dự phòng $FB$: $\Delta$FP / $\Delta$FN | Tổng sửa / Tổng mới (Giảm ròng) | Khớp ma trận |
|---|---|---|---:|---:|:---:|
| Nội bộ | Qwen | `-38 / +7` FP ; `-12 / +14` FN | `+4` / `+0` | **50 / 25** (`+25`) | OK |
| Nội bộ | Gemma | `-51 / +4` FP ; `-8 / +23` FN | `+0` / `+0` | **59 / 27** (`+32`) | OK |
| PhishPLENS | Qwen | `-11 / +1` FP ; `-12 / +5` FN | `+0` / `+0` | **23 / 6** (`+17`) | OK |
| PhishPLENS | Gemma | `-23 / +0` FP ; `-8 / +13` FN | `+0` / `+0` | **31 / 13** (`+18`) | OK |
| PhishVal v3 | Qwen | `-8 / +0` FP ; `-76 / +2` FN | `+0` / `+0` | **84 / 2** (`+82`) | OK |
| PhishVal v3 | Gemma | `-8 / +0` FP ; `-68 / +3` FN | `+0` / `+0` | **76 / 3** (`+73`) | OK |
| 8-LLM âm (10.035) | Qwen | `-58 / +42` FP ; `-0 / +0` FN | `+0` / `+0` | **58 / 42** (`+16`) | OK |
| 8-LLM âm (10.035) | Gemma | `-74 / +16` FP ; `-0 / +0` FN | `+0` / `+0` | **74 / 16** (`+58`) | OK |
