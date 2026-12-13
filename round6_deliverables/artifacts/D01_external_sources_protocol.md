# D01 — Biên bản kiểm kê và khóa hai nguồn dữ liệu ngoài (Round 6)

- **Thời điểm tạo:** `2026-12-13T11:12:01Z`
- **Trạng thái sử dụng dữ liệu:** Cả hai tập ngoài đã được đánh giá trong Round 5; mọi phân tích bổ sung của Round 6 trên hai tập này đều gắn nhãn **hồi cứu (retrospective)**.

## 1. Nguồn ngoài 1: PhishPLENS v1.0
- **Hồ sơ Zenodo:** https://zenodo.org/records/23579138 (`v1.0 (Oct 2026)`)
- **Tệp ZIP cục bộ:** `PhishPLENS.zip` (`13,148,767` bytes)
- **MD5:** `fb52a20ae6de88d8fd0487874977bfc3` (khớp mã công bố Zenodo: `True`; kiểm tra CRC toàn tệp: `PASS`)
- **SHA-256 ZIP:** `0074fea6e653a280ba826e4a1b635687b96ec3bfd0d9294fe60e20a0d6e9f83e`
- **Giải thích chênh lệch 755 vs 787:** Trang mô tả Zenodo ghi 787 thư (`495 university`, `181 private`, `111 crafted`). Tuy nhiên tệp ZIP cùng mã MD5 công bố chứa đúng **`755` tệp `.eml`** và 3 tệp CSV nhãn có tổng đúng **`755` bản ghi** (`labels_university.csv = 495`, `labels_private.csv = 149`, `labels_crafted.csv = 111`). Toàn bộ chênh lệch `32` thư nằm ở nhóm `private` (`181` trong mô tả so với `149` thực có trong ZIP). Chưa rõ nguyên nhân phía tác giả dữ liệu; **chính sách khóa bài báo giữ mẫu số quan sát `755` và không cộng 32 thư giả định**.
- **Phân bố nhãn 3 lớp & nhị phân:** `377` phishing (`label=1`), `246` ham (`label=0`), `132` spam (`label=0` khi gộp lớp âm, và tách riêng ham/spam ở phân tích độ nhạy `S03`). Lưu ý toàn bộ `111` thư `crafted` đều là `ham`.
- **Cấu trúc cụm (`600` cụm):** `288` cụm thuần âm (`363` thư), `299` cụm thuần dương (`358` thư), **`13` cụm hỗn hợp** (`34` thư: `19` dương, `15` âm).

### Bảng 1.1. Phân rã PhishPLENS theo nguồn con × lớp gốc
| Nguồn con | Lớp gốc (3-way) | Nhãn nhị phân | Số thư |
|---|---|---:|---:|
| `crafted` | `ham` | `0` | 111 |
| `private` | `ham` | `0` | 56 |
| `private` | `phishing` | `1` | 43 |
| `private` | `spam` | `0` | 50 |
| `university` | `ham` | `0` | 79 |
| `university` | `phishing` | `1` | 334 |
| `university` | `spam` | `0` | 82 |

### Kiểm định 3 cặp (6 dòng) xung đột nhãn cùng `text_sha256` ở PhishPLENS
- Trong 755 thư, có `40` dòng trùng `text_sha256` (thuộc cùng văn bản sau chuẩn hóa), trong đó có đúng **`3` cặp (6 dòng) mang nhãn nhị phân trái nhau** (`spam` vs `phishing`), và `4` nhóm xung đột theo `body_sha256`.
- **Nguyên nhân xác minh từ `.eml` gốc trong ZIP:** Ở cả 3 cặp, hai tệp `.eml` gốc **không giống nhau từng byte** (khác header/ngày gửi hoặc khác vài chục byte thẻ HTML), nhưng phần nội dung văn bản cốt lõi gần như hoặc hoàn toàn trùng nhau (cặp `private/EN/141.eml` vs `110.eml` có phần `text/plain` giống nhau 100%, 2.631/2.631 ký tự) nên sau chuẩn hóa HTML/header cho cùng `text_sha256`, trong khi người gán nhãn nguồn xếp một bản là `spam` và một bản là `phishing`. Vì vậy xung đột xuất phát từ **giao điểm giữa ranh giới nhãn nguồn (`spam` vs `phishing`) và phép chuẩn hóa bỏ header/HTML**.

| Cặp | File A (nhãn gốc) | File B (nhãn gốc) | Bytes gốc A / B | `Subject` giống | `From` giống | `Date` giống | Nhận xét thân thư gốc |
|---|---|---|---|---|---|---|---|
| 1 | `university/EN/459.eml` (`phishing`) | `university/EN/483.eml` (`spam`) | 15177 / 14755 | False | True | True | `p0:text/html(14177/14150,eq=False)` |
| 2 | `private/EN/110.eml` (`spam`) | `private/EN/141.eml` (`phishing`) | 6844 / 6850 | True | False | False | `p0:text/plain(2631/2631,eq=True); p1:text/html(2956/3073,eq=False)` |
| 3 | `private/EN/066.eml` (`spam`) | `private/EN/111.eml` (`phishing`) | 2739 / 2707 | True | True | False | `p0:text/html(945/945,eq=False)` |

## 2. Nguồn ngoài 2: PhishVal v3 (Phishing validation emails dataset v3)
- **Hồ sơ Zenodo:** https://zenodo.org/records/23954793 (`v3 (Nov 2026)`)
- **`Phishing_validation_emails_v3.csv`:** `378,741` bytes · MD5 `7047687b5a0040907f40b8728cfd3d68` · SHA-256 `d09536161bc6d0e94c98f6c9bb24c0c2898ba94bf28eed8f89367297276eb320`
- **`phishing_v3_metadata.csv`:** `119,412` bytes · MD5 `3b79f7817d7f9f631032689c506b3414` · SHA-256 `f1c10cd1dce580c7877ca450a2069007c561781b8d408da07ccd756f07a16732`
- **Thành phần nguồn (bắt buộc tách khi diễn giải):** `1.900 văn bản sinh từ 52 khuôn mẫu (generated_v3) + 100 liên lạc gốc (original_v1) tổng hợp từ lịch sử email và SMS theo hồ sơ Zenodo v3; không gọi cả 2.000 mẫu là email hộp thư thật.`
- **Phân bố nhãn & cụm (`72` cụm):**
  - `generated_v3`: `1.900` mẫu (`977` phishing, `923` safe) thuộc **`52` khuôn mẫu** (`52` cụm).
  - `original_v1`: `100` liên lạc gốc từ email & SMS (`23` phishing, `77` safe) gom thành **`20` cụm** theo độ tương đồng văn bản (`100/100` mẫu ngắn dưới 160 ký tự, trung vị `95` ký tự).
  - Độ thuần cụm tổng thể: `36` cụm thuần âm (`1000` mẫu), `36` cụm thuần dương (`1000` mẫu), `0` cụm hỗn hợp (`0` mẫu).

### Bảng 1.2. Phân rã PhishVal v3 theo nhóm nguồn × nhãn
| Nhóm nguồn | Nhãn (`1`=phish, `0`=safe) | Số mẫu | Số cụm |
|---|---:|---:|---:|
| `generated_v3` | `0` | 923 | 52 |
| `generated_v3` | `1` | 977 | 52 |
| `original_v1` | `0` | 77 | 20 |
| `original_v1` | `1` | 23 | 20 |
