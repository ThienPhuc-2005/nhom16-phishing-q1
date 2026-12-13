# Đề nghị phản biện độc lập kế hoạch nghiên cứu Round 6 của Nhóm 16

**Bản ngày 13/12/2026.** Chủ đề là phát hiện email phishing bằng một bộ phân loại nhanh kết hợp LLM. Tài liệu này tự chứa đề bài, bằng chứng tổng hợp, kế hoạch và yêu cầu phản biện. Không cần quyền truy cập thư mục nghiên cứu để đánh giá logic.

## 1. Yêu cầu dành cho Gemini

Hãy đóng vai phản biện phương pháp nghiên cứu học máy cho bảo mật. Đánh giá xem kế hoạch dưới đây có làm tăng giá trị khoa học và độ tin cậy của bài hay không. Hãy tìm trường hợp khiến lập luận của nhóm sai. Phân biệt công việc dự kiến với bằng chứng đã có. Không suy diễn rằng đã đọc mã, xem dữ liệu gốc hay chạy kiểm định nếu chỉ có tài liệu này.

Đề nghị trả lời bằng tiếng Việt theo sáu phần.

1. **Phán quyết về kế hoạch.** Nên triển khai, cần sửa lớn hay cần đổi câu hỏi nghiên cứu? Chỉ ra một lý do có thể khiến bài bị từ chối ngay cả khi nhóm làm xong mọi việc.
2. **Bảng chấm năm tiêu chí.** Chấm bằng chứng hiện tại từ 0 đến 10 nếu đủ thông tin. Đánh giá riêng bằng chứng còn thiếu và khoảng điểm khả dĩ sau P0 + P1, có nêu giả định. Đừng cộng điểm cho số lượng việc. Nếu thiếu căn cứ, ghi “chưa chấm được”. Không dùng điểm dự kiến làm điểm đã đạt.
3. **Kiểm tra tính mới.** Chọn tối thiểu hai đối thủ học thuật gần nhất. Xác định điều đã biết, điều có thể mới và phép thử phân biệt. Nếu có truy cập web, tra cứu bổ sung và dẫn nguồn gốc kèm vị trí. Ghi rõ tài liệu chưa kiểm được.
4. **Kiểm tra định lượng.** Tự tính ít nhất một ví dụ về miền điểm, một ví dụ về giới hạn FP/FN và một ví dụ về tác dụng dự phòng. Phản biện cách lấy mẫu lại, đối chứng, chọn ngưỡng, sự phụ thuộc theo cụm và tính hợp lệ của suy luận ngoài miền.
5. **Bảng sửa theo mã việc.** Với từng sửa đổi quan trọng, ghi mức nghiêm trọng, mã, bằng chứng, cách sửa, tiêu chí nghiệm thu, ngân sách giờ và việc có thể bỏ. Chỉ rõ phụ thuộc sai nếu có. Cho một phương án khi chỉ còn 40 giờ công và không có GPU.
6. **Kết luận được phép viết.** Đề xuất 3 câu có thể dùng ngay, 3 câu cần rút, 1 thí nghiệm giá trị nhất nếu có thêm nguồn lực và điều kiện cụ thể để chuyển từ phản biện nội bộ sang nộp bài.

| Mã | Tiêu chí | Trọng số | Câu hỏi khi chấm |
|---|---|---:|---|
| TM | Tính mới và giá trị khoa học | 20% | Phân tích thay đổi được quyết định thiết kế nào so với cách đã có? |
| PP | Phương pháp và kiểm soát dữ liệu | 25% | Chia cụm, xuất xứ, loại trùng và thứ tự khóa có đủ sức bảo vệ kết luận? |
| TN | Thực nghiệm và thống kê | 25% | Có đối chứng cạnh tranh, bất định và cách kiểm tra kết quả bất lợi? |
| KL | Độ chính xác của kết luận | 15% | Mỗi câu có đúng đơn vị, phạm vi, mẫu số và giới hạn suy luận? |
| BT | Mức hoàn thiện bản thảo | 15% | Có đủ nội dung, hình, mã và tài liệu tái lập để phản biện? |

Điểm tổng bằng tổng điểm từng tiêu chí nhân trọng số nếu đã chấm đủ năm mục. Đây là khung tự đánh giá của nhóm. Phân hạng tạp chí không quy định một mức điểm như vậy.

## 2. Câu hỏi và phạm vi

**Câu hỏi chính.** Với một bộ định tuyến đã cố định, LLM thay đổi bao nhiêu quyết định đúng và sai so với một quy tắc không gọi LLM? Khi ngân sách báo nhầm theo email là 1%, điều gì còn có thể cải thiện bằng cách thay ngưỡng của LLM?

Đóng góp dự kiến là một quy trình kiểm tra có thể tái lập gồm ba bước. Trước khi suy luận, kiểm tra miền điểm có cho phép hai nhãn hay không. Sau khi có nhãn tham chiếu, tính phần sai số không thể sửa nếu chỉ đổi quyết định của LLM. Sau đó, so mức tối đa đạt được bằng một ngưỡng trên dãy điểm thực với kết quả đã khóa và đếm cả lỗi sửa được lẫn lỗi mới.

Các bất đẳng thức và phép đếm riêng lẻ đều đơn giản. Tính mới của việc kết hợp chúng và khả năng giúp lựa chọn biện pháp khắc phục là giả thuyết cần phản biện. Nếu tài liệu gần nhất đã giải quyết cùng câu hỏi, thu hẹp bài thành nghiên cứu thực nghiệm tái lập hoặc thay đổi câu hỏi trước khi viết tiếp.

### Hệ thống và đối chứng

- **C1** dùng XLM-RoBERTa và 16 đặc trưng từ văn bản. Bộ định tuyến G4 quyết định gửi lên tầng hai (mở) hay giữ ở tầng đầu (đóng). Ngưỡng cổng 0,07666882867847398, mở khi điểm lớn hơn hoặc bằng ngưỡng. Không đưa trực tiếp trường nguồn vào mô hình. Văn bản vẫn có thể chứa dấu hiệu nhận diện nguồn.
- **Nhánh đóng** giữ dự đoán C1 với ngưỡng τ = 0,08083929121494293. Quy tắc phân loại là điểm lớn hơn ngưỡng mới báo phishing. **Dự phòng** cũng dùng C1 tại τ nếu chọn chuyển nhưng đầu ra tầng hai không hợp lệ. Khi tính dưới đây, cờ hợp lệ chỉ có ý nghĩa trên thư được chuyển.
- **Luật A** gắn cờ mọi thư mở. **C1 hai ngưỡng** dùng τ nếu đóng, 0,5 nếu mở. Cả hai không cần LLM. **C1 đơn** dùng riêng một ngưỡng cho mọi thư. Công bố cả ba ngưỡng tham chiếu 0,072410, 0,080839 và 0,231081. Không lấy ngưỡng tốt nhất sau khi xem từng tập rồi gọi là cấu hình khóa.
- **Qwen3.5-9B và Gemma-4-12B-it** chạy lượng tử hóa 4 bit. Bản dùng ngưỡng chung áp dụng Platt với τ. Bản tách ngưỡng dùng hiệu logit z > 0 khi hợp lệ. Phiên bản B đổi ngưỡng C1 ở nhánh đóng và dự phòng sang 0,231081. Trên hai tập ngoài đã có 12 cấu hình cố định, gồm ba C1 đơn, luật A, hai bản Platt, hai C1 hai ngưỡng và bốn bản LLM tách ngưỡng.
- **Hạn chế bằng chứng.** Nhóm từng xem test nội bộ trước Round 5. Tệp khóa có cấu hình, số đếm nhãn và mã băm. Không có bằng chứng độc lập về tiền đăng ký công khai. Cả hai tập ngoài hiện đã được xem. Mọi phân tích mới của Round 6 trên chúng đều là hồi cứu. X04 cần một nguồn mới nếu muốn kiểm định xác nhận.

## 3. Dữ liệu và kết quả đã có

Nhãn dương là phishing. Nhãn âm gồm tất cả thư còn lại theo quy tắc từng nguồn. Tính FPR = FP/(FP+TN), recall = TP/(TP+FN), Macro-F1 = TP/(2TP+FP+FN) + TN/(2TN+FP+FN). Một cụm thuần âm bị tính báo nhầm nếu có ít nhất một thư âm bị gắn cờ. FPR cụm thuần âm dùng mẫu số là số cụm thuần âm. Cụm hỗn hợp cần bảng riêng.

| Tập | Tổng | Dương | Âm | Cụm | Mở | Qwen hợp lệ | Gemma hợp lệ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nội bộ | 18.575 | 3.412 | 15.163 | 12.614 | 163 | 150 | 161 |
| PhishPLENS | 755 | 377 | 378 | 600 | 80 | 80 | 80 |
| PhishVal v3 | 2.000 | 1.000 | 1.000 | 72 | 168 | 168 | 168 |
| 8-LLM âm tách khỏi 5 vai trò | 10.035 | 0 | 10.035 | 9.696 | 229 | 229 | 229 |

**PhishPLENS.** [Zenodo v1.0](https://zenodo.org/records/23579138) mô tả 787 thư, gồm 495 university, 181 private và 111 crafted. Tệp ZIP tại máy có MD5 `fb52a20ae6de88d8fd0487874977bfc3` trùng mã công bố. Kiểm tra CRC thành công. Bên trong có 755 EML và ba CSV cùng ghi 755 nhãn, gồm 495, 149 và 111 thư tương ứng. Theo lớp là 377 phishing, 132 spam, 246 ham. Chênh lệch 32 nằm ở số lượng private trong mô tả so với tệp. Chưa rõ nguyên nhân. Không thêm 32 thư giả định vào mẫu số. Cả 111 thư soạn đều là ham. Tách chúng ra, FPR PhishPLENS còn 52/267 với C1 hai ngưỡng, 42/267 với Qwen và 29/267 với Gemma. Ba cặp cùng văn bản chuẩn hóa có nhãn trái nhau. Chưa biết nguyên nhân nằm ở nhãn hay quá trình chuẩn hóa.

**PhishVal.** [Zenodo v3](https://zenodo.org/records/23954793) mô tả 1.900 văn bản sinh từ 52 khuôn và 100 liên lạc gốc từ email, SMS. Hai CSV khớp MD5 công bố. Hai LLM tách ngưỡng đều có 4 FP trong 77 mẫu âm gốc và 4 FP trong 923 mẫu âm sinh. Tám FP gộp nằm trong 3/36 cụm âm. Các mẫu gốc được nhóm thành 20 cụm bằng độ tương đồng, mẫu sinh nhóm theo khuôn.

**Kiểm tra dữ liệu nội bộ.** Năm vai trò Track A theo thứ tự train, val_dev, val_cal_c1, val_c2_tune và test có 74.646, 11.632, 11.971, 6.827 và 18.575 dòng. Trong 11.202 thư âm bổ sung, 284 trùng cụm với val_c2_tune và 883 với test. Giữ 10.035 cho phép kiểm nghiêm ngặt. Tệp kết quả ghi nhận 0 giao cụm với ba vai trò đầu. Băm toàn văn tập tham chiếu có 134.853 dòng, phần băm thân thư chưa bao phủ đầy đủ tập bổ sung. Không tự suy ra số thân thư đã băm khi chưa có kiểm kê.

### Các ma trận nhầm lẫn để tự tính lại

Các dòng có chữ B dùng ngưỡng C1 0,231081 ở nhánh đóng. Số đo áp dụng cho toàn bộ tập tương ứng. Kết quả nội bộ là hồi cứu đối với những quy tắc tách ngưỡng.


| Tập | Cấu hình | TP | FP | TN | FN |
|---|---|---|---|---|---|
| Nội bộ | C1 0,072410 | 3358 | 169 | 14994 | 54 |
| Nội bộ | C1 0,080839 | 3356 | 166 | 14997 | 56 |
| Nội bộ | C1 0,231081 | 3346 | 147 | 15016 | 66 |
| Nội bộ | Mở là dương | 3363 | 185 | 14978 | 49 |
| Nội bộ | Qwen chung | 3363 | 184 | 14979 | 49 |
| Nội bộ | Gemma chung | 3363 | 185 | 14978 | 49 |
| Nội bộ | C1 hai ngưỡng | 3340 | 142 | 15021 | 72 |
| Nội bộ | Qwen tách | 3338 | 115 | 15048 | 74 |
| Nội bộ | Gemma tách | 3325 | 95 | 15068 | 87 |
| PhishPLENS | C1 0,072410 | 325 | 59 | 319 | 52 |
| PhishPLENS | C1 0,080839 | 322 | 58 | 320 | 55 |
| PhishPLENS | C1 0,231081 | 317 | 55 | 323 | 60 |
| PhishPLENS | Mở là dương | 324 | 63 | 315 | 53 |
| PhishPLENS | Qwen chung | 324 | 63 | 315 | 53 |
| PhishPLENS | Gemma chung | 324 | 63 | 315 | 53 |
| PhishPLENS | C1 hai ngưỡng | 311 | 53 | 325 | 66 |
| PhishPLENS | Qwen tách | 318 | 43 | 335 | 59 |
| PhishPLENS | Gemma tách | 306 | 30 | 348 | 71 |
| PhishPLENS | C1 hai ngưỡng B | 311 | 53 | 325 | 66 |
| PhishPLENS | Qwen tách B | 318 | 43 | 335 | 59 |
| PhishPLENS | Gemma tách B | 306 | 30 | 348 | 71 |
| PhishVal v3 | C1 0,072410 | 561 | 25 | 975 | 439 |
| PhishVal v3 | C1 0,080839 | 551 | 24 | 976 | 449 |
| PhishVal v3 | C1 0,231081 | 508 | 18 | 982 | 492 |
| PhishVal v3 | Mở là dương | 556 | 26 | 974 | 444 |
| PhishVal v3 | Qwen chung | 556 | 26 | 974 | 444 |
| PhishVal v3 | Gemma chung | 556 | 26 | 974 | 444 |
| PhishVal v3 | C1 hai ngưỡng | 479 | 16 | 984 | 521 |
| PhishVal v3 | Qwen tách | 553 | 8 | 992 | 447 |
| PhishVal v3 | Gemma tách | 544 | 8 | 992 | 456 |
| PhishVal v3 | C1 hai ngưỡng B | 466 | 15 | 985 | 534 |
| PhishVal v3 | Qwen tách B | 540 | 7 | 993 | 460 |
| PhishVal v3 | Gemma tách B | 531 | 7 | 993 | 469 |

### Khoảng bất định và kết quả nhạy với đối chứng

Phép tính kiểm tra độc lập trước khi lập kế hoạch dùng bootstrap ghép cặp theo cụm, chia hai tầng gồm cụm có ít nhất một dương và cụm thuần âm, lấy lại có hoàn lại số cụm ban đầu của từng tầng. Các hệ thống dùng cùng lượt rút. Khoảng phân vị hai phía 95%, seed 20261213, 20.000 lượt mỗi tập ngoài, 10.000 lượt nội bộ. Khoảng dưới đây chưa hiệu chỉnh đa so sánh, chỉ phản ánh biến thiên lấy mẫu có điều kiện theo tập. Không có dữ liệu từng cụm trong tài liệu này để dựng lại khoảng.

| Tập và đối chứng | Mô hình tách ngưỡng | Δ Macro-F1, điểm phần trăm | Khoảng 95% |
|---|---|---:|---|
| PhishPLENS, C1 hai ngưỡng | Qwen | +2,25 | +0,91 đến +3,68 |
| PhishPLENS, C1 hai ngưỡng | Gemma | +2,35 | +0,59 đến +4,13 |
| PhishPLENS, C1 đơn 0,072410 | Qwen | +1,19 | −0,13 đến +2,54 |
| PhishPLENS, C1 đơn 0,072410 | Gemma | +1,28 | −0,61 đến +3,20 |
| PhishVal, C1 hai ngưỡng | Qwen | +4,78 | +2,85 đến +6,96 |
| PhishVal, C1 hai ngưỡng | Gemma | +4,25 | +2,45 đến +6,38 |
| PhishVal, C1 đơn 0,072410 | Qwen | +0,34 | −0,72 đến +1,55 |
| PhishVal, C1 đơn 0,072410 | Gemma | −0,19 | −1,55 đến +1,19 |

Trên PhishPLENS, khi so với C1 hai ngưỡng, Δ recall Qwen là +1,86 điểm phần trăm [−0,26 đến +4,03], Gemma là −1,33 [−3,89 đến +1,08]. Trên PhishVal, FPR của hai mô hình tách ngưỡng đều là 0,80%, khoảng bootstrap xấp xỉ 0 đến 1,96%. Chỉ ba cụm âm có FP nên cần cảnh báo về độ ổn định khi diễn giải phần đuôi.

## 4. Phân tích đề xuất và các phép thử sơ bộ

Những phép tính dưới đây sử dụng dữ liệu đã quan sát. Chúng minh họa tính khả thi. Công việc còn lại gồm kiểm thử độc lập, rà văn liệu, phân tích độ nhạy và hoàn thiện bản thảo.

### N02. Phân biệt lỗi thiết kế với lỗi phân loại

Với z nằm trong [L,U], xác suất p = sigmoid(a·z+b). Đặt p_min và p_max là giá trị nhỏ hơn và lớn hơn của hai đầu mút sigmoid(a·L+b) và sigmoid(a·U+b). Bộ phân loại dùng p > τ. Nếu p_min > τ thì mọi ca hợp lệ đều dương. Nếu p_max ≤ τ thì mọi ca hợp lệ đều âm. Trường hợp còn lại, miền lý thuyết cho phép cả hai nhãn, nhưng một mẫu thực tế vẫn có thể chỉ có một nhãn dự đoán.

Mã giới hạn z trong [−20,20]. Qwen dùng a = 0,0296590441 và b = 0,3307117781. Gemma dùng a = 0,0078167924 và b = 0,3387540026. Ngưỡng chung τ gần 0,080839. Hai cực tiểu lần lượt xấp xỉ 0,4348 và 0,5455. Việc mô hình khớp luật A trên 2.755 email ngoài khi mọi kết quả hợp lệ là điều tiên liệu được. Nội bộ, Qwen khác luật A ở 1 dòng do dự phòng, Gemma khác 0 dòng. Không coi sự khớp này là hai phát hiện độc lập về năng lực LLM.

Kiểm thử phải có a = 0, a âm, ngưỡng trùng đầu mút, mọi thư bị dự phòng và phản ví dụ a = 1, b = 0, τ = 0,5. Chỉ lập luận trên điểm được cắt trong mã. Không khôi phục điểm trước cắt từ giá trị đã bão hòa. Cỡ mẫu hiệu chuẩn n = 33 chưa đủ để quy nguyên nhân cho số lượng mẫu.

### N03 và N05. Tính giới hạn với cổng và dự phòng cố định

Gọi V là những thư mở có kết quả hợp lệ, F là toàn bộ phần còn lại. N0 và N1 lần lượt là số thư âm và dương. Với ngân sách α theo email trên mẫu đã có, tính

- B = floor(α × N0) − FP(F). Khi B < 0, thay đổi bất kỳ nhãn nào trong V cũng không đạt được trần. Khi B ≥ 0, có thể gắn âm toàn bộ V để đạt riêng ràng buộc FP, dù recall có thể rất thấp.
- FPR thấp nhất lý tưởng là FP(F)/N0. Recall cao nhất lý tưởng là 1 − FN(F)/N1, chỉ tính nếu N1 > 0. Đây là các giới hạn với giả định dự đoán hoàn hảo ở V.
- Nếu chỉ dùng một ngưỡng z > t, gộp điểm bằng nhau, xếp giảm dần, cộng số âm và dương tích lũy. Chọn đoạn đầu dài nhất có số âm ≤ B, kể cả đoạn rỗng. TP tối đa là TP(F) cộng số dương của đoạn đó. Độ đúng suy ra từ việc tập dự đoán dương luôn là một đoạn đầu và số dương tích lũy không giảm. Đối chiếu thêm bằng vét cạn mọi điểm cắt. Không tách khối đồng điểm và không chọn ngưỡng vận hành trên test.

**Phép kiểm thử trước với α = 1%.** Các FP và FN trong hai cột giữa lần lượt là số ở nhánh đóng cộng số ở nhánh dự phòng. TP tối đa theo điểm sử dụng nhãn thật để tìm biên sau quan sát.

| Tập và LLM | FP cố định | FN cố định | B | Số mức điểm | TP thực tế tách ngưỡng | TP tối đa theo điểm | TP lý tưởng tại V |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nội bộ, Qwen | 90 + 11 | 49 + 0 | 50 | 77 | 3.338 | 3.361 | 3.363 |
| Nội bộ, Gemma | 90 + 1 | 49 + 0 | 60 | 24 | 3.325 | 3.332 | 3.363 |
| PhishPLENS, Qwen | 29 + 0 | 53 + 0 | −26 | 56 | 318 | không khả thi | 324* |
| PhishPLENS, Gemma | 29 + 0 | 53 + 0 | −26 | 23 | 306 | không khả thi | 324* |
| PhishVal, Qwen | 8 + 0 | 444 + 0 | 2 | 62 | 553 | 553 | 556 |
| PhishVal, Gemma | 8 + 0 | 444 + 0 | 2 | 43 | 544 | 556 | 556 |

\* Trần 324 bỏ qua ràng buộc FPR. Ngay cả dự đoán hoàn hảo trên V vẫn không đủ để đạt FPR 1% tại PhishPLENS. Tập 8-LLM thuần âm có 123 FP cố định trên 10.035 thư, nhiều hơn ngân sách 23 ca. Giới hạn nội bộ trước đây chỉ xét 90 FP nhánh đóng. Phép tính mới còn giữ cờ hợp lệ và quy tắc dự phòng riêng cho từng mô hình.

**Kiểm tra bổ sung dự kiến.** Với từng mô hình và nguồn, xáo ngẫu nhiên điểm giữa các thư thuộc V của cùng nguồn, giữ nguyên tập hợp điểm, cổng, cờ hợp lệ và số cảnh báo tại ngưỡng 0. Dùng 1.000 hoán vị với seed ghi trước. So vị trí TP quan sát với phân phối mô tả này. Việc hoán vị từng dòng phá cấu trúc cụm, vì thế không dùng nó làm kiểm định ý nghĩa theo cụm. Ghi riêng phân tích nhạy với nguồn và phương án bỏ phép thử nếu không bảo vệ được cách hoán vị.

### N04. LLM thực sự sửa được bao nhiêu lỗi

So từng dòng với C1 hai ngưỡng tại cùng cổng. Đếm dòng từ sai thành đúng và ngược lại. Kiểm tra số lỗi giảm ròng bằng số sửa trừ số mới phát sinh. Trình bày riêng theo nhãn để tránh coi chi phí FP và FN luôn bằng nhau.

| Tập | Qwen sửa / gây mới | Gemma sửa / gây mới |
|---|---:|---:|
| Nội bộ | 50 / 25 | 59 / 27 |
| PhishPLENS | 23 / 6 | 31 / 13 |
| PhishVal | 84 / 2 | 76 / 3 |

Ví dụ Qwen nội bộ có 150 kết quả hợp lệ và 13 dự phòng. Trong 150 ca hợp lệ, FP giảm 31, FN tăng 2. Trong 13 ca dự phòng, FP tăng 4 vì hệ thống quay về ngưỡng C1 thấp hơn 0,5. Tổng là giảm 27 FP và tăng 2 FN. Bổ sung đối chứng chẩn đoán giữ cùng mặt nạ hợp lệ và cùng dự phòng, chỉ thay LLM bằng C1 tại 0,5 trên V. Mặt nạ này phụ thuộc vào chạy LLM nên không được gọi đó là hệ thống miễn chi phí. C1 hai ngưỡng vẫn là đối chứng triển khai không LLM.


## 5. Bảng kế hoạch và tiêu chí dừng

Bốn tuần cốt lõi dự kiến dùng 73 giờ công tổng cộng của cả nhóm. Các vai trò có thể kiêm nhiệm, riêng khâu kiểm tra chéo nên do người khác thực hiện. Đây là dự toán từ số đầu việc. Không có thông tin chắc chắn về nhân sự, lịch thi hay GPU còn lại. P0 và P1 dùng dự đoán có sẵn, không yêu cầu huấn luyện thêm. Nếu thiếu dữ liệu gốc để đối chiếu, ghi chính xác phần không thể xác minh.

### Tuần 1. Xử lý rủi ro trước khi viết, P0, 18 giờ

| Mã và trục | Việc dự kiến | Điều kiện nghiệm thu | Sau mã | Vai trò | Giờ công |
|---|---|---|---|---|---|
| D01 · PP | Lập biên bản hai nguồn ngoài và khóa bản dữ liệu dùng cho bài. | Kèm MD5, tổng theo nguồn và nhãn. Giải thích 755 so với 787, ghi rõ 100 mẫu PhishVal gốc gồm email và SMS. | — | Dữ liệu | 3 |
| D02 · PP | Tạo bảng kiểm trùng theo từng vai trò và từng loại băm. | Tách toàn văn, thân thư và cụm. Báo mẫu thiếu ở 11.202 thư âm. Nếu thiếu thân thư, chỉ kết luận theo phần đã kiểm. | D01 | Dữ liệu | 4 |
| K01 · KL | Đối chiếu từng câu trong abstract, hình và báo cáo Word với bằng chứng. | Mỗi câu có bảng, mẫu số, ngưỡng và nhãn hồi cứu hay cố định. Xóa cam kết vượt bằng chứng trong cả hai bản. | D01 | Tác giả | 3 |
| N01 · TM | Rà các công trình gần nhất và lập bảng đối chiếu đóng góp. | So từng công trình theo đầu vào, cổng, đối chứng, ngân sách, lỗi giữ lại và dữ liệu ngoài. Ghi nguồn, vị trí, phần trùng và phần còn mở. | — | Tác giả | 5 |
| S01 · TN | Khóa câu hỏi phân tích lại và cách xử lý nhiều phép so sánh. | Lưu phiên bản, tập đã xem, đối chứng, chiều hiệu, đơn vị cụm, ngưỡng và quy tắc dừng. Gắn toàn bộ phân tích mới trên Round 5 là hồi cứu. | N01, K01 | Thống kê | 3 |

**Điểm dừng.** Nếu đã có công trình thực hiện cả cùng đối chứng, xét cả dự phòng và chỉ ra cùng biên ngân sách, hãy chuyển trọng tâm sang giá trị thực nghiệm đa nguồn. Nếu bằng chứng ngoài cũng trùng, dừng tuyên bố đóng góp mới. N01 rà soát theo cả trích dẫn xuôi, ngược và từ khóa “selective phishing cascade”, “classifier deferral”, “false-positive budget”, “decision equivalence”, “score clipping” và “learning to defer”. Lưu ngày, truy vấn, tiêu chí chọn, tài liệu gần nhất và nội dung chưa xác minh. Năm giờ là vòng sàng lọc đầu, không tương đương tổng quan hệ thống.

### Tuần 2. Kiểm tra cơ chế và khả năng tái lập, P1, 19 giờ

| Mã và trục | Việc dự kiến | Điều kiện nghiệm thu | Sau mã | Vai trò | Giờ công |
|---|---|---|---|---|---|
| N02 · TM | Viết mệnh đề về điểm số bị chặn và bộ kiểm thử biên. | Xét a dương, 0, âm, dấu >, trường hợp bằng ngưỡng và phản ví dụ có cả hai nhãn. Khớp mọi ca hợp lệ của hai mô hình. | S01 | Mô hình | 4 |
| N03 · TM | Đo giới hạn sai số khi giữ nguyên cổng và quy tắc dự phòng. | Tách lỗi nhánh đóng và lỗi quay về C1. Khớp số đếm ba tập, thêm tập thuần âm. Kiểm thử điểm bằng nhau và trường hợp hết ngân sách. | S01 | Mô hình | 5 |
| N04 · TM | Đếm lỗi sửa được, lỗi mới và phần do dự phòng so với C1 hai ngưỡng. | Mỗi hàng thuộc đúng một nhánh. Tổng thay đổi FP và FN khớp hiệu hai ma trận. Phân biệt đối chứng chạy được với đối chứng dùng cờ hợp lệ. | N03 | Mô hình | 4 |
| R01 · PP | Đóng gói bản tái tính tối thiểu không chứa nội dung thư. | Ba tập có mã cụm thay thế, nhãn, cờ, biên và ngưỡng đủ dùng. Thử chạy sạch, tái lập 24 ma trận ngoài và bảng nội bộ. Rà quyền chia sẻ. | D02, S01 | Dữ liệu | 6 |

**Điểm dừng.** Không sửa ngưỡng để làm đẹp kết quả. Nếu đếm lại không khớp, giữ cả hai bản và tìm khác biệt ở quy tắc bằng ngưỡng, cách ghép dòng, cờ hợp lệ hoặc dự phòng. Chỉ viết bảng chính sau khi giải thích được mọi chênh lệch. Hai CSV kiểm tra cũ chưa đủ để tái tạo mọi phân tích theo cụm và tập PhishVal. R01 dự kiến bổ sung dữ liệu tối thiểu, kiểm tra quyền sử dụng và rủi ro tái nhận dạng. Nếu không thể chia sẻ, mô tả rõ phần chỉ kiểm tra được trong môi trường nội bộ.

### Tuần 3. Đánh giá phương án cạnh tranh và viết phương pháp, P1, 20 giờ

| Mã và trục | Việc dự kiến | Điều kiện nghiệm thu | Sau mã | Vai trò | Giờ công |
|---|---|---|---|---|---|
| S02 · TN | So sánh ghép cặp với C1 hai ngưỡng và C1 đơn. | Báo hiệu số, khoảng 95% và số cụm cho mọi so sánh đã khóa. Tách từng tập. Giữ cả kết quả bất lợi và không rõ chiều. | R01, N04 | Thống kê | 5 |
| S03 · TN | Kiểm tra độ nhạy theo nguồn, nhãn trùng và cách đếm FPR. | Giữ mẫu gốc. Chạy thêm bản bỏ 111 thư soạn, bỏ riêng 6 dòng xung đột, hai nhóm PhishVal và cụm hỗn hợp. Ghi cả số đếm. | S02 | Thống kê | 4 |
| N05 · TM | Kiểm tra giá trị ngoài phép đếm bằng đường biên ngưỡng và đối chứng xáo điểm. | Liệt kê cả khối điểm bằng nhau. Xáo điểm trong nhánh hợp lệ, giữ lượng cảnh báo. Nếu hiệu ứng yếu, trình bày kết quả âm. | N02, N03, N04 | Mô hình | 5 |
| W01 · BT | Viết Mở đầu, Nghiên cứu liên quan, Dữ liệu và Phương pháp. | Đối chiếu bài gần nhất, nêu giả định, công thức và ví dụ phản chứng. Gắn từng câu hỏi với một bảng hoặc hình. | N01, N02, N03, D02 | Tác giả | 6 |

**Giao thức S01–S03 đề xuất.** Câu hỏi mô tả trọng tâm là hiệu số Macro-F1 của Qwen tách ngưỡng trừ C1 hai ngưỡng trên PhishPLENS, vì hai cấu hình giữ cùng cổng. Phải báo cả ΔFP, ΔFN, ΔFPR, Δrecall và ngân sách khả thi. Hiệu số Macro-F1 thuận lợi vẫn không cho phép nói đạt trần FPR. Đánh giá chọn hệ thống bằng C1 đơn tại 0,072410, kèm hai ngưỡng C1 còn lại. Việc chọn trọng tâm bây giờ chỉ sắp xếp báo cáo hồi cứu.

- Lập một bảng gồm 8 hiệu số Macro-F1, từ hai LLM × hai đối chứng (hai ngưỡng và C1 đơn 0,072410) × hai tập ngoài. Công bố đồng thời toàn bộ bảng. Kèm khoảng bootstrap theo cụm 95% mô tả và khoảng phân vị Bonferroni 99,375% cho mỗi so sánh nếu muốn đánh giá đồng thời cả tám. Dùng ít nhất 50.000 lượt cho đuôi hẹp, ghi seed, kiểm tra độ ổn định và số cụm ảnh hưởng. Đây là đề xuất mới, chưa phải kết quả. Nếu quá ít cụm bất đồng hoặc khoảng không ổn định, mô tả bằng số đếm và bỏ kết luận về ý nghĩa. Hiệu chỉnh không xóa được việc đã xem dữ liệu.
- Không gộp hai miền. Thống nhất đơn vị lấy mẫu lại là cụm, hai tầng như ở mục 3. Kiểm tra thêm bằng bỏ từng cụm có FP, tách ham và spam, giữ riêng cụm hỗn hợp và lặp trên tập đã loại xung đột. Các phép phụ còn lại chỉ mô tả, không tìm kết quả có p nhỏ nhất.
- Nếu đổi cổng, phải có dự đoán LLM cho hợp của tất cả các tập được đề nghị chuyển. Không điền giả điểm cho thư chưa được xử lý hoặc coi cờ từ cổng cũ là cờ của cổng mới. Đặt cùng mục tiêu tỷ lệ chuyển trên tập phát triển và báo tỷ lệ thực tế từng nguồn.
- Gói số liệu hiện tại không chứng minh có nhiều lượt huấn luyện độc lập cho mỗi cấu hình. Độ biến thiên theo seed bootstrap không đại diện cho độ ổn định khi huấn luyện lại. Nếu không có đủ nhật ký, chỉ phát biểu trên các checkpoint đã đo.

### Tuần 4. Hoàn tất bản thảo và kiểm tra chéo, P1, 16 giờ

| Mã và trục | Việc dự kiến | Điều kiện nghiệm thu | Sau mã | Vai trò | Giờ công |
|---|---|---|---|---|---|
| W02 · BT | Viết Kết quả, Thảo luận, Hạn chế và Kết luận. Đồng bộ Word và hình. | Có bảng cả ba tập, hình về giới hạn hai nhánh, phân tích đối chứng mạnh, chi phí từng tầng và câu kết luận theo dữ liệu. | W01, S03, N05 | Tác giả | 7 |
| K02 · KL | Kiểm tra chéo bản cuối theo từng con số và nguồn dẫn. | Người khác dò hai chiều từ abstract về số gốc và ngược lại. Ghi rõ thay đổi, bỏ mọi tuyên bố còn thiếu minh chứng. | W02, K01 | Phản biện | 4 |
| W03 · BT | Chạy thử gói tái lập và phản biện bản thảo độc lập. | Có biên bản chạy sạch, bảng trả lời nhận xét, danh mục nguồn và bản thảo hoàn chỉnh. Chốt phạm vi bài, tách phụ lục chưa đủ bằng chứng. | K02, R01 | Phản biện | 5 |

**Bộ đầu ra khi hết tuần 4.** Một bản thảo liền mạch, một bản Word cập nhật cho môn học, danh mục tài liệu, ma trận câu kết luận với nguồn và một gói kiểm tra có hướng dẫn chạy. Hình chính nên cho thấy luồng quyết định, miền điểm so với ngưỡng, giới hạn sai số và số lỗi sửa được so với lỗi mới. Bảng chính gồm nguồn dữ liệu, đối chứng cùng cổng, C1 đơn và khoảng bất định. Chỉ chuyển sang xem xét nộp khi đã giải quyết các lỗi ảnh hưởng kết luận, chọn nơi gửi cụ thể và rà yêu cầu tác giả của nơi đó. Hiện có đề cương, tóm tắt dự thảo, bốn hình và báo cáo Word cũ, chưa có bản thảo Round 6 hoàn chỉnh.

### Tuần 5 và 6 là mốc xem xét mở rộng, P2

| Mã và trục | Việc dự kiến | Điều kiện nghiệm thu | Sau mã | Vai trò | Giờ công |
|---|---|---|---|---|---|
| X01 · TM | Nếu cần giải thích nguyên nhân, thử cỡ mẫu và cách hiệu chuẩn trên dữ liệu phát triển. | Tách cụm. Dùng đúng số mẫu hợp lệ, ghi lần thiếu lớp. Nếu thiếu mẫu hoặc logit gốc, dừng kết luận nhân quả. | N02, S01 | Mô hình | 8 |
| X02 · TN | Nếu giữ kết luận về tốc độ, đo trực tiếp từng email qua toàn bộ hệ thống. | Đo cùng máy, cùng lô một thư. Ghi tỷ lệ chuyển, p50, p95, p99 và số ca mở. Nếu thiếu máy, chỉ báo số đo từng tầng và ước tính. | K01 | Hệ thống | 5 |
| X03 · PP | Nếu giữ kết luận cần người chấm, tổ chức hai đợt chấm độc lập. | 30 cặp cho C5 và 250 mẫu cho chất lượng nhãn có mục đích riêng. Báo bất đồng, phân xử và mức đồng thuận. Bỏ kết luận chưa được chấm. | D02 | Người chấm | 16 |


| Mã và trục | Việc dự kiến | Điều kiện nghiệm thu | Sau mã | Vai trò | Giờ công |
|---|---|---|---|---|---|
| X04 · TN | Nếu cần xác nhận ngoài mẫu, khóa giao thức rồi chạy một lần trên nguồn mới. | Có kế hoạch cỡ mẫu theo cụm, dấu thời gian độc lập và nhật ký sai lệch. Không dùng lại hai tập ngoài đã xem. Thiếu nguồn thì giữ bài hồi cứu. | W03 | Trưởng nhóm | 12 |

Phần mở rộng dự toán 41 giờ nếu làm đủ. Đây là giờ thao tác và phân tích, chưa gồm chờ người chấm, xin dữ liệu, chạy máy hoặc thu thập dữ liệu mới. Không mặc định hoàn tất trong hai tuần.

- **X01.** Chỉ dùng cụm phát triển. So tập con có kích thước hợp lệ nhỏ hơn hoặc bằng số mẫu thực có, lặp cùng mẫu giữa các cách hiệu chuẩn, theo dõi hệ số góc, miền điểm, log-loss và tỷ lệ dự đoán một nhãn trên phần chưa fit. Muốn khảo sát cỡ mẫu lớn hơn 33 cần thêm ca độc lập tương thích. Loại trừ thay đổi đồng thời thiết bị, cổng hoặc tập mẫu trước khi quy nguyên nhân.
- **X02.** C1 và cổng, Qwen và Gemma được đo riêng trên NVIDIA L4 ở batch 1. Trung bình tương ứng 20,10 ms, 5,94 giây và 8,78 giây trên các cỡ mẫu 1.000, 50 và 50. Mã ghép chuỗi 9 thư mở trong 1.000. Nếu đo lại, ghi thời gian từng thư từ đầu vào đến quyết định, tách có và không có giải thích, thời gian chờ và phân vị riêng của thư mở. Không ngoại suy p99 nội bộ cho miền có 8,4% hoặc 10,6% thư mở.
- **X03.** Hai phiếu 30 cặp C5 và 250 mẫu kiểm định nhãn có câu hỏi khác nhau. Tách người chấm khỏi nhãn gốc, lưu cách lấy mẫu và mức đồng thuận. Nếu thiếu phiếu, chỉ mô tả thí nghiệm tự động và nhãn nguồn. Không dùng AI để mô phỏng nhãn người.
- **X04.** Với nguồn thực sự mới, khóa trước mô hình, cổng, ví dụ trong prompt, xử lý lỗi, chỉ số, đối chứng, quy tắc loại, phân cụm và kế hoạch phân tích. Đề xuất một đối chiếu xác nhận là Qwen tách ngưỡng với C1 hai ngưỡng. Nếu muốn tuyên bố đạt ngân sách, phải xác định trước đơn vị, phương pháp và cỡ mẫu cho cận trên một phía 95% của FPR đồng thời xử lý phụ thuộc theo cụm. Mô phỏng cỡ mẫu theo kích thước cụm và sự tập trung FP, kiểm tra độ phủ ở trường hợp hiếm và cả khi không thấy FP. Không dùng riêng bootstrap có 0 FP để chứng nhận trần rủi ro. Chỉ đánh giá lợi ích xác nhận về recall ở ngân sách chung khi cả hai hệ thống thỏa tiêu chí đã khóa. Nếu không, công bố kết quả âm. Không dùng lại nguồn này để chọn lại ngưỡng.


## 6. Các tuyên bố cần phản biện

Cột đầu liệt kê những cách diễn đạt cần tránh. Cột viết lại là dự kiến cho bản thảo sau khi hoàn thành phần kiểm tra liên quan.

| Mã | Cách viết rủi ro | Căn cứ | Cách viết đề xuất | Việc liên quan |
|---|---|---|---|---|
| C01 | Lần đầu dùng định tuyến chọn lọc cho email phishing. | L1, L3, L6 đã nghiên cứu các dạng chuyển quyết định. | Bài đánh giá phần thay đổi nhãn do LLM, dự phòng và ngưỡng trên cùng tập email. | N01, N05 |
| C02 | Chỉ 33 mẫu làm Platt thất bại. | Ở miền [−20, 20], điểm thấp nhất là 0,4348 và 0,5455. Ngưỡng chung khoảng 0,080839. | Với tham số đã khóa, mọi đầu ra hợp lệ đều được gắn nhãn phishing. | N02, X01 |
| C03 | Cả hai mô hình đều vượt trội đồng thời. | PhishPLENS so với C1 hai ngưỡng. Qwen giảm 10 FP và 7 FN. Gemma giảm 23 FP, tăng 5 FN. | Cả hai tăng Macro-F1 trên mẫu này. Qwen có recall quan sát cao hơn, khoảng của chênh lệch chứa 0. | S02 |
| C04 | Hệ thống giữ FPR dưới 1% khi đổi nguồn. | PhishPLENS có 29 FP cố định, chỉ được phép 3. PhishVal có 8/1.000 FP và 3/36 cụm âm bị ảnh hưởng. | Trên PhishVal, FPR theo thư quan sát là 0,80%. Giới hạn từ nhánh giữ lại ở PhishPLENS là 7,67%. | N03, S03 |
| C05 | Kiểm chứng mù và đã đăng ký trước độc lập. | Tệp khóa có mã băm, giờ cục bộ và thống kê nhãn. Mã kiểm tra prompt chỉ bao gồm phần hệ thống. | Đã lưu cấu hình trước lượt suy luận được ghi nhận. Các phân tích bổ sung trên dữ liệu đã xem là hồi cứu. | D02, X04 |
| C06 | Toàn bộ 755 thư đến từ đại học và 2.000 thư đều thật. | D1 và D2. ZIP có 495 university, 149 private, 111 crafted. PhishVal chỉ có 100 liên lạc gốc. | Phân rã hiệu quả theo nguồn. Mô tả đúng hỗn hợp thư soạn, thư quan sát và văn bản sinh. | D01, S03 |
| C07 | Độ trễ đầu cuối đo trực tiếp là 71,69 ms. | Đo từng tầng trên L4. Mã cộng thời gian cho 9/1.000 thư, lấy mẫu lại phần giải thích. | Ở tỷ lệ chuyển 0,9%, độ trễ trung bình ước tính từ thành phần là 71,69 ms với Qwen và 99,74 ms với Gemma. | K01, X02 |
| C08 | Đã loại trừ mọi rò rỉ dữ liệu. | 10.035/11.202 thư âm tách khỏi 5 vai trò. Băm thân thư chưa phủ toàn bộ tập bổ sung. | Báo riêng phạm vi kiểm trùng toàn văn, thân thư và cụm. Ghi mẫu thiếu theo từng phép kiểm. | D02 |
| C09 | M3 đã chứng minh vượt trội trên thư không URL. | 651 thư dương không có URL. Chênh recall M3 so với M2b là +0,46 điểm, KTC 95% từ −0,33 đến +1,37. | Kết quả chính chưa đủ để xác nhận chênh lệch recall ở nhóm không có URL. | K02 |
| C10 | Ba seed bootstrap là ba lần huấn luyện. | Ba seed tạo phân phối lấy mẫu lại từ cùng dự đoán. | Báo số lần lấy mẫu và độ ổn định của ước lượng. Chỉ báo độ biến thiên huấn luyện nếu có các lần fit độc lập. | S01, S02 |

## 7. Đối chiếu ban đầu với các công trình và hồ sơ dữ liệu

Bảng này để bắt đầu tra cứu. Với các nguồn mới xem tóm tắt, cần đọc toàn văn trước khi kết luận một chi tiết không xuất hiện. Không so trực tiếp điểm số giữa các bài có dữ liệu, cổng hay định nghĩa nhãn khác nhau.

| Mã | Tài liệu gốc | Phần đã kiểm | Điểm giao | Phép phân biệt đề xuất |
|---|---|---|---|---|
| L1 | [Alajaji (2026) — Classical-First Selective Cascades for Resource-Constrained Phishing Email Detection](https://www.mdpi.com/2079-9292/15/14/3051) | Electronics, §4.3 và bảng A3 | Định tuyến chọn lọc, Platt, phân tích lỗi và chi phí đã xuất hiện trong phát hiện phishing. | Đối chiếu trực tiếp lỗi được sửa và lỗi mới. Đo riêng phần do dự phòng và phần bị chặn bởi ngưỡng. |
| L2 | [Craven, Chano và Hayajneh (2026) — Reassessing Machine Learning for Phishing Email Detection: Data Leakage, Cross-Dataset Performance, and False Positives](https://www.mdpi.com/1999-5903/18/12/653) | Future Internet, tóm tắt và kết quả | Đã kiểm tra trùng dữ liệu, chuyển miền và sự suy giảm khi đặt trần báo nhầm trên validation. | Chỉ ra ở miền nào chính các quyết định cố định làm ngân sách bất khả thi. Phân biệt lỗi của cổng và của mô hình sau. |
| L3 | [Jitkrittum và cộng sự (2023) — When Does Confidence-Based Cascade Deferral Suffice?](https://papers.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html) | NeurIPS, tóm tắt | Phân tích khi nào định tuyến dựa vào độ tin cậy thất bại, kể cả khi phân phối đổi. | Nếu đề xuất cổng mới, so với cổng theo độ tin cậy cùng tỷ lệ chuyển trên dữ liệu phát triển và kiểm tra đủ đầu ra. |
| L4 | [Verma và Nalisnick (2022) — Calibrated Learning to Defer with One-vs-All Classifiers](https://proceedings.mlr.press/v162/verma22c.html) | ICML, tóm tắt | Hiệu chuẩn xác suất đúng của chuyên gia trong học chuyển quyết định đã được nghiên cứu. | Phân biệt xác suất chuyên gia đúng với xác suất phishing. Kiểm tra cả miền điểm sau hiệu chuẩn lẫn nhãn cuối. |
| L5 | [Tong và cộng sự (2020) — Neyman-Pearson classification: parametrics and sample size requirement](https://www.jmlr.org/papers/v21/18-577.html) | JMLR, tóm tắt | Kiểm soát lỗi loại I có yêu cầu về giả định và cỡ mẫu của lớp âm. | Giới hạn suy ra trên một mẫu hữu hạn khác với đảm bảo xác suất trên quần thể. Xử lý cụm và dịch chuyển nguồn. |
| L6 | [Berjawi, Fahs và Khatoun (2026) — AURA: Adaptive Uncertainty-Routed Analysis for Email Threat Detection](https://arxiv.org/abs/2609.19873) | Bản thảo arXiv, §3 và §5 | Hệ thống chuyển từ phân tích URL sang nội dung khi bất định và đánh giá trên dữ liệu ngoài. | Đầu vào và tác vụ khác. So cách đánh giá cổng, tránh xếp hạng trực tiếp giữa các bộ dữ liệu. |
| D1 | [Rząca và cộng sự (2026) — PhishPLENS v1.0](https://zenodo.org/records/23579138) | Zenodo, mô tả và tệp ZIP | Mô tả ghi 787 thư, gồm 181 private. ZIP cùng MD5 có 755 tệp EML, gồm 149 private. | Ghi cùng lúc số mô tả, số quan sát, mã băm và số theo nhãn. Không phỏng đoán nguyên nhân chênh lệch. |
| D2 | [Miltchev, Rangelov và Genchev (2026) — Phishing validation emails dataset v3](https://zenodo.org/records/23954793) | Zenodo, mô tả và hai tệp CSV | 1.900 mẫu sinh từ 52 mẫu khuôn. 100 liên lạc gốc lấy từ email và lịch sử SMS. | Tách nguồn gốc và mẫu sinh. Không gọi cả 2.000 mẫu là email hộp thư thật. |


## 8. Phạm vi xác minh

Các số đếm tổng hợp lấy từ `phase2c_paper1_master_verified.json`, `round5_complete_verified_report.json` và tệp dự đoán từng dòng. Tệp khóa `round5_prospective_protocol_lock.json` có SHA-256 phần nội dung trước trường băm là `a68fa62ec14a0dc37e83aac5a34bfb900c2d8962fdaa5d604f9acd4557eeec6e`. Mã băm phản ánh tính nhất quán của tệp theo cách tuần tự hóa đã dùng. Nó không tự chứng minh thời điểm hay quan hệ độc lập với người thực nghiệm.

Bản đánh giá trước đối chiếu các ma trận và ước lượng khoảng tin cậy từ dự đoán có sẵn. Phép đếm lỗi sửa được, lỗi mới, trần theo thứ tự điểm và đối chiếu mô tả ZIP đã được tính bổ sung khi chuẩn bị kế hoạch này. Phần dự kiến như N02–N05 còn cần kiểm tra chéo và trình bày theo giao thức. Tài liệu này không kèm văn bản email, nhãn cá nhân, điểm theo từng dòng, mã riêng, khóa người chấm hoặc thông tin đăng nhập.

Khi phản biện hãy phân biệt dữ kiện tính lại được từ bảng, kết quả cần dữ liệu theo cụm để kiểm lại, và nhận định phải tra thêm tài liệu. Nêu rõ phần thiếu bằng chứng thay vì tự hoàn thiện dữ liệu còn trống.
