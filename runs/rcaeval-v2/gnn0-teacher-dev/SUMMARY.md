# GNN0 dev – kết luận sau P0–P2

**P2 và hai mốc đơn giản.** Bảng lấy trung bình đều ba hệ thống. L1 của các phương pháp được ánh xạ từ L2. Mốc phổ biến dùng lớp L2 đông nhất trong tập học và cho kết quả cố định. Quy tắc ngẫu nhiên lấy mẫu theo tần suất L2 trong tập học, chạy 1.000 lần mỗi fold. Khoảng 95% là phân vị của các lần đoán ngẫu nhiên, dùng để mô tả độ biến thiên của quy tắc.

| Phương pháp | Macro-F1 L1 | Macro-F1 L2 |
|---|---:|---:|
| Lớp phổ biến nhất | 0,088 | 0,015 |
| Ngẫu nhiên theo tỷ lệ lớp | 0,198 [0,115–0,326] | 0,017 [0,001–0,057] |
| GATv2 độ sâu 2, cạnh thật / bỏ / xáo | 0,262 / 0,321 / 0,256 | 0,009 / 0,019 / 0,010 |
| GATv2 độ sâu 3, cạnh thật / bỏ / xáo | 0,281 / 0,261 / 0,252 | 0,017 / 0,020 / 0,011 |
| RF STRICT | 0,277 | 0,016 |

GATv2 cạnh thật cao hơn trung bình cả hai mốc ở L1, nhưng vẫn nằm trong khoảng 95% của quy tắc ngẫu nhiên. Ở L2, cạnh thật đạt 0,0088 và 0,0168, đều thấp hơn trung bình ngẫu nhiên 0,0170 trước làm tròn. Chưa có bằng chứng cạnh thật cải thiện kết quả. Kết quả riêng từng hệ thống và SD theo seed nằm trong `P2_COMPARISON.csv`.

**L2_COARSE.** Từ 45 còn **14 lớp**, gồm 9 lớp xuất hiện ở ít nhất hai hệ thống và 5 nhóm `L1-other`. Số lớp của hệ thống chấm vắng ở tập học giảm từ **5 xuống 0** với Online Boutique, **3 xuống 1** với Sock Shop (`messaging-other`) và **28 xuống 2** với Train Ticket (`edge-api-other`, `support-other`). Nếu bổ sung hệ thống, ưu tiên dịch vụ có nhãn trong đúng ba nhóm còn thiếu này. Bản đồ ghi số dịch vụ theo hệ thống và lý do từng lần gộp. Chưa huấn luyện lại trên taxonomy này.

**Hướng dùng ngay cho L1.** Khớp nhiều dùng quy tắc đầu tiên và gắn cờ review. Với các ca không khớp, ngưỡng RF chọn bằng nested-LOSO trên hai hệ thống học, tối đa hóa số đúng trừ số sai trong các ca được nhận. RF dùng STRICT, học L2 như P2 và cộng xác suất các lớp con để dự đoán L1. Chấm macro-F1 trên đủ 89 dịch vụ, tính dự đoán `unknown` là bỏ sót lớp thật.

| Hệ thống | Độ phủ | Đúng trên phần đã gán | Review | Macro-F1 L1 |
|---|---:|---:|---:|---:|
| Online Boutique | 9/11 (81,8%) | 9/9 (100%) | 1 | 0,958 |
| Sock Shop | 13/14 (92,9%) | 13/13 (100%) | 3 | 0,800 |
| Train Ticket | 54/64 (84,4%) | 52/54 (96,3%) | 20 | 0,900 |
| Gộp dịch vụ | **76/89 (85,4%)** | **74/76 (97,4%)** | **24** | **0,912** |

RF không nhận thêm ca nào trong **13 ca không khớp** ở các ngưỡng đã chọn. Hướng dùng ngay trên danh mục dev là áp quy tắc tên, review 24 trường hợp khớp nhiều và chuyển 13 trường hợp `unknown` sang kiểm tra thủ công. Kết quả của quy tắc có thể lạc quan vì từng được xem trên dev. Chưa chạy GNN mới và chưa mở holdout.
