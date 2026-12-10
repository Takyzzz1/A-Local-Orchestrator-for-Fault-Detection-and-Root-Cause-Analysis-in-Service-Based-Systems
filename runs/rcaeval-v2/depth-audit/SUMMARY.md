# Bước 0 · Độ sâu DKG và độ dài walk thực tế

Phạm vi gồm 735 ID duy nhất trong hợp fit/val RCAEval và 168 ca development Corpus B (108 v4, 60 v5). Đường kính là max khoảng cách hữu hạn. Các cột kích thước dưới đây là trung vị theo ca.

| Tập / hệ thống | Ca | Nút | Cạnh | Nút cụt | Đường kính có hướng / vô hướng | Ca có ảnh hưởng A1 hoặc Corpus B |
|---|---:|---:|---:|---:|---:|---:|
| RCAEval · OB | 245 | 13 | 0 | 13 | 0 / 0 | 33 |
| RCAEval · SS | 245 | 21 | 12 | 14 | 3 / 6 | 161 |
| RCAEval · TT | 245 | 70 | 0 | 70 | 0 / 0 | 35 |
| RCAEval · tổng | 735 | 21 | 9 | 14 | 2 / 3 | 229 |
| Corpus B | 168 | 7 | 5 | 4 | 1 / 4 | 168 |

Mẫu số là các ca có ít nhất một nút dương và ít nhất một nạn nhân tới được. Dùng khoảng cách lớn nhất đến nạn nhân của mỗi ca.

| Tập | Chiều | Mẫu số | ≤1 hop | ≤2 hop | ≤3 hop | ≥4 hop |
|---|---|---:|---:|---:|---:|---:|
| RCAEval | Theo chiều gọi | 229 | 86,90% | 93,01% | 100% | 0% |
| RCAEval | Bỏ hướng | 229 | 86,90% | 94,32% | 100% | 0% |
| Corpus B | Theo chiều gọi | 168 | 82,14% | 100% | 100% | 0% |
| Corpus B | Bỏ hướng | 168 | 82,14% | 100% | 100% | 0% |

**K* = 2**, p90 của 567 cặp root–nạn nhân RCAEval theo chiều gọi. Trong 229 ca dương A1, 16 ca có nạn nhân xa nhất ở 3 hop theo chiều gọi, đều thuộc Train Ticket. Nhãn A1 giới hạn nạn nhân theo khả năng tới được từ gốc, nên thống kê không đo được các ảnh hưởng thiếu đường nối trong DKG. 

Walk GNN0 cũ dừng ở nút cụt dù cho phép tối đa 12 bước. Với p=0,5 và q=2 (bộ đã được chọn ở OB), các điểm dưới đây là trung bình qua ba seed.

| Hệ thống | Mean | P10 | Median | P90 | Dưới 3 bước |
|---|---:|---:|---:|---:|---:|
| OB | 0,323 | 0 | 0 | 1 | 100% |
| SS | 0,596 | 0 | 0,5 | 1 | 99,60% |
| TT | 0,414 | 0 | 0 | 2 | 95,95% |

K* cho lưới ngữ cảnh kế tiếp **K ∈ {2, 3, 4}**, với chiều dài walk tối thiểu 4. Chiều dài walk có restart và tầm lan truyền thực được báo riêng vì restart tại nút cô lập không tạo ra cạnh mới. 

[Đường kính và khoảng cách theo hệ thống/họ](GROUPS.csv) · [Từng ca](CASES.csv) · [Từng cặp](ROOT_IMPACT_HOPS.csv) · [Walk theo seed và p/q](LEGACY_WALK.csv) · [Đăng ký trước](PREREG.md) · [Hash đầu ra](../../../experiments/depth-audit/AUDIT_OUTPUTS.sha256)
