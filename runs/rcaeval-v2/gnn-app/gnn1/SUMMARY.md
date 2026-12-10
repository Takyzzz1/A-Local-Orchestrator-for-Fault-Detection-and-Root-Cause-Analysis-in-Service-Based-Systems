# GNN1 phát hiện lỗi

Thăm dò trên dữ liệu đã dùng để chọn mô hình. Các số bên dưới là trung bình fold trong từng seed rồi trung bình ± SD giữa các seed. Xem `RESULTS.csv` để tra từng fold và hệ thống.

Mốc RF lịch sử, dùng bộ đặc trưng cũ, tái lập AUC 0,94791091. FAR placebo lấy tỷ lệ dự đoán dương ở cả hai cửa sổ trước inject; AUC placebo tách cửa sổ sớm và muộn. Đọc riêng các hàng TT để theo dõi trôi theo thời gian.

GATv2 scratch cạnh thật đạt AUC 0,9535, FAR 10,96%, AUC placebo 0,5051 và FAR placebo 11,72%. Train Ticket có AUC 0,9140 và AUC placebo 0,5229 ở cấu hình này. Cả scratch và transfer chỉ thắng bản xáo ở 5/14 fold. Chưa có bằng chứng cạnh thật cải thiện phát hiện lỗi. MLP có lượt chạm giới hạn 200 vòng.

## real

| Mô hình | Cạnh | Hệ thống | auc | far |
|---|---|---|---:|---:|
| MLP | none | OB | 0.9723 ± 0.0096 | 0.0930 ± 0.0084 |
| MLP | none | SS | 0.9670 ± 0.0019 | 0.0718 ± 0.0016 |
| MLP | none | TT | 0.9329 ± 0.0051 | 0.1291 ± 0.0021 |
| MLP | none | all | 0.9593 ± 0.0051 | 0.0973 ± 0.0031 |
| RF | none | OB | 0.9435 ± 0.0013 | 0.1661 ± 0.0011 |
| RF | none | SS | 0.9687 ± 0.0015 | 0.0598 ± 0.0028 |
| RF | none | TT | 0.9136 ± 0.0015 | 0.1403 ± 0.0023 |
| RF | none | all | 0.9451 ± 0.0014 | 0.1213 ± 0.0018 |
| scratch | edge_free | OB | 0.9540 ± 0.0190 | 0.1174 ± 0.0292 |
| scratch | edge_free | SS | 0.9759 ± 0.0036 | 0.0603 ± 0.0046 |
| scratch | edge_free | TT | 0.9065 ± 0.0105 | 0.1140 ± 0.0369 |
| scratch | edge_free | all | 0.9540 ± 0.0063 | 0.0975 ± 0.0200 |
| scratch | real | OB | 0.9485 ± 0.0196 | 0.1397 ± 0.0239 |
| scratch | real | SS | 0.9787 ± 0.0025 | 0.0561 ± 0.0017 |
| scratch | real | TT | 0.9140 ± 0.0111 | 0.1301 ± 0.0473 |
| scratch | real | all | 0.9535 ± 0.0091 | 0.1096 ± 0.0219 |
| scratch | shuffled | OB | 0.9523 ± 0.0158 | 0.1361 ± 0.0149 |
| scratch | shuffled | SS | 0.9792 ± 0.0021 | 0.0574 ± 0.0070 |
| scratch | shuffled | TT | 0.9150 ± 0.0083 | 0.1123 ± 0.0319 |
| scratch | shuffled | all | 0.9561 ± 0.0070 | 0.1029 ± 0.0092 |
| transfer | edge_free | OB | 0.9564 ± 0.0043 | 0.1203 ± 0.0120 |
| transfer | edge_free | SS | 0.9782 ± 0.0009 | 0.0598 ± 0.0074 |
| transfer | edge_free | TT | 0.9070 ± 0.0009 | 0.1136 ± 0.0312 |
| transfer | edge_free | all | 0.9546 ± 0.0022 | 0.0993 ± 0.0076 |
| transfer | real | OB | 0.9474 ± 0.0072 | 0.1316 ± 0.0074 |
| transfer | real | SS | 0.9786 ± 0.0018 | 0.0533 ± 0.0060 |
| transfer | real | TT | 0.9150 ± 0.0065 | 0.1166 ± 0.0437 |
| transfer | real | all | 0.9533 ± 0.0048 | 0.1027 ± 0.0171 |
| transfer | shuffled | OB | 0.9524 ± 0.0047 | 0.1325 ± 0.0056 |
| transfer | shuffled | SS | 0.9789 ± 0.0026 | 0.0517 ± 0.0066 |
| transfer | shuffled | TT | 0.9159 ± 0.0063 | 0.1131 ± 0.0375 |
| transfer | shuffled | all | 0.9549 ± 0.0036 | 0.1004 ± 0.0117 |

## placebo

| Mô hình | Cạnh | Hệ thống | auc | far |
|---|---|---|---:|---:|
| MLP | none | OB | 0.5405 ± 0.0047 | 0.1237 ± 0.0141 |
| MLP | none | SS | 0.5440 ± 0.0160 | 0.1769 ± 0.0080 |
| MLP | none | TT | 0.6884 ± 0.0064 | 0.2378 ± 0.0112 |
| MLP | none | all | 0.5673 ± 0.0085 | 0.1772 ± 0.0106 |
| RF | none | OB | 0.5388 ± 0.0027 | 0.2300 ± 0.0072 |
| RF | none | SS | 0.5222 ± 0.0008 | 0.1240 ± 0.0011 |
| RF | none | TT | 0.6780 ± 0.0061 | 0.2837 ± 0.0086 |
| RF | none | all | 0.5581 ± 0.0038 | 0.2046 ± 0.0046 |
| scratch | edge_free | OB | 0.5132 ± 0.0066 | 0.1401 ± 0.0328 |
| scratch | edge_free | SS | 0.4999 ± 0.0160 | 0.0728 ± 0.0214 |
| scratch | edge_free | TT | 0.5580 ± 0.0158 | 0.1436 ± 0.0170 |
| scratch | edge_free | all | 0.5137 ± 0.0057 | 0.1158 ± 0.0196 |
| scratch | real | OB | 0.5063 ± 0.0084 | 0.1528 ± 0.0242 |
| scratch | real | SS | 0.4977 ± 0.0129 | 0.0464 ± 0.0206 |
| scratch | real | TT | 0.5229 ± 0.0040 | 0.1613 ± 0.0374 |
| scratch | real | all | 0.5051 ± 0.0020 | 0.1172 ± 0.0215 |
| scratch | shuffled | OB | 0.5081 ± 0.0015 | 0.1397 ± 0.0169 |
| scratch | shuffled | SS | 0.4953 ± 0.0216 | 0.0519 ± 0.0174 |
| scratch | shuffled | TT | 0.5180 ± 0.0119 | 0.1525 ± 0.0129 |
| scratch | shuffled | all | 0.5038 ± 0.0097 | 0.1117 ± 0.0116 |
| transfer | edge_free | OB | 0.5227 ± 0.0151 | 0.1293 ± 0.0061 |
| transfer | edge_free | SS | 0.4972 ± 0.0069 | 0.0587 ± 0.0160 |
| transfer | edge_free | TT | 0.5592 ± 0.0053 | 0.1344 ± 0.0280 |
| transfer | edge_free | all | 0.5169 ± 0.0036 | 0.1058 ± 0.0125 |
| transfer | real | OB | 0.5163 ± 0.0155 | 0.1397 ± 0.0091 |
| transfer | real | SS | 0.4979 ± 0.0084 | 0.0380 ± 0.0121 |
| transfer | real | TT | 0.5293 ± 0.0100 | 0.1411 ± 0.0393 |
| transfer | real | all | 0.5091 ± 0.0093 | 0.1039 ± 0.0198 |
| transfer | shuffled | OB | 0.5161 ± 0.0169 | 0.1374 ± 0.0164 |
| transfer | shuffled | SS | 0.4977 ± 0.0157 | 0.0428 ± 0.0127 |
| transfer | shuffled | TT | 0.5320 ± 0.0033 | 0.1392 ± 0.0299 |
| transfer | shuffled | all | 0.5083 ± 0.0132 | 0.1041 ± 0.0187 |

## Chênh lệch cạnh thật

| Mô hình | Đối chứng | Chênh trung bình ± SD seed | Fold thắng | Cổng |
|---|---|---:|---:|---|
| scratch | scratch / edge_free | -0.0005 ± 0.0042 | 8/14 | Không đạt |
| scratch | scratch / shuffled | -0.0026 ± 0.0024 | 5/14 | Không đạt |
| scratch | RF / none | 0.0085 ± 0.0078 | 10/14 | Đạt |
| scratch | MLP / none | -0.0058 ± 0.0089 | 5/14 | Không đạt |
| transfer | transfer / edge_free | -0.0013 ± 0.0043 | 5/14 | Không đạt |
| transfer | transfer / shuffled | -0.0016 ± 0.0013 | 5/14 | Không đạt |
| transfer | RF / none | 0.0082 ± 0.0062 | 10/14 | Đạt |
| transfer | MLP / none | -0.0060 ± 0.0086 | 4/14 | Không đạt |
