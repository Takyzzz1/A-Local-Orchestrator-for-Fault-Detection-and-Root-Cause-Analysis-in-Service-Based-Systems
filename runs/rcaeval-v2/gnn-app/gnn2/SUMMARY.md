# GNN2 xếp hạng nguyên nhân gốc

Thăm dò trên dữ liệu đã dùng để chọn mô hình. Các số bên dưới là trung bình fold trong từng seed rồi trung bình ± SD giữa các seed. Xem `RESULTS.csv` để tra từng fold và hệ thống.

`GNN-hybrid` nhận thêm điểm RF cross-fit, và được báo riêng. Gốc cấp cho GNN-P lấy từ GATv2 thuần được chọn trong tập học.

Mốc GATv2 lịch sử tái lập Hit@1 0,80426526. Các biến thể mới thấp hơn: scratch 0,7649, chuyển encoder 0,7558 và hybrid 0,7686. Scratch cạnh thật hơn bản xáo 0,0095 và thắng 11/14 fold, nhưng thấp hơn MLP cùng đặc trưng (0,7889) và RF cùng đặc trưng (0,8095). Chưa đạt cổng đồ thị. MLP có lượt chạm giới hạn 200 vòng.

Trong 450 lượt đoán sai của checkpoint thuần được chọn trong fit, 92 là hàng xóm trực tiếp, 74 cách hai bước và 284 xa hơn hoặc không nối. Theo thứ tự hàng xóm / hai bước / xa, OB có 31 / 8 / 107, SS có 59 / 35 / 0, TT có 2 / 31 / 177. Một ca có thể xuất hiện ở nhiều fold. `ERRORS.csv` giữ hệ thống, họ lỗi, chiều gọi và hạng gốc từng lượt.

[Pha B và mốc lịch sử](../../gnn12-phaseA/GNN2_PHASEB.csv) · [Personalized PageRank](../../rw-baselines/GNN2.csv) · [Ca sai theo khoảng cách](ERRORS.csv)

| Mô hình | Cạnh | Hệ thống | hit_at_1 | hit_at_3 | mrr |
|---|---|---|---:|---:|---:|
| GNN-hybrid | edge_free | OB | 0.8272 ± 0.0084 | 0.9522 ± 0.0065 | 0.8948 ± 0.0038 |
| GNN-hybrid | edge_free | SS | 0.8758 ± 0.0170 | 0.9539 ± 0.0064 | 0.9214 ± 0.0092 |
| GNN-hybrid | edge_free | TT | 0.5785 ± 0.0069 | 0.7622 ± 0.0081 | 0.6965 ± 0.0044 |
| GNN-hybrid | edge_free | all | 0.7825 ± 0.0094 | 0.9046 ± 0.0026 | 0.8546 ± 0.0042 |
| GNN-hybrid | real | OB | 0.8119 ± 0.0019 | 0.9506 ± 0.0053 | 0.8874 ± 0.0020 |
| GNN-hybrid | real | SS | 0.8626 ± 0.0181 | 0.9612 ± 0.0043 | 0.9134 ± 0.0108 |
| GNN-hybrid | real | TT | 0.5711 ± 0.0123 | 0.8143 ± 0.0065 | 0.7099 ± 0.0101 |
| GNN-hybrid | real | all | 0.7686 ± 0.0081 | 0.9188 ± 0.0026 | 0.8512 ± 0.0056 |
| GNN-hybrid | shuffled | OB | 0.8124 ± 0.0086 | 0.9544 ± 0.0055 | 0.8873 ± 0.0031 |
| GNN-hybrid | shuffled | SS | 0.8478 ± 0.0206 | 0.9460 ± 0.0178 | 0.9023 ± 0.0149 |
| GNN-hybrid | shuffled | TT | 0.5766 ± 0.0117 | 0.7649 ± 0.0121 | 0.6957 ± 0.0094 |
| GNN-hybrid | shuffled | all | 0.7653 ± 0.0077 | 0.9033 ± 0.0038 | 0.8440 ± 0.0053 |
| MLP | none | OB | 0.8216 ± 0.0060 | 0.9298 ± 0.0069 | 0.8819 ± 0.0034 |
| MLP | none | SS | 0.8632 ± 0.0130 | 0.9537 ± 0.0058 | 0.9125 ± 0.0082 |
| MLP | none | TT | 0.6297 ± 0.0080 | 0.7718 ± 0.0043 | 0.7267 ± 0.0032 |
| MLP | none | all | 0.7889 ± 0.0075 | 0.8976 ± 0.0008 | 0.8539 ± 0.0040 |
| RF | none | OB | 0.8744 ± 0.0082 | 0.9573 ± 0.0014 | 0.9203 ± 0.0042 |
| RF | none | SS | 0.8598 ± 0.0020 | 0.9522 ± 0.0096 | 0.9106 ± 0.0023 |
| RF | none | TT | 0.6422 ± 0.0118 | 0.8327 ± 0.0051 | 0.7523 ± 0.0059 |
| RF | none | all | 0.8095 ± 0.0034 | 0.9231 ± 0.0033 | 0.8736 ± 0.0015 |
| max_z | none | OB | 0.7938 ± 0.0000 | 0.9540 ± 0.0000 | 0.8786 ± 0.0000 |
| max_z | none | SS | 0.6513 ± 0.0000 | 0.9582 ± 0.0000 | 0.8017 ± 0.0000 |
| max_z | none | TT | 0.2127 ± 0.0000 | 0.5418 ± 0.0000 | 0.4392 ± 0.0000 |
| max_z | none | all | 0.5807 ± 0.0000 | 0.8505 ± 0.0000 | 0.7312 ± 0.0000 |
| scratch | edge_free | OB | 0.7944 ± 0.0080 | 0.9577 ± 0.0040 | 0.8787 ± 0.0047 |
| scratch | edge_free | SS | 0.8734 ± 0.0059 | 0.9534 ± 0.0026 | 0.9194 ± 0.0027 |
| scratch | edge_free | TT | 0.5872 ± 0.0050 | 0.7522 ± 0.0203 | 0.7001 ± 0.0028 |
| scratch | edge_free | all | 0.7715 ± 0.0044 | 0.9038 ± 0.0034 | 0.8485 ± 0.0014 |
| scratch | real | OB | 0.7899 ± 0.0092 | 0.9496 ± 0.0052 | 0.8759 ± 0.0024 |
| scratch | real | SS | 0.8624 ± 0.0080 | 0.9634 ± 0.0073 | 0.9130 ± 0.0052 |
| scratch | real | TT | 0.5878 ± 0.0072 | 0.8085 ± 0.0044 | 0.7185 ± 0.0023 |
| scratch | real | all | 0.7649 ± 0.0069 | 0.9166 ± 0.0040 | 0.8488 ± 0.0032 |
| scratch | shuffled | OB | 0.7859 ± 0.0111 | 0.9538 ± 0.0023 | 0.8733 ± 0.0062 |
| scratch | shuffled | SS | 0.8520 ± 0.0176 | 0.9512 ± 0.0110 | 0.9050 ± 0.0117 |
| scratch | shuffled | TT | 0.5687 ± 0.0053 | 0.7620 ± 0.0137 | 0.6899 ± 0.0026 |
| scratch | shuffled | all | 0.7554 ± 0.0020 | 0.9035 ± 0.0075 | 0.8384 ± 0.0033 |
| transfer | edge_free | OB | 0.7976 ± 0.0040 | 0.9597 ± 0.0052 | 0.8800 ± 0.0008 |
| transfer | edge_free | SS | 0.8731 ± 0.0044 | 0.9524 ± 0.0022 | 0.9191 ± 0.0020 |
| transfer | edge_free | TT | 0.5707 ± 0.0088 | 0.7556 ± 0.0077 | 0.6930 ± 0.0045 |
| transfer | edge_free | all | 0.7685 ± 0.0030 | 0.9048 ± 0.0033 | 0.8472 ± 0.0016 |
| transfer | real | OB | 0.7818 ± 0.0108 | 0.9532 ± 0.0048 | 0.8715 ± 0.0040 |
| transfer | real | SS | 0.8651 ± 0.0044 | 0.9643 ± 0.0044 | 0.9142 ± 0.0021 |
| transfer | real | TT | 0.5593 ± 0.0104 | 0.8025 ± 0.0190 | 0.6992 ± 0.0068 |
| transfer | real | all | 0.7558 ± 0.0033 | 0.9173 ± 0.0060 | 0.8430 ± 0.0009 |
| transfer | shuffled | OB | 0.7839 ± 0.0116 | 0.9493 ± 0.0046 | 0.8716 ± 0.0039 |
| transfer | shuffled | SS | 0.8551 ± 0.0052 | 0.9453 ± 0.0111 | 0.9059 ± 0.0043 |
| transfer | shuffled | TT | 0.5631 ± 0.0105 | 0.7588 ± 0.0156 | 0.6879 ± 0.0124 |
| transfer | shuffled | all | 0.7545 ± 0.0031 | 0.8994 ± 0.0068 | 0.8377 ± 0.0027 |

## Chênh lệch cạnh thật

| Mô hình | Đối chứng | Chênh trung bình ± SD seed | Fold thắng | Cổng |
|---|---|---:|---:|---|
| GNN-hybrid | GNN-hybrid / edge_free | -0.0139 ± 0.0070 | 1/14 | Không đạt |
| GNN-hybrid | GNN-hybrid / shuffled | 0.0034 ± 0.0096 | 8/14 | Không đạt |
| GNN-hybrid | RF / none | -0.0409 ± 0.0077 | 1/14 | Không đạt |
| GNN-hybrid | MLP / none | -0.0202 ± 0.0068 | 3/14 | Không đạt |
| GNN-hybrid | max_z / none | 0.1879 ± 0.0081 | 14/14 | Đạt |
| scratch | scratch / edge_free | -0.0067 ± 0.0104 | 3/14 | Không đạt |
| scratch | scratch / shuffled | 0.0095 ± 0.0066 | 11/14 | Đạt |
| scratch | RF / none | -0.0446 ± 0.0060 | 2/14 | Không đạt |
| scratch | MLP / none | -0.0240 ± 0.0075 | 2/14 | Không đạt |
| scratch | max_z / none | 0.1841 ± 0.0069 | 14/14 | Đạt |
| transfer | transfer / edge_free | -0.0127 ± 0.0041 | 3/14 | Không đạt |
| transfer | transfer / shuffled | 0.0014 ± 0.0034 | 9/14 | Không đạt |
| transfer | RF / none | -0.0537 ± 0.0047 | 0/14 | Không đạt |
| transfer | MLP / none | -0.0330 ± 0.0052 | 2/14 | Không đạt |
| transfer | max_z / none | 0.1751 ± 0.0033 | 14/14 | Đạt |
