# GNN-P v2 — dự báo ba horizon

Thăm dò trên dữ liệu RCAEval đã dùng để chọn mô hình. Giữ đúng các tập fit/val của 14 split đã khóa, CPU và ba seed. Giao thức [PREREG.md](PREREG.md) được commit tại `423def6` trước A1; runner A2 tại `736e6a9` trước fit. Không giải mã nhãn niêm phong.

## A1 — Cổng dữ liệu đạt

| Horizon từ lúc tiêm | Ca đo được / 735 | Lượt nút đo được | Lượt dương mới / tổng dương | OB / SS / TT, dương mới |
|---|---:|---:|---:|---:|
| H1 [61,121) | 274 | 736 | 57 / 424 | 8 / 34 / 15 |
| H2 [121,241) | 273 | 732 | 104 / 513 | 15 / 74 / 15 |
| H3 [241,361) | 270 | 726 | 118 / 518 | 17 / 81 / 20 |

Có **279 lượt dương mới**, vượt ngưỡng **100** đã đăng ký, tương ứng **132 cặp ca–nút duy nhất** thuộc **86 ca**. Một nút có thể dương ở nhiều horizon; không coi 279 lượt là 279 quan sát độc lập. SS đóng góp 189/279 lượt. H2 và H3 có nhiều cặp bin hơn H1, nên số dương giữa các horizon cũng phản ánh số cơ hội vượt điều kiện nhãn. [Số đếm theo hệ thống, horizon và fit/val từng fold](A1_COUNTS.csv) · [Cổng A1 và hash](A1_GATE.json)

## A2 — Nested CV và cổng đồ thị

Chọn L2 ở 1/14 fold, L3 ở 13/14 fold. Inner GroupKFold chỉ chạy trong fit. Mask loss giới hạn ở nút chưa bất thường sớm. Sau fit, đánh giá cả hai nguồn gốc và cả hai nhóm nút.

Theo cổng chính (gốc RF, nhóm mới), **không đạt cổng đồ thị**.

**Đóng GNN-P.** Dữ liệu đạt cổng A1 với **279 lượt dương mới**. GATv2 cạnh thật thua max z sớm **−0,0146 AP** và thua bản xáo cạnh **−0,0079 AP** theo trung bình ghép cặp, trên nhóm mới bị ảnh hưởng với gốc RF. Trong phép thử này, đồ thị không giúp dự báo lan truyền trên RCAEval v2. Đây là kết quả thăm dò trên dữ liệu đã dùng. Mức tăng so với RF/MLP cùng đặc trưng nhỏ hơn SD giữa seed. MLP có cảnh báo chưa hội tụ ở giới hạn 200 vòng trong một số lượt; giữ nguyên kết quả theo cấu hình đã đăng ký.

| Đối chứng | Fold cạnh thật thắng / 14 | Chênh AP trung bình | SD chênh giữa seed | Đạt |
|---|---:|---:|---:|---|
| max_z | 3/14 | -0.0146 | 0.0065 | Không |
| RF | 7/14 | 0.0007 | 0.0098 | Không |
| MLP | 8/14 | 0.0017 | 0.0111 | Không |
| GATv2_shuffled | 5/14 | -0.0079 | 0.0146 | Không |

### AP theo horizon và trục

Mỗi ô là trung bình các fold có AP xác định: AP theo ca / AP gộp trong fold. Fit và val vẫn ở trong dữ liệu đã dùng để chọn mô hình.

| Trục | Gốc | Horizon | Nhóm | Max z | RF | MLP | GATv2 thật | GATv2 xáo |
|---|---|---|---|---:|---:|---:|---:|---:|
| system | oracle | H1 | new | 0.8903 / 0.6191 | 0.8625 / 0.5786 | 0.8657 / 0.5494 | 0.8449 / 0.4900 | 0.8537 / 0.4613 |
| system | oracle | H1 | all | 0.9175 / 0.8498 | 0.9192 / 0.8183 | 0.9007 / 0.8041 | 0.8948 / 0.7040 | 0.8999 / 0.7485 |
| system | oracle | H2 | new | 0.9687 / 0.8609 | 0.9593 / 0.8020 | 0.9615 / 0.8710 | 0.9303 / 0.7674 | 0.9641 / 0.7538 |
| system | oracle | H2 | all | 0.9729 / 0.9293 | 0.9514 / 0.9094 | 0.9429 / 0.9120 | 0.9478 / 0.8951 | 0.9375 / 0.8961 |
| system | oracle | H3 | new | 0.9840 / 0.8492 | 0.9837 / 0.7988 | 0.9708 / 0.7835 | 0.9541 / 0.7682 | 0.9662 / 0.7189 |
| system | oracle | H3 | all | 0.9585 / 0.9053 | 0.9277 / 0.8752 | 0.9329 / 0.8835 | 0.9404 / 0.8620 | 0.9406 / 0.8737 |
| system | rf_top1 | H1 | new | 0.8903 / 0.6191 | 0.8625 / 0.5786 | 0.8657 / 0.5494 | 0.8449 / 0.4900 | 0.8537 / 0.4613 |
| system | rf_top1 | H1 | all | 0.9175 / 0.8498 | 0.9192 / 0.8177 | 0.9007 / 0.8037 | 0.8948 / 0.7039 | 0.8999 / 0.7484 |
| system | rf_top1 | H2 | new | 0.9687 / 0.8609 | 0.9593 / 0.8020 | 0.9615 / 0.8710 | 0.9303 / 0.7674 | 0.9641 / 0.7538 |
| system | rf_top1 | H2 | all | 0.9729 / 0.9293 | 0.9501 / 0.9080 | 0.9429 / 0.9119 | 0.9478 / 0.8953 | 0.9375 / 0.8967 |
| system | rf_top1 | H3 | new | 0.9840 / 0.8492 | 0.9837 / 0.7988 | 0.9708 / 0.7835 | 0.9541 / 0.7682 | 0.9662 / 0.7189 |
| system | rf_top1 | H3 | all | 0.9585 / 0.9053 | 0.9284 / 0.8747 | 0.9329 / 0.8827 | 0.9404 / 0.8620 | 0.9396 / 0.8735 |
| fault_type | oracle | H1 | new | 0.9451 / 0.6445 | 0.9286 / 0.6957 | 0.9317 / 0.5822 | 0.9508 / 0.6073 | 0.9646 / 0.5401 |
| fault_type | oracle | H1 | all | 0.9520 / 0.8324 | 0.9455 / 0.8597 | 0.9432 / 0.8254 | 0.9377 / 0.7650 | 0.9213 / 0.7258 |
| fault_type | oracle | H2 | new | 0.9766 / 0.8262 | 0.9724 / 0.8918 | 0.9625 / 0.8767 | 0.9644 / 0.8129 | 0.9698 / 0.8066 |
| fault_type | oracle | H2 | all | 0.9727 / 0.9055 | 0.9704 / 0.9438 | 0.9636 / 0.8972 | 0.9617 / 0.9026 | 0.9533 / 0.8916 |
| fault_type | oracle | H3 | new | 0.9745 / 0.7944 | 0.9441 / 0.8617 | 0.9456 / 0.8391 | 0.9585 / 0.8033 | 0.9510 / 0.7986 |
| fault_type | oracle | H3 | all | 0.9633 / 0.8715 | 0.9646 / 0.9282 | 0.9624 / 0.8841 | 0.9588 / 0.8872 | 0.9541 / 0.8778 |
| fault_type | rf_top1 | H1 | new | 0.9451 / 0.6445 | 0.9286 / 0.6819 | 0.9309 / 0.5795 | 0.9514 / 0.5922 | 0.9646 / 0.5402 |
| fault_type | rf_top1 | H1 | all | 0.9520 / 0.8324 | 0.9449 / 0.8578 | 0.9433 / 0.8252 | 0.9387 / 0.7657 | 0.9211 / 0.7266 |
| fault_type | rf_top1 | H2 | new | 0.9766 / 0.8262 | 0.9735 / 0.8911 | 0.9670 / 0.8509 | 0.9633 / 0.8043 | 0.9706 / 0.8025 |
| fault_type | rf_top1 | H2 | all | 0.9727 / 0.9055 | 0.9703 / 0.9420 | 0.9638 / 0.8954 | 0.9627 / 0.9015 | 0.9546 / 0.8912 |
| fault_type | rf_top1 | H3 | new | 0.9745 / 0.7944 | 0.9456 / 0.8607 | 0.9480 / 0.8004 | 0.9566 / 0.7990 | 0.9512 / 0.7974 |
| fault_type | rf_top1 | H3 | all | 0.9633 / 0.8715 | 0.9650 / 0.9269 | 0.9622 / 0.8811 | 0.9596 / 0.8871 | 0.9541 / 0.8785 |

[Từng horizon, fold, hệ thống, seed và mẫu số](A2_RESULTS.csv) · [Tổng hợp theo hệ thống](A2_AGGREGATE.csv) · [Chọn độ sâu](A2_SELECTION.json) · [Chi tiết cổng](A2_GATE.json).
Không giải mã nhãn niêm phong. Không chạy tiêm lỗi hoặc huấn luyện GNN3.
