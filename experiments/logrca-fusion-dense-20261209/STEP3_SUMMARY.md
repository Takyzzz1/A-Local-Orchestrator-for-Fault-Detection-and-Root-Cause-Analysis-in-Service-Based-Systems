# Prompt B · Late Fusion trên development

Fit trên logit OOF, chấm trên val. GATv2 FULL giữ nguyên độ sâu L chọn trên fit ở Prompt A. P1 và P3 nhận RF_full cho GNN2 RCAEval, RF_diagnostic và max_z sớm cho GNN-P, RF_diagnostic cho GNN1 và RF_STRICT cho GNN0. GNN2 Corpus B dùng RF chẩn đoán cùng hợp đồng dữ liệu.

MLP dùng đặc trưng random walk tính từ cạnh. So sánh GATv2 với MLP đo phần giá trị bổ sung của truyền tin khi đã có đặc trưng đồ thị. P3-Dense bỏ cạnh và xáo cạnh chỉ thay logit nguồn GATv2, giữ nguyên MLP, RF và max_z. P3-GATv2 đồng thời áp đối chứng vào cạnh của tầng hợp nhất. Dense không GAT bỏ hẳn kênh logit GATv2.

P2 bốn head bị chặn vì thiếu ánh xạ chung theo hàng, nhóm và thời điểm. GNN0 là snapshot hệ thống, GNN1 có hai cửa sổ, còn GNN2 và GNN-P dùng snapshot sớm theo ca. P3 ghép GNN2–GNN-P khi khóa, catalog, cutoff và từng block OOF khớp. Các head còn lại dùng kênh cùng nhiệm vụ.

| Tập / head / trục | n duy nhất / lượt val | Mốc mạnh nhất | MLP | GATv2 FULL | P1 | P2 | P3-Dense | P3-GATv2 | Dense không GAT | Dense bỏ cạnh | Dense xáo cạnh |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| corpus/fault/family | 168 / 168 | MLP 0.9476 | 0.9476 | 0.9443 | 0.9452 | BLOCKED | 0.9459 | 0.9521 | 0.9476 | 0.9488 | 0.9467 |
| corpus/impact/family | 168 / 168 | MLP 0.9631 | 0.9631 | 0.9722 | 0.9713 | BLOCKED | 0.9709 | 0.9552 | 0.9648 | 0.9680 | 0.9619 |
| corpus/root/family | 168 / 168 | MLP 0.8156 | 0.8156 | 0.8156 | 0.8600 | BLOCKED | 0.8511 | 0.8489 | 0.8311 | 0.8222 | 0.8156 |
| rcaeval/fault/fault_type | 466 / 1575 | RF_diagnostic 0.9402 | 0.9352 | 0.9600 | 0.9594 | BLOCKED | 0.9588 | 0.9555 | 0.9493 | 0.9524 | 0.9582 |
| rcaeval/fault/system | 221 / 295 | MLP 0.9668 | 0.9668 | 0.9770 | 0.9815 | BLOCKED | 0.9812 | 0.9670 | 0.9759 | 0.9822 | 0.9809 |
| rcaeval/impact/fault_type | 466 / 1575 | max_z 0.9654 | 0.9443 | 0.9578 | 0.9430 | BLOCKED | 0.9499 | 0.9463 | 0.9497 | 0.9543 | 0.9496 |
| rcaeval/impact/system | 221 / 295 | RF_diagnostic 0.9497 | 0.9271 | 0.9329 | 0.9361 | BLOCKED | 0.9345 | 0.9216 | 0.9544 | 0.9373 | 0.9319 |
| rcaeval/role/system | 89 / 89 | RF_STRICT 0.3296 | 0.1972 | 0.1507 | 0.1753 | BLOCKED | 0.2303 | 0.2048 | 0.1817 | 0.2422 | 0.2567 |
| rcaeval/root/fault_type | 466 / 1575 | RF_full 0.8316 | 0.8099 | 0.8412 | 0.8607 | BLOCKED | 0.8231 | 0.8040 | 0.8120 | 0.8170 | 0.8168 |
| rcaeval/root/system | 221 / 295 | RF_full 0.8676 | 0.8331 | 0.8621 | 0.8814 | BLOCKED | 0.8549 | 0.8372 | 0.8280 | 0.8504 | 0.8537 |

## CI theo fold và SD giữa seed

| Phạm vi | Mô hình | Δ so với mốc | CI 95% | SD | Bỏ cạnh | Xáo cạnh | Cổng |
|---|---|---:|---|---:|---:|---:|---|
| corpus/fault/family | P1 | -0.0024 | [-0.0071; 0.0000] | 0.0011 | 0.9482 | 0.9466 | FAIL |
| corpus/fault/family | P3-dense | -0.0016 | [-0.0049; 0.0000] | 0.0011 | 0.9488 | 0.9467 | FAIL |
| corpus/fault/family | P3-gatv2 | 0.0046 | [0.0000; 0.0138] | 0.0053 | 0.9442 | 0.9517 | FAIL |
| corpus/impact/family | P1 | 0.0081 | [0.0000; 0.0244] | 0.0053 | 0.9631 | 0.9646 | FAIL |
| corpus/impact/family | P3-dense | 0.0078 | [0.0000; 0.0233] | 0.0033 | 0.9680 | 0.9619 | FAIL |
| corpus/impact/family | P3-gatv2 | -0.0080 | [-0.0239; 0.0000] | 0.0135 | 0.9700 | 0.9559 | FAIL |
| corpus/root/family | P1 | 0.0444 | [0.0000; 0.1333] | 0.0751 | 0.8156 | 0.8156 | FAIL |
| corpus/root/family | P3-dense | 0.0356 | [-0.0267; 0.1333] | 0.1128 | 0.8222 | 0.8156 | FAIL |
| corpus/root/family | P3-gatv2 | 0.0333 | [-0.1000; 0.2000] | 0.1529 | 0.8333 | 0.8181 | FAIL |
| rcaeval/fault/fault_type | P1 | 0.0193 | [0.0169; 0.0219] | 0.0013 | 0.9535 | 0.9587 | BLOCKED |
| rcaeval/fault/fault_type | P3-dense | 0.0186 | [0.0161; 0.0214] | 0.0015 | 0.9524 | 0.9582 | BLOCKED |
| rcaeval/fault/fault_type | P3-gatv2 | 0.0153 | [0.0114; 0.0191] | 0.0005 | 0.9511 | 0.9555 | BLOCKED |
| rcaeval/fault/system | P1 | 0.0147 | [0.0063; 0.0227] | 0.0004 | 0.9827 | 0.9815 | BLOCKED |
| rcaeval/fault/system | P3-dense | 0.0144 | [0.0072; 0.0218] | 0.0004 | 0.9822 | 0.9809 | BLOCKED |
| rcaeval/fault/system | P3-gatv2 | 0.0002 | [-0.0158; 0.0087] | 0.0051 | 0.9679 | 0.9675 | BLOCKED |
| rcaeval/impact/fault_type | P1 | -0.0224 | [-0.0276; -0.0165] | 0.0008 | 0.9474 | 0.9438 | FAIL |
| rcaeval/impact/fault_type | P3-dense | -0.0155 | [-0.0202; -0.0103] | 0.0040 | 0.9543 | 0.9496 | FAIL |
| rcaeval/impact/fault_type | P3-gatv2 | -0.0191 | [-0.0266; -0.0111] | 0.0021 | 0.9495 | 0.9522 | FAIL |
| rcaeval/impact/system | P1 | -0.0135 | [-0.0517; 0.0111] | 0.0112 | 0.9411 | 0.9396 | FAIL |
| rcaeval/impact/system | P3-dense | -0.0151 | [-0.0380; 0.0111] | 0.0080 | 0.9373 | 0.9319 | FAIL |
| rcaeval/impact/system | P3-gatv2 | -0.0281 | [-0.0575; 0.0000] | 0.0085 | 0.9287 | 0.9272 | FAIL |
| rcaeval/role/system | P1 | -0.1543 | [-0.3181; -0.0011] | 0.0180 | 0.1773 | 0.1774 | FAIL |
| rcaeval/role/system | P3-dense | -0.0993 | [-0.2277; 0.0448] | 0.0708 | 0.2422 | 0.2567 | FAIL |
| rcaeval/role/system | P3-gatv2 | -0.1248 | [-0.3511; 0.0478] | 0.0495 | 0.1818 | 0.1859 | FAIL |
| rcaeval/root/fault_type | P1 | 0.0291 | [0.0154; 0.0440] | 0.0036 | 0.8580 | 0.8458 | FAIL |
| rcaeval/root/fault_type | P3-dense | -0.0085 | [-0.0249; 0.0085] | 0.0217 | 0.8170 | 0.8168 | FAIL |
| rcaeval/root/fault_type | P3-gatv2 | -0.0276 | [-0.0379; -0.0185] | 0.0181 | 0.8199 | 0.8079 | FAIL |
| rcaeval/root/system | P1 | 0.0138 | [0.0065; 0.0248] | 0.0017 | 0.8791 | 0.8755 | FAIL |
| rcaeval/root/system | P3-dense | -0.0127 | [-0.0425; 0.0213] | 0.0238 | 0.8504 | 0.8537 | FAIL |
| rcaeval/root/system | P3-gatv2 | -0.0305 | [-0.0425; -0.0135] | 0.0061 | 0.8614 | 0.8431 | FAIL |

## GNN2 Corpus B theo từng seed

| Mô hình | 1305 | 1306 | 1307 | SD |
|---|---:|---:|---:|---:|
| MLP P0 | 0.8200 | 0.8133 | 0.8133 | 0.0038 |
| GATv2 FULL P0 | 0.7533 | 0.9467 | 0.7467 | 0.1136 |
| P1 | 0.8200 | 0.9467 | 0.8133 | 0.0751 |
| P3-dense | 0.7267 | 0.9467 | 0.8800 | 0.1128 |
| P3-gatv2 | 0.9200 | 0.9533 | 0.6733 | 0.1529 |

## Trọng số P1

Từng tệp FUSION lưu trọng số các nguồn và CI 95% bootstrap theo nhóm fit. Bảng dưới báo trọng số trung bình của từng nguồn và CI 95% của GATv2, bootstrap theo fold sau khi lấy trung bình ba seed.

| Phạm vi | Trọng số theo nguồn | CI 95% của GATv2 |
|---|---|---|
| corpus/fault/family | GATv2_FULL 1.2310, MLP 1.6050, RF_diagnostic 0.4800 | [0.9711; 1.4724] |
| corpus/impact/family | GATv2_FULL 0.6809, MLP 1.4264, RF_diagnostic 0.7697, max_z 0.1705 | [0.3326; 1.0386] |
| corpus/root/family | GATv2_FULL 1.2413, MLP 0.4276, RF_diagnostic 0.0000 | [1.0969; 1.3858] |
| rcaeval/fault/fault_type | GATv2_FULL 1.1802, MLP 0.6185, RF_diagnostic 1.2395 | [1.1035; 1.2571] |
| rcaeval/fault/system | GATv2_FULL 1.0524, MLP 0.5082, RF_diagnostic 1.4008 | [1.0133; 1.1167] |
| rcaeval/impact/fault_type | GATv2_FULL 0.4451, MLP 0.1524, RF_diagnostic 0.8579, max_z 0.9407 | [0.3364; 0.5503] |
| rcaeval/impact/system | GATv2_FULL 0.3781, MLP 0.0175, RF_diagnostic 0.6255, max_z 0.4386 | [0.0521; 0.6026] |
| rcaeval/role/system | GATv2_FULL 0.1084, MLP 0.2493, RF_STRICT 0.0000 | [0.0000; 0.1886] |
| rcaeval/root/fault_type | GATv2_FULL 1.1637, MLP 0.0424, RF_full 1.6470 | [1.0087; 1.3079] |
| rcaeval/root/system | GATv2_FULL 0.8241, MLP 0.1925, RF_full 1.9639 | [0.7059; 0.9331] |

GNN0: macro-F1 L1 tốt nhất của P1/P3 đạt 0.2303. Khuyến nghị dùng resolver luật làm chính vì điểm dưới 0,70.

GNN1 RCAEval thiếu probe tương ứng nên cổng vẫn BLOCKED. Corpus B thiếu nhãn vai trò cùng taxonomy. Fold RCAEval có ID lặp giữa các lát val. Các kết quả chỉ có tính thăm dò. Holdout vẫn niêm phong.
