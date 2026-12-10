# Phần 2 — GNN0 vai trò

Thăm dò / kiểm định chéo trên dữ liệu RCAEval đã dùng. GNN0 P2 giữ một hệ thống. Mốc GATv2 lịch sử tái lập đúng 9/9 lượt fold–seed.

| Phương pháp | Cạnh | Macro-F1 L1 | Macro-F1 L2_COARSE |
|---|---|---:|---:|
| MLP | none | 0.1602 | 0.0521 |
| RF | none | 0.1721 | 0.0429 |
| scratch | edge_free | 0.2626 | 0.0588 |
| scratch | real | 0.2620 | 0.0587 |
| scratch | shuffled | 0.2583 | 0.0582 |
| transfer | edge_free | 0.1809 | 0.0415 |
| transfer | real | 0.2108 | 0.0530 |
| transfer | shuffled | 0.2090 | 0.0508 |

v2-rule vẫn là nguồn vai trò chính. GNN0 abstain 13/13 trường hợp T4/unknown; độ đúng gợi ý chưa tính được.
MLP có cảnh báo chạm giới hạn 200 vòng. Không điều chỉnh sau khi xem kết quả.

[Theo hệ thống và seed](RESULTS.csv) · [Mốc majority, ngẫu nhiên 95%, RF STRICT và node2vec](../../rw-baselines/GNN0.csv) · [Chọn/abstain](CHOICES.json)
