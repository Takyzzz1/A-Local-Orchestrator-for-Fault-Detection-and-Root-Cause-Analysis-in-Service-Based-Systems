# Mốc random walk RCAEval

Thăm dò trên dev đã dùng để chọn mô hình. [Đăng ký trước](PREREG_RW.md) commit tại `535c589`. Chọn tham số trên fit, chấm trên val của đúng split đã khóa. Không giải mã nhãn niêm phong, không chấm thêm outer.

## Tổng hợp chính

GNN0 dùng Macro-F1 L1; GNN2 dùng Hit@1; GNN-P dùng AP theo ca nhóm mới với gốc RF, trung bình đều horizon có điểm trong fold. Mỗi cột GNN2/GNN-P báo trục hệ thống / trục họ lỗi riêng.

| Nhiệm vụ | Random walk cạnh thật | GATv2 cạnh thật | Mốc không truyền tin mạnh nhất |
|---|---:|---:|---|
| GNN0 | 0.2751 | 0.2621 / 0.2810 | RF_STRICT: 0.3462 |
| GNN2 | 0.5540/0.5890 | 0.8181/0.8005 | RF_full: 0.8647/0.8322 |
| GNN-P | 0.9057/0.8968 | 0.9098/0.9571 | max_z: 0.9477/0.9654 |

GATv2 L2/L3 ở hàng GNN0 là hai độ sâu lịch sử, không phải mức taxonomy. Không có điểm L2_COARSE lịch sử cho GATv2. RF đầy đủ của GNN2 không truyền tin nhưng có đặc trưng cấu trúc tĩnh.

**Cả ba nhiệm vụ không đạt cổng.** GNN-P là trường hợp duy nhất có tín hiệu so với bản xáo, nhưng PPR cạnh thật vẫn thua max z sớm ở cả 14 fold. GNN0 dùng embedding ngữ cảnh cấu trúc chung từ walk thiên lệch node2vec để căn chỉnh ba hệ thống; RF được fit lại trực tiếp trên L2_COARSE nên điểm RF STRICT L1 có thể khác điểm lịch sử fit trên L2 mịn. Mốc max z của GNN2 khớp cả 53 lát fold–hệ thống đã lưu, với sai khác số học tối đa 3,33 × 10⁻¹⁶.

## Cổng theo fold

| Nhiệm vụ | Đối chứng | Thắng / tổng fold | Chênh trung bình | SD giữa seed | Đạt |
|---|---|---:|---:|---:|---|
| GNN0 | RF_STRICT | 1/3 | -0.0710 | 0.0400 | Không |
| GNN0 | rw_shuffled | 1/3 | -0.0352 | 0.0743 | Không |
| GNN2 | RF_full | 0/14 | -0.2577 | 0.0000 | Không |
| GNN2 | ppr_shuffled | 6/14 | 0.0010 | 0.0052 | Không |
| GNN-P | max_z | 0/14 | -0.0629 | 0.0000 | Không |
| GNN-P | ppr_shuffled | 11/14 | 0.0528 | 0.0162 | Có |

## GNN0 theo hệ thống

Mỗi ô là Macro-F1 L1 / L2_COARSE. Các RF là trung bình 5 seed. Frequency-random là trung bình 1.000 lượt và khoảng 95% từng hệ thống có trong CSV.

| Hệ thống | RF STRICT | Random walk thật | Xáo cạnh | Lớp phổ biến nhất | Ngẫu nhiên theo tỷ lệ |
|---|---:|---:|---:|---:|---:|
| OB | 0.5615 / 0.0830 | 0.3948 / 0.0746 | 0.3920 / 0.0925 | 0.3000 / 0.0893 | 0.2481 / 0.0672 |
| SS | 0.1750 / 0.0000 | 0.1763 / 0.0000 | 0.2653 / 0.0255 | 0.1053 / 0.0000 | 0.1652 / 0.0369 |
| TT | 0.3020 / 0.0461 | 0.2543 / 0.0487 | 0.2739 / 0.0536 | 0.1277 / 0.0642 | 0.1799 / 0.0641 |

## GNN2 và GNN-P

[Bảng ghép theo fold, hệ thống, horizon và seed](FOLD_COMPARISON.csv) · [Trung bình fold theo hệ thống và horizon](SYSTEM_COMPARISON.csv) · [Tham số được chọn từ fit](SELECTED.csv). GNN2 có Hit@1, Hit@3 và MRR. GNN-P có AP theo ca, AP gộp trong fold và tỷ lệ dương, cho toàn bộ/nhóm mới và cả hai chế độ gốc. Các bảng gốc [GNN0](GNN0.csv), [GNN2](GNN2.csv) và [GNN-P](GNNP.csv) giữ mẫu số.

GNN1 đã đóng ở bài toán phát hiện từ cửa sổ metric. GNN3 thiếu dữ liệu hành động–kết quả được xác minh. Không chạy random walk cho hai nhiệm vụ này.
