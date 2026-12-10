# Quy tắc chọn sản phẩm · Prompt C

Quy tắc sửa đổi được chốt trước khi hiệu chỉnh và refit. Prompt B cho thấy P1 GNN2 có điểm dev cao nhất và vượt RF_full với CI dương. Chọn trong P0 từng mô hình, P1, P3-Dense, RF và max_z theo điểm dev. Riêng P3-Dense xét cả bản không GAT theo yêu cầu. Dùng hai trục RCAEval có trọng số bằng nhau. Khi chênh lệch với điểm cao nhất dưới 0,005, ưu tiên SD giữa seed thấp hơn. Corpus B dùng kiểm tra độ ổn định, không chi phối lựa chọn sản phẩm RCAEval.

| Nhiệm vụ | Chọn | Điểm dev và quyết định |
|---|---|---|
| GNN1 | P1 | AUC 0,970475, SD 0,000590. P3-Dense 0,969996/SD 0,000652 và GATv2 FULL 0,968471/SD 0,001034 nằm trong dải 0,005. |
| GNN2 | P1 | Hit@1 0,871067, SD 0,002654. RF_full 0,849609 và GATv2 FULL 0,851679. |
| GNN-P | max_z sớm | AP nhóm mới 0,956531, SD 0. P3-Dense không GAT 0,952030/SD 0,007274 và RF_diagnostic 0,947592/SD 0,006728. |
| GNN0 | Resolver luật | Nhánh học máy chỉ gợi ý. RF_STRICT dẫn đầu nhóm học máy với macro-F1 L1 0,329567, dưới 0,70. |

Cổng nghiên cứu giữ nguyên. P1 GNN2 tăng 0,0291 và 0,0138 trên hai trục, CI dương. Khi bỏ cạnh khỏi nguồn GATv2, mức tăng chỉ giảm 0,0027 và 0,0024, dưới một nửa. Kết quả phù hợp với giá trị đến chủ yếu từ các đặc trưng sẵn có, gồm random walk được giữ trong MLP, và sự kết hợp điểm. Riêng tỷ trọng do random walk so với telemetry/RF chưa được định lượng bằng đối chứng này. Chưa chứng minh giá trị riêng của truyền tin. Chọn sản phẩm cho giai đoạn development không thay đổi kết luận cổng.
