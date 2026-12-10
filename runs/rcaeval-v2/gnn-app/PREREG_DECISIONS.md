# Quyết định sau Phần 0

Thăm dò trên RCAEval đã dùng. Giữ nguyên split và không mở nhãn niêm phong.

| Tùy chọn | Quyết định | Căn cứ |
|---|---|---|
| CẠNH_HOST | Tắt | Đầu vào Parquet bị thiếu trường nối pod–node có thời gian. |
| ONSET | Bật | Bin 15 giây. Cờ vượt ngưỡng và thời điểm tương đối trong cửa sổ, dùng cùng đầu vào cho GATv2 và RF/MLP. Bảo toàn đồng hạng, mask thiếu. |
| PRETRAIN | Bật | 7.350 cửa sổ trước tiêm, tập fit nhỏ nhất 3.880, đều vượt 2.000. |

GNN0 chỉ tính onset từ quan sát trước tiêm và gom theo định danh sạch. GNN1 tính onset tương đối trong từng cửa sổ cùng độ dài. GNN2/GNN-P chỉ tính từ các bin kết thúc không muộn hơn +60 giây. [Chẩn đoán](DIAGNOSIS.md)
