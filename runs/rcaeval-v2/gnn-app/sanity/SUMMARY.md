# Sanity test GNN bằng dữ liệu mô phỏng

## Trạng thái GNN2 vòng 3

Workspace và lịch sử Git có đăng ký vòng 3 mở rộng A–E, nhưng không có `PREREG_v3` dành cho GNN2 với đủ năm mục loss xếp hạng, lưới nhỏ, ensemble, cạnh tương quan và bộ mã hóa chuỗi. Tệp cùng tên gần nhất `runs/rebuild/preregistered-v3.json` là giao thức thu thập T2-LITE trên cụm cũ. Giao thức mở rộng giữ nguyên GNN2 60 epoch làm nguồn gốc cho GNN-P C1. Cạnh tương quan của C2 đã được mô tả nhưng dừng ở cổng C1. Chưa có điểm chạy GNN2 vòng 3 theo đặc tả người dùng nêu.

Các số đã có để truy vết là GATv2 lịch sử 60 epoch, Hit@1 0,7986 ở trục hệ thống và 0,8095 ở trục họ lỗi. Thử nghiệm edge_attr vòng 2 trên 120 ca đủ span Online Boutique đạt 0,8083 so với đối chứng lịch sử 0,8250 trên cùng 120 ca. Những phép đo này thuộc các giao thức tương ứng, không chứng minh hiệu quả của lưới, ensemble, cạnh tương quan hay bộ mã hóa thời gian vòng 3. Cần tệp đăng ký GNN2 v3 để khóa đúng các bước trước khi chạy.

[Checkpoint và kết quả outer lịch sử](../SUMMARY.md) · [Edge_attr vòng 2](../improve2/SUMMARY.md) · [Vòng 3 mở rộng](../improve3/SUMMARY_EXT.md)

## Thiết kế sanity test

Đăng ký trước tại `db7d551`. Chỉ dùng đồ thị con gọi dịch vụ được xác minh qua manifest OB, tài liệu dịch vụ TT và các tham chiếu công khai SS. Đặc trưng, thuộc tính ẩn và nhãn đều sinh ngẫu nhiên. Không mở tệp telemetry hoặc nhãn RCAEval. [Đăng ký và motif cố định](PREREG.md) · [Cạnh và nguồn từng quan hệ](TOPOLOGY.csv)

## Kết quả · Dữ liệu mô phỏng

Accuracy cho T1/T2 và Hit@1 giữa hai caller ứng viên cho T3. Các giá trị gộp đều ba hệ thống và ba seed, với 1.152 mẫu chấm cho mỗi ô. Mỗi nút được chấm có tensor riêng không chứa tín hiệu nhãn.

| Phương pháp · dữ liệu mô phỏng | T1 · hai lượt truyền | T2 · ba lượt truyền | T3 · caller→callee | T3 · đảo chiều chẩn đoán |
|---|---:|---:|---:|---:|
| GATv2 dự án | 1,0000 | 1,0000 | 0,4939 | 1,0000 |
| GraphSAGE PyG | 1,0000 | 1,0000 | 0,4957 | 1,0000 |
| GATv2 bỏ cạnh | 0,4818 | 0,4991 | 0,4931 | — |
| GATv2 xáo cạnh | 0,7153 | 0,7101 | 0,5295 | 0,4870 |
| RF chỉ dùng nút | 0,4896 | 0,5078 | 0,4922 | — |
| RF thêm hàng xóm một bước | 0,4818 | 0,5000 | 0,4809 | — |

T1 hỏi thuộc tính ở owner cách một bước và T2 hỏi thuộc tính ở owner cách hai bước. Dữ liệu đặt tín hiệu ở một carrier trước owner thêm một cạnh. T2 khi giới hạn mô hình ở L2 đạt **0,5330** với GATv2 và **0,5234** với GraphSAGE. Gradient từ carrier bằng zero ở cả ba hệ thống với L2, có tín hiệu với L3. RF một bước không thấy carrier ở các motif đã khóa.

Xáo cạnh vẫn giữ hoặc tạo đường truyền tín hiệu ở **43,58%** mẫu T1 và **42,62%** mẫu T2. Trong nhóm xáo mà carrier mất đường tới nút chấm, accuracy lần lượt **0,4954** và **0,4947**. Accuracy bằng 1,0000 ở nhóm xáo còn đường cho cả hai nhiệm vụ. Do đó xáo đơn thuần trên các đồ thị nhỏ vẫn có thể giữ tín hiệu bài kiểm tra.

Ở T3, chiều ứng dụng caller→callee truyền từ nguồn gọi vào dịch vụ được gọi. Bài toán cần đọc tín hiệu chiều ngược để xếp hạng caller. Cả hai kiến trúc ở mức ngẫu nhiên giữa hai caller khi giữ chiều chuẩn. Đảo chiều cho cả hai đạt Hit@1 ứng viên 1,0000. Trên **toàn đồ thị** sau đảo chiều, GATv2 đạt Hit@1 **0,8741**, MRR **0,9350**; GraphSAGE đạt **1,0000** cho cả hai. 145/1.152 mẫu GATv2 xếp một nút ngoài tập hai caller cao hơn caller đúng dù thứ tự giữa hai caller đã đúng. Kết quả này cho thấy khác biệt chất lượng xếp toàn đồ thị trong phép thử, chưa chỉ ra lỗi chỉ mục hay truyền tin.

| Kiểm tra cài đặt | Kết quả |
|---|---|
| Hướng cạnh | Logit caller có gradient bằng zero đối với carrier trong T3 chiều chuẩn, dương về trị tuyệt đối ở cả ba hệ thống khi đảo chiều. |
| Self-loop và tiền xử lý | Tensor giữ hướng caller→callee và không chèn self-loop trước lớp. GATv2 thêm self-loop trong lớp. Clip, chuẩn hóa về [0,1] và mask hữu hạn đạt các assert. |
| Độ sâu | T2 hai lớp không thấy carrier, ba lớp thấy carrier và đạt accuracy 1,0000 ở cả hai kiến trúc. |
| Mask và batch | BCE chỉ ghi gradient trực tiếp ở 3 nút được chấm trong batch 46 nút. Loss ranking khớp đối chiếu từng đồ thị, sai số 0. Sai khác log-probability batch và chạy lẻ lớn nhất 2,38 × 10⁻⁷. |

Không tìm thấy lỗi cài đặt GATv2 theo điều kiện đã đăng ký. Chuỗi kiểm tra không kích hoạt sửa code sản xuất hay refit RCAEval. Pipeline giữ nguyên để chờ duyệt.

[Kết quả từng hệ thống và seed](METRICS.csv) · [Dự đoán mô phỏng](PREDICTIONS.csv) · [Kiểm tra gradient và batch](CHECKS.json) · [Kiểm tra loss và L2](LOSS_CHECKS.json) · [Sổ cấu hình cộng dồn](../improve3/CONFIG_LEDGER.csv)
