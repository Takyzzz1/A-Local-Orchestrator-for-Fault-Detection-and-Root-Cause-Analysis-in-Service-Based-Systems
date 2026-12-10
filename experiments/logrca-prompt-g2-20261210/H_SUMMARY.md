# Prompt H – Trình bày kết quả và đánh đổi

## Đề án v5

| Vị trí | Trước | Sau |
|---|---|---|
| Mục 3.7.2 | Phân loại theo điều kiện chấp nhận | So sánh với mốc mạnh, CI ghép cặp, bỏ/xáo cạnh, độ ổn định giữa seed |
| Mục 3.7.3 | Quy tắc chọn theo khung nghiên cứu và sản phẩm | Chọn theo chất lượng development, độ ổn định và khả năng giải thích |
| Mục 3.7.4 | Ngưỡng gắn với khung đánh giá | Giữ phương trình hiệu chỉnh nhiệt độ, ECE và từ chối. Nêu 70% là mục tiêu độ tin cậy của ứng dụng |
| Mục 4.7 | Bảng có cột đánh dấu điều kiện | Bảng kết quả tốt nhất hiện đạt và đánh đổi của phương án thay thế |
| Mục 4.9.6 | LR ở chế độ thăm dò | Hiện LR khi có kết quả lưu sẵn khớp snapshot. Dưới ngưỡng dùng bước xác nhận, trên ngưỡng thêm hành động theo họ |
| Kết luận | Kết quả âm theo điều kiện | Ghi rõ giá trị của random walk, độ phủ và mức đóng góp riêng chưa xác nhận của truyền tin |

P2 chưa chạy vì dữ liệu các nhiệm vụ khác đơn vị và thời điểm. FREEZE v1, PREREG G2, checkpoint và kết quả đã lưu giữ nguyên.

## Kết quả tốt nhất hiện đạt

Các cột số liệu ghi độ chính xác / độ phủ trên development – kiểm định chéo. Với T4a, độ phủ 100% chỉ thuộc chế độ chấm bắt buộc.

| Nhiệm vụ | Phương pháp đang dùng | Loại lỗi: đúng / phủ | Hệ thống: đúng / phủ | Phương án thay thế và đánh đổi |
| T1 | P1 | 79,78% / 99,83% | 85,88% / 100% | P3-Dense có AUC gần P1, đổi lại khó truy từng trọng số nguồn |
| T2 | P1 | 86,30% / 99,83% | 88,31% / 99,55% | Dense phủ 100% cả hai trục, đúng 82,50% / 85,31% |
| TP | max_z sớm | 77,90% / 100% | 79,93% / 86,73% | E1-GATv2 đúng 86,60% / 87,27%, phủ 51,82% / 47,10% |
| T0 | Bộ luật | — | 100% / 58,43% | GATv2 kết hợp luật đúng 99,37%, phủ 59,18% |
| T4a | LR theo snapshot đã đối chiếu | 74,37% / 100% | 82,82% / 100% | Các mức chọn lọc của LR/RF tương ứng trong Bảng 4.19 |

## Workbench

Ca LR trên ngưỡng thêm các hành động của họ tương ứng từ playbook, đều cần người vận hành xác nhận. Mỗi thẻ có nhãn độ chính xác kiểm định chéo. Snapshot thiếu bản ghi LR tương ứng vẫn hiện hướng điều tra chung. TP dùng max_z làm đầu ra chính, còn cột E1-GATv2 nêu số đo tổng hợp development. Chỉ bản Late Fusion Dense sẵn có hỗ trợ đối chiếu ở cấp snapshot.

[Trả lời](../../docs/screenshots/wb_recommend.png) · [T2 từ chối](../../docs/screenshots/wb_recommend_abstain.png) · [Chắc chắn cao](../../docs/screenshots/wb_recommend_confident.png)

91 test mã nguồn qua. Browser xác minh ba trạng thái và rà chữ hiển thị. [Kết quả mẫu Qwen](QWEN_SAMPLE_STATUS.md).
