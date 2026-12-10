# GNN3 · Kiểm tra chức năng

630 lượt trên CPU đi qua forward, kiểm tra mặt nạ và backward hữu hạn, với 105 ca mô phỏng × 3 seed × 2 điều kiện cạnh. Có 11 ca thiếu median trước inject; kiểm tra dùng zero và cờ thiếu. Mỗi ca trong gói có một đích sẵn, vì vậy dùng một nút trung tính và cạnh giả để kiểm tra truyền tin. Gói mô phỏng có prior tra họ lỗi đúng 20/20 val lịch sử. Các lượt kiểm tra chỉ xác nhận pipeline hoạt động; chưa có điểm đánh giá GNN3 và chưa fit trọng số vận hành.

Lượt kỹ thuật cũ trên laptop dừng khi RAM xuống 2,87 GiB ở bước dựng cụm. Chiến dịch trên máy chủ theo thiết kế hiện có cần giữ trên 3 GiB RAM khả dụng trong lúc testbed chạy, có chỗ lưu riêng cho telemetry và snapshot, và chấm được 40 nhóm có đầy đủ action/control. Cổng đã đề xuất yêu cầu tra họ lỗi sai ở ít nhất 30% nhóm và chênh hồi phục tốt nhất–nhì vượt nhiễu lặp ở ít nhất 50% nhóm. Lượt kiểm tra chức năng dùng tệp mô phỏng; không chạy Docker hoặc tiêm lỗi.

[Schema](SCHEMA.md) · [Kiểm tra](FUNCTIONAL_CHECK.json) · [Số đo testbed](../../gnn3-design/TECHNICAL_TRIAL.md) · [Thiết kế dữ liệu](../../gnn3-design/DATA_DESIGN.md) · [Chi phí](../../gnn3-design/COST.md)
