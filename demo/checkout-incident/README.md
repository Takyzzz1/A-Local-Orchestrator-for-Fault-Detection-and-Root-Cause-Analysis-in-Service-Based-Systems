# Demo Workbench · Sự cố thanh toán

## Bản trình bày v2

Dùng [checkout-incident-v2.json](checkout-incident-v2.json) để trình bày cả DKG, Telemetry, Trace, Spans, Logs và T4 trong một lượt. Tệp v2 có 20 dịch vụ, 21 quan hệ gọi, 25.200 điểm metric trong 6 phút, 83 span thuộc 9 trace và 20 log. Tệp khoảng 2,1 MiB. Các dữ liệu đều là mô phỏng.

1. Vào Workbench, chọn **Dữ liệu mới**, tải đúng tệp v2 rồi bấm **Phân tích dữ liệu**. Để P1 làm phương pháp chính.
2. Mở **Topology**, kéo **Evidence timeline** về đầu và bấm **Phát** để xem các quan hệ gọi xuất hiện theo thời gian. Chuỗi điều tra là `frontend → api-gateway → checkout-service → payment-service → payment-db`.
3. Mở **Trace / Spans**, nhập `checkout-06` vào ô tìm kiếm để xem waterfall của một lượt thanh toán. Mở **Logs**, chọn mức **WARN** để tìm cảnh báo chờ khóa giao dịch và độ trễ DB. Chọn `payment-db` trên đồ thị để lọc bằng chứng theo dịch vụ đó. Các span và log trong tệp nằm trước mốc 0, nên đều nằm trong cửa sổ nguồn Workbench được phép hiển thị.
4. Mở **Telemetry** và chọn `payment-db` để xem độ trễ, lỗi và lưu lượng quanh mốc 0. Sau đó mở **Điều tra nguyên nhân** và **Báo cáo T4**. Khi kiểm thử API, P1 phát hiện bất thường và xếp `payment-db` đầu tiên với độ tin cậy T2 khoảng 58,6%.

Kịch bản mô phỏng một giao dịch giữ khóa lâu trong cơ sở dữ liệu thanh toán. Trace cuối trước mốc 0 có truy vấn cập nhật mất 67 ms và log cảnh báo chờ khóa. Từ mốc 0, dữ liệu metric mô tả độ trễ gia tăng rõ hơn. T4 đưa ra bước kiểm tra để người vận hành xác nhận. Đầu ra TP là dự báo của mô hình theo max_z sớm, còn kịch bản tiêm lỗi là dữ liệu mô phỏng để giải thích demo.

## Bản mẫu ban đầu

Mẫu mô phỏng một hệ thống thương mại điện tử với 20 dịch vụ, 21 quan hệ gọi và 25.200 điểm đo. Dữ liệu dài 6 phút, lấy mẫu mỗi 2 giây. Các điểm đo bao gồm độ trễ, lỗi, lưu lượng yêu cầu, CPU, bộ nhớ, chờ đĩa và mạng. Quan hệ gọi được mô phỏng và có mốc thời gian trước sự cố.

## Nạp mẫu

1. Mở [LogRCA Workbench](http://127.0.0.1:8816/v3/).
2. Chọn **Dữ liệu mới** và để mô hình **P1**. Xóa nội dung trong ô dán nếu ô đang có dữ liệu.
3. Chọn đúng một tệp [checkout-incident.json](checkout-incident.json) trong **Choose Files**, rồi bấm **Phân tích dữ liệu**. Tệp khoảng 1,92 MiB, dưới giới hạn 4 MiB.

## Kịch bản trình bày 3–5 phút

1. **Tổng quan và Topology** — chuyển giữa 2D và 3D để chỉ luồng `frontend → api-gateway → checkout-service → payment-service → payment-db`. Đồ thị còn có các nhánh hàng tồn kho, đơn hàng, bộ nhớ đệm và hàng đợi.
2. **Telemetry và Điều tra nguyên nhân** — chỉ mốc `t = 0` khi lỗi mô phỏng bắt đầu ở `payment-db`. Xem các chuỗi đo và danh sách ứng viên T2. Lần chạy thử qua API phát hiện lỗi với độ tin cậy 84,2%; T2 xếp `payment-db` đầu tiên với độ tin cậy 56,4%. Các số này là điểm của một lần suy luận trên mẫu.
3. **Phân tích ảnh hưởng và Báo cáo** — xem đầu ra TP theo dịch vụ và horizon, sau đó mở T4 để xem các bước kiểm tra. Mô tả TP là dự báo và T4 là đề xuất xử lý.

Mẫu có 5 phút trước sự cố và 1 phút sau sự cố. Pipeline đọc 3 phút trước và 1 phút sau mốc quan sát để dựng đặc trưng. Các biên độ và mốc khởi phát được tạo để minh họa quy trình trình bày, không dùng mẫu này để báo cáo hiệu năng mô hình.
