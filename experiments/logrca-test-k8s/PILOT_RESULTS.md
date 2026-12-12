# Kết quả pilot kỹ thuật · Hotel Reservation

**Trạng thái: DỪNG trước thu chính thức.** Không có nhãn nào được mở, không có mô hình nào được gọi, và không có telemetry pilot nào được đưa vào huấn luyện, hiệu chỉnh hay chấm.

## Đăng ký trước

- Giao thức chính: [PREREG.md](PREREG.md), SHA-256 `7a04d5b04118fc6284f7e623bf6ebccd4b1363fe224a4f0402e7d5be0b0fd221`.
- Giao thức pilot: [PILOT_PROTOCOL.md](PILOT_PROTOCOL.md), SHA-256 `2a792b4eca4a2ce1e2992aea2f69bdc39a4032981e4ae7d6e4eb0afd8ab67ea9`.
- Sửa cách xử lý timeout HTTP sau lần chạy dở: [PILOT_PROTOCOL_AMEND1.md](PILOT_PROTOCOL_AMEND1.md), SHA-256 `d07c26dfb2e027fa58bf8f3e10cdf629ac971a15ed750a27741ea056f5e682c4`. Amendment chỉ giữ nguyên tham số thí nghiệm và ghi timeout thành trạng thái request.
- Manifest ứng dụng được ghim vào DeathStarBench commit `6ecb09706140f8730b5385c08f1386c654c3c526`; image ghi trong `PILOT_IMAGES.csv`.

## Các lần chạy

| Lần | Hệ thống/dịch vụ | Kết quả | Lý do |
|---|---|---|---|
| pilot-01 ban đầu | Hotel Reservation / geo | Dở dang, loại | Request timeout phát sinh Python `TimeoutError`; runner dừng trước cửa sổ hồi phục và trước khi xuất telemetry. Journal cho thấy RAM khả dụng từng xuống 1,93 GiB; đây là bất thường tài nguyên, dù không thấy tiến trình huấn luyện. |
| pilot-01 retry | Hotel Reservation / geo | Hoàn tất kỹ thuật, không hợp lệ | Đủ 720 giây; metric có nhưng Jaeger có 0 trace/0 span. Bị loại theo QC đã đăng ký. |
| search | — | Không chạy | Dừng sau khi geo không đạt QC; không lặp lại thiếu telemetry. |

## Số đo ca geo retry

- Nền 300 giây: 3.484 hotels, 1.136 recommendations, 591 user, 545 reservation; tổng 5.756 request, đều HTTP 200.
- Lỗi CPU 240 giây: 2.905 hotels, 946 recommendations, 494 user, 489 reservation; tổng 4.834 request, đều HTTP 200.
- Hồi phục 180 giây: 2.005 hotels, 669 recommendations, 331 reservation, 298 user; tổng 3.303 request, đều HTTP 200.
- Export metric: 73 hàng thời gian, 80 chuỗi theo pod, 56.7 KiB. Jaeger API trả lời nhưng xuất 0 trace và 0 span.
- `geo_cpu_usage_seconds_total` có tốc độ tăng trung bình xấp xỉ 0,015 CPU-core ở nền, 1,876 trong cửa sổ lỗi và 0,178 ở hồi phục. Đây chỉ là kiểm tra kỹ thuật từ counter cAdvisor; ca bị loại vì thiếu trace, nên không dùng làm bằng chứng đánh giá.
- Journal ca đầu có 34 dòng: không phát hiện PID huấn luyện, RAM khả dụng thấp nhất 1,93 GiB và tải CPU host cao nhất 37,4%. Đây là một lần chạm mức thấp cần được điều tra trước đợt khác.
- Journal geo retry có 48 dòng: không phát hiện PID huấn luyện, RAM khả dụng thấp nhất 3,33 GiB và tải CPU host cao nhất 28,6%. Ổ C: trước pilot còn 67,8 GiB.
- Cụm pilot đã dừng; không xóa image hay volume. Cụm Sock Shop khác vẫn được giữ nguyên.

## QC và quyết định

Jaeger được xác nhận sẵn sàng qua API, nhưng không nhận span nào từ workload. Trong manifest triển khai frontend không có cấu hình exporter Jaeger/OTel rõ ràng; cần đối chiếu mã nguồn/compose đúng tại commit đã ghim và khắc phục cấu hình tracing trước khi chạy pilot tiếp. Không phát sinh ca hợp lệ để chấm. Chưa có cơ sở để bắt đầu thu test chính thức.

## Tiếp theo

1. Xác minh cấu hình tracing upstream đã ghim, không dùng dữ liệu hiện tại để chọn mô hình.
2. Bổ sung cấu hình exporter/agent đúng nguồn, ghi amendment và hash mới trước pilot mới.
3. Chạy lại 2–3 ca pilot theo giao thức đã duyệt, yêu cầu cả metric lẫn span và xác nhận reset sạch.
4. Dừng và xin duyệt prereg cùng kết quả pilot trước khi thu tập test chính thức.
