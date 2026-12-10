# Demo Workbench · Sự cố thanh toán (bản đầy đủ)

Tệp `checkout-incident-full.json` (khoảng 3,2 MiB, dưới giới hạn tải lên 4 MiB) mô phỏng một hệ thống thương mại điện tử có 20 dịch vụ. Tệp gồm:

| Phần | Số lượng | Ghi chú |
| --- | --- | --- |
| `metrics` | 25.200 điểm, 7 loại metric | **Giữ nguyên từ `checkout-incident.json`**, nên kết quả T1/T2 không đổi (T2 xếp payment-db đầu, 56,4%) |
| `dependencies` | 315 quan sát của 21 cạnh gọi | Cùng 21 cạnh như bản cũ, quan sát dày hơn (khoảng 15 s một lần) |
| `spans` | khoảng 4.260 span, 708 trace | Luồng checkout, xem sản phẩm, đăng nhập, giỏ hàng; worker bất đồng bộ |
| `logs` | khoảng 2.890 dòng | Access log, log nghiệp vụ, healthz, GC, cảnh báo nhiễu, chuỗi tiền triệu chứng |
| `events` | 8 sự kiện | deploy, config_change, cron, alert |

Thời điểm cắt `observation_start = 0`. Workbench chỉ hiện span và log **trước 0 s**. Phần sau 0 s vẫn có trong tệp để thấy cơ chế cắt hoạt động.

## Câu chuyện của sự cố

| Thời điểm | Dịch vụ | Sự kiện |
| --- | --- | --- |
| −160 s | shipping-worker | Cron đối soát vận đơn (bình thường) |
| −140 s | notification-worker | SMTP bị giới hạn tốc độ (nhiễu, không liên quan) |
| −118 → −105 s | catalog-service | Triển khai v3.2.1 (nhiễu: có deploy nhưng không phải gốc) |
| **−96 s** | **payment-db** | **ops-bot đổi cấu hình: buffer pool 2048M → 256M, max_connections 300 → 60 (CHG-7731)** |
| −71 s | cache-redis | Đầy bộ nhớ, xóa 1.200 key (nhiễu) |
| −48 → 0 s | payment-db | Truy vấn chậm tăng dần 700 → 3.000 ms, kết nối gần đầy 60/60 |
| −20 → 0 s | payment-service | Gọi payment-db quá 800 ms, phải thử lại; pool kết nối cạn |
| −5 → −1 s | payment-db, payment-service | Lỗi đầu tiên: lock wait timeout, too many connections |
| 0 s | payment-db | Lỗi bùng trên metric (error, disk wait, latency) |
| 8 → 38 s | payment-service → checkout-service → api-gateway → frontend | Lỗi lan theo đường gọi |
| 40 s | frontend | **Cảnh báo đầu tiên người vận hành nhận được**, rất xa nơi gây lỗi |

Câu chuyện này khớp với ví dụ ở slide “Lý do chọn đề tài”: cấu hình sai ở một dịch vụ phía sau, cảnh báo lại nổi lên ở cổng vào.

## Kịch bản demo 4–5 phút

1. **Nạp tệp:** mở http://127.0.0.1:8816/v3/, chọn **Dữ liệu mới**, mô hình **P1**, chọn tệp, bấm **Phân tích dữ liệu**.
2. **Topology / DKG:** chỉ đường `frontend → api-gateway → checkout-service → payment-service → payment-db`. Nút gốc được tô nổi bật.
3. **Telemetry:** chọn payment-db, chỉ mốc t = 0, nơi error/latency/disk wait tăng vọt. Sau đó chọn payment-service và checkout-service để thấy lỗi lan chậm dần.
4. **Trace / Spans:** bật “chỉ lỗi” để thấy các span lỗi sát trước 0 s ở payment-db và payment-service. Mở một trace checkout để xem waterfall 13 span.
5. **Logs:** lọc dịch vụ payment-db, level WARN/ERROR, để thấy truy vấn chậm, kết nối đầy, lock timeout. Nếu Workbench hiện được đủ log trước 0 s (xem lưu ý), sẽ thấy cả dòng đổi cấu hình lúc −96 s.
6. **Phân tích + T4:** T2 nghi payment-db. T4 gợi ý “đối chiếu với thay đổi gần nhất”. Thay đổi gần nhất của payment-db chính là CHG-7731. Nhấn mạnh rằng người vận hành xác nhận rồi mới quyết định.

## Lưu ý

- Mọi span, log và event đều là **mô phỏng** (`manifest.synthetic = true`). Không dùng tệp này để báo cáo hiệu năng mô hình.
- Workbench hiện giữ **500 bản ghi mới nhất** cho mỗi loại trước thời điểm cắt. Với tệp này, phạm vi đó là log từ khoảng −41 s và span từ khoảng −26 s. Để thấy dòng đổi cấu hình lúc −96 s, cần chạy Prompt K2 (nâng giới hạn và hiện bảng sự kiện).
- Sinh lại tệp: `python make_full_demo.py checkout-incident.json checkout-incident-full.json` (seed cố định nên kết quả giống hệt).
