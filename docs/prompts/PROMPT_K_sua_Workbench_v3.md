# PROMPT K — Sửa Workbench /v3/: DKG, Trace, Spans, Logs không hiển thị + làm gọn khung T4

## Bối cảnh
- Ứng dụng: Workbench LogRCA chạy tại http://127.0.0.1:8816/v3/ (FastAPI, giao diện tối, 14 mục).
- Hiện trạng người dùng thấy: **chỉ mục C · Analysis (“Điều tra incident” → T4 Đề xuất xử lý) chạy được.** Các mục **DKG view, Trace, Spans, Logs không hiển thị gì** (trống hoàn toàn).
- Mục tiêu: sửa **đúng giao diện Workbench /v3/ hiện có** để mọi mục đều hiển thị dữ liệu, hoặc hiển thị trạng thái rỗng có giải thích. **Không tạo giao diện mới, không đổi phong cách.**

## Ràng buộc bắt buộc
- Không sửa FREEZE v1, checkpoint A4, splits, nhãn, dữ liệu gốc. Không đổi ngưỡng γ*, T, trọng số P1.
- Ứng dụng giữ chế độ **chỉ đọc**. Đề xuất T4 luôn cần người vận hành xác nhận. LLM chỉ diễn giải lại.
- Không commit `.secrets/`.
- Chạy **offline hoàn toàn**: mọi thư viện front-end (cytoscape/vis/d3…) phải được đặt trong `static/vendor/`, **không tải từ CDN**.
- 94 test hiện có phải vẫn pass.

## Bước 0 — Chẩn đoán trước, sửa sau (ghi lại vào K_SUMMARY.md)
Với từng mục DKG / Trace / Spans / Logs:
1. Mở trang, ghi lại **lỗi Console** và **request trong tab Network** (URL, status, kích thước payload).
2. Gọi trực tiếp từng endpoint mà mục đó dùng (`curl`), lưu payload mẫu vào `docs/k_debug/`.
3. Kiểm tra lần lượt các nguyên nhân hay gặp:
   - Thư viện vẽ đồ thị tải từ CDN, bị chặn khi offline, dẫn tới lỗi JS làm dừng render.
   - Endpoint trả 404/500 do đường dẫn snapshot tương đối, sai thư mục làm việc.
   - Tên trường JSON lệch giữa backend và frontend (ví dụ `spans` so với `trace.spans`, `edges` so với `relations`).
   - Snapshot đang chọn thực sự **không có trace/edge**. Lưu ý OB và TT có trung vị **0 cạnh**, nên trống có thể là đúng dữ liệu.
   - Mục chỉ render sau một sự kiện (chọn incident) nhưng sự kiện không được phát khi bấm “Phân tích incident”.
4. Ghi **nguyên nhân gốc cho từng mục** trước khi sửa.

## Bước 1 — Sửa từng mục
**DKG view**
- Vẽ nút (dịch vụ, pod, node…) và cạnh (gọi, chạy-trên, phụ-thuộc) của snapshot, chỉ dùng dữ liệu trước t_c.
- Tô màu nút theo điểm T2 (P1 sau hiệu chỉnh). Viền nổi bật dịch vụ gốc top-1. Viền cam cho các dịch vụ bị ảnh hưởng (TP).
- Bấm vào nút thì hiện bảng nhỏ: điểm T2, robust z các metric, vai trò T0.
- Nếu snapshot không có cạnh: vẫn vẽ các nút và ghi rõ “Snapshot này không có quan hệ gọi (không có trace)”.

**Trace / Spans**
- Bảng trace và biểu đồ waterfall spans (service, operation, start, duration, status), lọc theo t_c, có ô tìm theo service.
- Không có trace thì hiện trạng thái rỗng có giải thích, không để trống trắng.

**Logs**
- Bảng log (thời gian, service, level, message rút gọn), lọc theo level và service, giới hạn 500 dòng, có phân trang.

**Liên kết giữa các mục**
- Chọn một dịch vụ ở DKG thì Trace/Spans/Logs tự lọc theo dịch vụ đó.

## Bước 2 — Làm gọn khung T4 “Đề xuất xử lý” (lỗi nhìn thấy trong ảnh chụp)
1. Dòng “T2 nghi dịch vụ payment-db. Độ tin cậy của T2: 56.4%.” bị **lặp hai lần**: chỉ giữ một dòng.
2. Cả ba metric đều “robust z = 30.0 · bắt đầu lệch: +0 s”: 30.0 là **mức trần**, hiển thị thành “≥ 30 (chạm trần)”. Với `checkout-incident.json` giá trị này đúng (xem Bước 2b).
3. Nhãn “low / high” cạnh hành động chưa rõ nghĩa: đổi thành “Rủi ro thấp / Rủi ro cao” và thêm tooltip giải thích.
4. Dòng “notification-worker · 1 · 66.7% | auth-service · 1 · 64.1% | …” khó đọc: chuyển thành bảng **Dịch vụ | Số bước từ gốc | Xác suất bị ảnh hưởng**, sắp giảm dần.
5. Độ tin cậy T2 = 56.4%: so với **γ\* của FREEZE v1**.
   - Nếu dưới γ\*: hiện rõ “Chưa đủ chắc chắn”, liệt kê top-3 ứng viên, và chỉ đưa các bước kiểm tra an toàn (không đưa hành động rủi ro cao).
   - **Không đổi γ\*.**
6. Thêm dòng nhỏ ghi nguồn: “Mô hình: P1 (FREEZE v1) · số liệu development – kiểm định chéo”.

## Bước 2b — Ca thử thật: `checkout-incident.json` (người dùng tải lên, chỉ mục Analysis có phản ứng)
Cấu trúc file đã kiểm tra:
- `case` = "demo-checkout-latency", `observation_start` = 0.
- `metrics`: 25.200 dòng dạng dài `{service, metric, time, value}`. Có 20 dịch vụ, 7 metric (`cpu_percent, disk_wait_ms, error_percent, latency_ms, memory_mib, network_kib_per_second, requests_per_second`). Thời gian từ −300 đến 58 s, bước 2 s.
- `dependencies`: 63 dòng `{caller, callee, time, protocol}`, tức **21 cạnh gọi khác nhau** (frontend→api-gateway→checkout-service→payment-service→payment-db, …).
- **Không có trường `logs`, `traces`, `spans`.**

Việc phải làm:
1. **DKG phải vẽ được từ file này.** Có đủ 21 cạnh từ `dependencies` cùng 20 nút. Nếu DKG trống thì đó là **lỗi thật**. Rất có thể loader hoặc frontend chỉ đọc định dạng snapshot nội bộ (entities/relations) mà không chuyển đổi `dependencies {caller, callee}` sang cạnh. Viết adapter cho định dạng này, dùng chung cho cả pipeline phân tích lẫn giao diện.
2. **Trace/Spans/Logs:** file không có dữ liệu này, nên phải hiện “Tệp đầu vào không có trace/spans/logs. Chỉ phân tích từ metric và quan hệ gọi.” **Không để trống, không im lặng.**
3. **Mục Metric/Telemetry (nếu có):** vẽ chuỗi thời gian của dịch vụ được chọn, đánh dấu t = 0 (`observation_start`).
4. Khi tải tệp lên, **mọi mục phải cập nhật**, không chỉ Analysis. Kiểm tra xem kết quả upload có được lưu vào trạng thái chung mà các mục khác đọc hay không.
5. **Đối chiếu tên metric:** T4 đang hiện `application`, `delay`, `cpu`, còn file dùng `error_percent`, `latency_ms`, `disk_wait_ms`, `cpu_percent`. Hiện **tên gốc trong file**, kèm tên nhóm nếu cần.
6. **Kiểm tra danh sách ảnh hưởng (TP).** Phân tích độc lập trên file cho thấy lỗi lan theo đúng đường gọi: payment-db (lệch từ 0 s) → payment-service (8 s) → checkout-service (18 s) → api-gateway (30 s) → frontend (38 s). App lại đưa notification-worker, auth-service, inventory-db, message-broker, auth-db, là các dịch vụ **không nằm trên đường gọi tới payment-db**. Cần giải thích hoặc sửa:
   - TP có cố ý loại các dịch vụ đã bất thường trước t_c không? Nếu có, giao diện phải tách hai nhóm: “Đã bị ảnh hưởng” và “Có thể bị ảnh hưởng tiếp”.
   - Cạnh từ `dependencies` có được nạp vào DKG trước khi tính TP không? Nếu không có cạnh, TP chỉ còn dựa vào z và đoán sai.
   - Chỉ sửa lỗi nạp dữ liệu và hiển thị. **Không đổi mô hình hay ngưỡng của FREEZE v1.**
7. robust z = 30 và onset +0 s ở payment-db là **đúng với dữ liệu**: lỗi được chèn tại t = 0 và z thật vượt xa trần 30. Chỉ cần hiển thị “≥ 30 (chạm trần)”, không cần sửa cách tính.
8. Ghi trong K_SUMMARY: định dạng này có khác dữ liệu huấn luyện (RCAEval) không. Độ tin cậy T2 chỉ 56,4% dù tín hiệu rất rõ có thể do lệch phân phối, cần nêu rõ trên giao diện nếu đúng như vậy.

## Bước 3 — Kiểm thử
- Thêm test API cho từng endpoint của DKG/Trace/Spans/Logs: status 200, đúng schema, và một trường hợp snapshot không có trace.
- Thêm Playwright smoke test cho 14 mục. Mỗi mục phải hoặc có nội dung, hoặc có thông báo trạng thái rỗng. **Không mục nào trắng trơn.**
- Chạy với ít nhất 4 đầu vào: một có trace (SS), một không có cạnh (OB hoặc TT), một ca T2 dưới γ\*, và **`checkout-incident.json` qua nút tải lên**. Với file này, DKG phải hiện đủ 20 nút và 21 cạnh, payment-db được tô là gốc.
- Lưu ảnh chụp trước/sau của từng mục vào `docs/workbench_screens/`.
- Toàn bộ test cũ (94) cùng test mới phải pass.

## Báo cáo lại: `K_SUMMARY.md`
- Nguyên nhân gốc của từng mục bị trống.
- Danh sách file đã sửa.
- Ảnh trước/sau.
- Số test pass.
- Kết quả kiểm tra robust z = 30 / onset +0 s.
- Những gì **vẫn chưa chạy được** và lý do. Không được báo “đã xong” nếu còn mục trống.
