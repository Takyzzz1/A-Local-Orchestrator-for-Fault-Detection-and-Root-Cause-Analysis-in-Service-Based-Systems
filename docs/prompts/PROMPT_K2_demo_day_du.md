# PROMPT K2 — Cho Workbench hiển thị đầy đủ tệp demo `checkout-incident-full.json`

## Bối cảnh
- Tệp mới: `demo/checkout-incident-full/checkout-incident-full.json` (3,2 MiB). Metric **giống hệt** `checkout-incident.json`. Tệp có thêm:
  - `spans`: khoảng 4.260 span với các trường `trace_id, span_id, parent_span_id, service, operation, time, duration_ms, status, status_code`.
  - `logs`: khoảng 2.890 dòng với các trường `time, service, level, message, trace_id`.
  - `events`: 8 sự kiện với các trường `time, service, type (deploy|config_change|cron|alert|noise), message`, kèm `change_id` hoặc `version` nếu có.
  - `manifest`: mô tả và `synthetic: true`.
- Xem `demo/checkout-incident-full/README.md` để biết câu chuyện sự cố.

## Việc cần làm
1. **Nâng giới hạn bằng chứng:** `workbench_evidence.evidence_rows` đang giữ 500 bản ghi mới nhất, nên log trước −41 s bị mất, kể cả dòng đổi cấu hình payment-db lúc −96 s. Nâng lên **5.000 bản ghi mỗi loại**. Frontend vẫn lọc rồi phân trang 25 dòng như hiện tại. Kiểm tra thời gian phản hồi API vẫn dưới 300 ms.
2. **Hiện `events` (chỉ trước thời điểm cắt):**
   - Thêm một dải **“Thay đổi gần đây”** trong tab Trace và trong khung T4: deploy, config_change, cron, kèm thời gian và dịch vụ.
   - Khi T4 gợi ý “đối chiếu với lần triển khai/thay đổi gần nhất”, hiện thay đổi gần nhất của **dịch vụ T2 nghi** (ở tệp này là CHG-7731 trên payment-db) và khoảng cách thời gian tới mốc cắt.
   - Chỉ hiển thị. **Không** đưa events vào đặc trưng mô hình.
3. **Hiện `manifest`:** nếu `synthetic: true`, hiện nhãn “Dữ liệu mô phỏng” ở đầu trang phân tích.
4. Không đổi cách tính metric, FREEZE v1, γ\*, T, trọng số. Ứng dụng giữ chế độ chỉ đọc. Không commit `.secrets/`.

## Kiểm thử
- Tải `checkout-incident-full.json` qua nút tải lên, rồi kiểm tra:
  - DKG có 20 nút và 21 cạnh.
  - T2 đứng đầu là payment-db, độ tin cậy giống bản cũ (56,4%).
  - Logs lọc theo payment-db thấy dòng config reload lúc −96 s.
  - Spans bật “chỉ lỗi” thấy span lỗi trước 0 s.
  - Không bản ghi nào có time ≥ 0.
  - Dải “Thay đổi gần đây” có CHG-7731.
- Kiểm tra lại `checkout-incident.json` cũ: các tab nguồn vẫn hiện thông báo rỗng như trước.
- Toàn bộ 99 test cũ cộng test mới đều pass. Chụp ảnh từng mục vào `docs/workbench_screens/k2-*.png`.

## Báo cáo: `K2_SUMMARY.md`
Ghi các file đã sửa, số test pass, thời gian phản hồi API, ảnh chụp, và mọi điều chưa làm được.
