# Prompt K · Workbench /v3/

## Nguyên nhân và cách sửa

| Mục | Nguyên nhân | Thay đổi |
| --- | --- | --- |
| DKG | Mẫu và upload JSON dùng nguồn đóng băng riêng. ID không tồn tại trong kho incident của parser cũ. Ca mặc định còn có thể trở về sau và ghi đè ảnh upload nếu không chặn theo lượt. | Đọc DKG cùng kết quả của lượt hiện hành. Nạp cạnh caller→callee trước cutoff, hiện số nút/cạnh và vẽ nút ngay cả khi không có cạnh. T2 điều khiển màu và dấu gốc đã chấp nhận. TP được đánh dấu riêng. Chọn nút hiện vai trò, độ tin cậy và metric có sẵn, đồng thời lọc bằng chứng theo dịch vụ. |
| Trace | Nhánh đóng băng bỏ qua bộ tải nguồn và bảng bước suy luận. | Nạp nguồn cùng DKG. Bảng bước suy luận hiển thị trạng thái T0/T1/T2/TP từ kết quả thực tế. Các bước này là runtime trace, không phải span hay lời gọi công cụ LLM. |
| Spans | Không có đường đọc riêng hoặc bảng span có trạng thái rỗng. | Bảng nguồn Trace/Spans, lọc dịch vụ/ID, waterfall theo thời gian bắt đầu và duration. |
| Logs | Parser cũ đưa log cùng danh sách bản ghi; upload JSON đóng băng không đổ dữ liệu vào bảng đó. | Bảng Logs riêng, lọc dịch vụ và level, tối đa 500 bản ghi, 25 dòng/trang. |

Trước khi sửa, request sample trả 200 (27.953 byte), DKG và Trace theo ID của mẫu trả 404 (51 byte), Spans và Logs trả 404 (22 byte). Lỗi Console 404 khi mở trang là favicon. Three.js được nạp qua /vendor từ thư mục vendor sẵn có trong repo. Sau khi sửa, API evidence của tệp checkout trả 200 cho cả bốn mục. Payload lần lượt là 7.863 / 79 / 69 / 68 byte cho DKG / Trace / Spans / Logs. Dữ liệu nguồn chỉ tồn tại trong bộ nhớ phiên, có giới hạn số snapshot. [Chẩn đoán trước khi sửa](docs/k_debug/DIAGNOSIS.md)

## Kết quả checkout và T4

- `checkout-incident.json` có **20 dịch vụ, 21 cạnh, 25.200 điểm metric**. Tệp cung cấp quan hệ có dấu thời gian nhưng không có span hoặc log gốc. Workbench hiện thông báo rỗng cho từng tab nguồn. Biểu đồ telemetry cho phép chọn dịch vụ và hiển thị mốc quan sát 0.
- T2 chọn `payment-db`, **56,37% ≥ γ* 17,51%**. Giá trị γ*, nhiệt độ, trọng số và checkpoint giữ nguyên. T4 bỏ câu kết luận trùng, dùng nhãn rủi ro dễ đọc, thêm nguồn mô hình và trình bày danh sách theo dõi trong bảng. Số bước là khoảng cách có hướng trên DKG, dấu gạch ngang là không có đường theo chiều gọi từ gốc. Các hành động luôn cần người vận hành xác nhận.
- Với nhóm đứng đầu tại payment-db, cửa sổ neo có 60 điểm mỗi metric. MAD của `error_percent`, `disk_wait_ms`, `latency_ms` lần lượt là 0,0085, 0,133 và 1,1405. Robust z ở khung đầu lần lượt khoảng **1642,07 · 501,38 · 196,71**. Cả ba đã vượt ngưỡng ở khung `[0,15)` giây. Dấu **+0 s** là đầu khung, không phải thời điểm đo chính xác đến giây. T4 dùng tên metric gốc và hiển thị **≥ 30 (chạm trần)**. Các tensor đưa vào mô hình vẫn giữ nguyên.
- TP FREEZE v1 chấm các nút có max_z sớm dưới 3, dùng điểm max_z và hiệu chỉnh, không dùng cạnh để giới hạn nút dự báo. Vì vậy các nút đã bất thường sớm như payment-db bị loại khỏi tập dự báo mới, còn các tên như notification-worker và auth-service có thể xuất hiện dù ngoài đường gọi. Giao diện tách nhóm đã bất thường sớm và dự báo mới. Kết quả TP của mẫu mô phỏng không xác nhận đường lan truyền.
- Checkout là telemetry mô phỏng, khác nguồn RCAEval dùng để huấn luyện và hiệu chỉnh. Chưa đo được độ lệch phân phối hoặc xác lập nguyên nhân của mức 56,37% từ một ca.
- Ca kiểm thử không cạnh với các tín hiệu giống nhau có điểm T2 **5,55% < 17,51%**. Workbench hiện “Chưa đủ chắc chắn”, ba ứng viên và chỉ các bước kiểm tra an toàn.

## Kiểm thử và phần còn thiếu

- **99 test Python đạt**, gồm 94 test cũ và 5 test endpoint. Smoke Playwright kiểm tra 14 mục, file checkout qua nút tải lên, 20/21 ở 2D và 3D, lọc theo nút, loại bản ghi tại/sau thời điểm cắt và ca dưới ngưỡng. Kiểm thử chặn tải tài nguyên ngoài localhost.
- Mẫu RCAEval Sock Shop thực có 12 cạnh documented. Kiểm kê Parquet SS tìm thấy 13 tệp trace RE3 với tổng **0 dòng**, RE1/RE2 không có tệp trace. Do vậy kiểm thử waterfall/log dùng bản ghi mô phỏng gắn nhãn rõ, chưa xác nhận với trace SS thật. Ca không cạnh và dưới ngưỡng là biến thể mô phỏng, chưa xác nhận riêng trên ca OB/TT thật.
- Tệp checkout chỉ có nút dịch vụ và quan hệ gọi. Pod, node và quan hệ chạy-trên cần nguồn có những thực thể đó. Không suy diễn chúng từ metric.
- FREEZE v1 SHA-256 `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`.

## Tệp và ảnh

- API/hiển thị dữ liệu: `src/logrca/api.py`, `workbench_evidence.py`, `workbench_telemetry.py`, `prompt_d.py`, `prompt_g2.py`.
- Workbench: `web/logrca-v3/index.html`, `app.js`, `app.css`, `dkg3d.js`, `workbench-d4.js`, `workbench-evidence.js`.
- Kiểm thử: `src/logrca/tests/test_workbench_evidence.py`, `docs/thesis_src/check_workbench_k.cjs`.
- DKG [trước](docs/workbench_screens/before-dkg.png) / [sau](docs/workbench_screens/after-dkg.png). Trace [trước](docs/workbench_screens/before-trace.png) / [sau](docs/workbench_screens/after-trace.png). Spans [trước](docs/workbench_screens/before-spans.png) / [sau](docs/workbench_screens/after-spans.png). Logs [trước](docs/workbench_screens/before-logs.png) / [sau](docs/workbench_screens/after-logs.png). T4 [checkout](docs/workbench_screens/after-t4.png) / [dưới ngưỡng](docs/workbench_screens/after-abstain.png).
