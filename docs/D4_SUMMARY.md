# Prompt D4 · LogRCA Workbench

[Mở Workbench](http://127.0.0.1:8816/v3/). Giao diện tối dùng ba panel Ingest, DKG View, Analysis và 14 mục trong thanh bên. Trang `frozen.html` dành cho kiểm thử nội bộ.

## Nguồn dự đoán và tự kiểm định

Ca mặc định là Sock Shop, 21 nút và 12 cạnh từ tài liệu kiến trúc. Giao diện ghi rõ ca development đang dùng logit lưu của fold giữ riêng Online Boutique, seed 1305. Nhãn niêm phong chưa được đọc. SHA-256 của FREEZE v1 là `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`.

Tự kiểm định đối chiếu ID với split và xác minh SHA-256 của nguồn logit. Kết quả gồm 84 dòng theo nhiệm vụ × fold × seed, với 525 ID duy nhất cho mỗi nhiệm vụ T1 và T2. Hai trục có ID giao nhau. Đây là phép tái tính độ tin cậy từ logit đã lưu, dùng kết quả đúng/sai lưu từ lần chấm trước. Workbench có nút tải CSV.

| Nhiệm vụ | Giữ riêng loại lỗi, accuracy / coverage | Giữ riêng hệ thống, accuracy / coverage |
| --- | --- | --- |
| T1 | 79,78% / 99,83% | 85,88% / 100% |
| T2 | 86,30% / 99,83% | 88,31% / 99,55% |

Các số khớp `FINAL_RESULTS.md` sau khi làm tròn và thuộc phạm vi development – kiểm định chéo. Chưa refit checkpoint theo fold, chưa tạo `FREEZE_FOLDS.json`. Ca mẫu phát lại dự đoán đã lưu. Dữ liệu mới chạy suy luận bằng checkpoint đóng băng fit trên toàn development.

## Phạm vi tích hợp

- Ca mẫu hỗ trợ P1, P0, P3 Dense và G2 từ kết quả đã lưu. P1 hỗ trợ đối chứng bỏ cạnh và xáo cạnh. Bản xáo có điểm đối chứng lưu sẵn nhưng thiếu danh sách cạnh đã xáo; giao diện hiển thị đồ thị rỗng cho biến thể đó.
- Suy luận dữ liệu mới nhận JSON telemetry theo cấu trúc trong README, hoặc snapshot đã dựng đặc trưng. Cạnh lấy trước mốc quan sát, metric trong cửa sổ neo và quan sát. Thiếu trace vẫn cho suy luận với đồ thị rỗng nếu metric hợp lệ. Các định dạng log, trace và CSV riêng lẻ vẫn dùng cho việc dựng DKG và xem sự kiện; tự ghép mọi định dạng thành snapshot suy luận còn thiếu.
- Ca mẫu có chuỗi metric của dịch vụ gốc. Độ phủ hiển thị metric của lân cận, số lần gọi theo trace và timeline tăng trưởng DKG phụ thuộc dữ liệu có trong từng ca. Nội dung playbook và một phần giao diện cũ chưa được dịch đủ VI/EN.

## Tệp và ảnh

- API và suy luận: `src/logrca/api.py`, `src/logrca/workbench_d4.py`, `src/logrca/workbench_telemetry.py`.
- Giao diện: `web/logrca-v3/index.html`, `app.js`, `app.css`, `workbench-d4.js`, `prompt-d-fixtures/d4-telemetry.json`.
- Kiểm thử và ảnh: `src/logrca/tests/test_workbench_d4.py`, `tests/test_prompt_e.py`, `scripts/export_workbench_d4_telemetry.py`, `docs/thesis_src/capture_workbench_d4.cjs`.
- [Tổng quan](screenshots/wb_overview.png) · [Topology 3D](screenshots/wb_topology_3d.png) · [Telemetry](screenshots/wb_telemetry.png) · [Nguyên nhân gốc](screenshots/wb_root.png) · [Ảnh hưởng](screenshots/wb_impact.png) · [T4](screenshots/wb_report_t4.png) · [Mô hình](screenshots/wb_models.png) · [Tự kiểm định](screenshots/wb_selfcheck.png) · [Nhập dữ liệu mới](screenshots/wb_ingest_new.png) · [Bỏ cạnh](screenshots/wb_edges_removed.png).
