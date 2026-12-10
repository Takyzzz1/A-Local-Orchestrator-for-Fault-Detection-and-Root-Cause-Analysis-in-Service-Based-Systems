# Prompt D4 – Workbench là ứng dụng duy nhất: đưa mọi kết quả mới vào giao diện đẹp (thay thế D3)

## Nguyên tắc
- **Ứng dụng chính là Workbench** "LogRCA · Local Incident Workbench": giao diện tối, thanh bên 14 mục, 3 panel A · INGEST, B · DKG VIEW và C · ANALYSIS, DKG 2D/3D, evidence timeline, chat.
- **Không** tạo trang mới. **Không** dùng các trang đơn giản (`frozen.html`, thẻ chữ trần) làm giao diện chính.
- Mọi chức năng mới (P1/Dense, T0–T4, độ tin cậy, đề xuất xử lý, tự kiểm định) phải nằm **bên trong** Workbench, theo đúng phong cách của nó: card bo góc, nhãn chữ hoa nhỏ phía trên tiêu đề, màu xanh ngọc làm điểm nhấn, chip, font hiện có.
- Mở `http://127.0.0.1:8816/v3/` phải vào thẳng Workbench. `frozen.html` bỏ khỏi menu, chỉ giữ làm trang kiểm thử nội bộ.
- Chạy hoàn toàn offline. Mọi thư viện (vẽ đồ thị, biểu đồ) phải là bản local, không dùng CDN.

## Ràng buộc
- Không sửa FREEZE v1, checkpoint, splits, labels hay dữ liệu gốc. Không commit `.secrets/`.
- Mọi con số hiển thị phải truy được về file kết quả (FINAL_RESULTS, SELECTION, E_SUMMARY, G2_SUMMARY…) và ghi "development – kiểm định chéo".
- Tên nhiệm vụ hiển thị: T0 vai trò dịch vụ, T1 phát hiện lỗi, T2 nguyên nhân gốc, TP lan truyền ảnh hưởng, T3 giải thích LLM, T4 đề xuất xử lý. Chỉ đổi nhãn hiển thị; giữ nguyên key và tên file.
- Nếu Prompt H đã chạy, theo cách trình bày "kết quả tốt nhất hiện đạt", không dùng chữ "cổng" hay "đạt / không đạt".

## Bước 0 – Rò rỉ trong demo (giữ từ D3)
- Mỗi ca development phải được suy luận bằng **mô hình của fold mà ca đó bị giữ ngoài**. Nếu chưa có checkpoint theo fold thì refit và ghi `FREEZE_FOLDS.json` kèm SHA-256.
- Mô hình fit trên toàn bộ dữ liệu chỉ dùng cho dữ liệu mới người dùng tải lên.
- Báo số ca khớp với OOF của FINAL_RESULTS.

## Bước 1 – Nối lõi suy luận
- Luồng ở panel A: "Dùng mẫu" hoặc kéo thả/dán log, trace, metric → parse → dựng DKG với cutoff → tính đặc trưng (RW, RWPE, PPR, z-score) → T0, T1, T2 (P1), TP (max_z), T4 → hiệu chỉnh và ngưỡng từ chối.
- **Bỏ** đường suy luận A4 sandbox khỏi luồng chính. A4 chuyển vào mục 14 "Nghiên cứu", nhãn "Sandbox lịch sử".
- Dữ liệu mới thiếu trace thì vẫn chạy, kèm ghi chú "đồ thị rỗng – kết quả dựa chủ yếu vào telemetry".

## Bước 2 – Sửa các chỗ cũ trong màn hình chính
Dựa trên ảnh `workbench-3d-20261205.png`:
- Banner "Evidence → DKG → GATv2 → Explanation" đổi thành **"Evidence → DKG → GATv2 FULL + P1 → Đề xuất"**.
- Chữ nhỏ "Deterministic orchestrator with an LLM explainer (exploratory)" giữ nguyên.
- Thanh "Phạm vi và độ tin cậy": bỏ "v4 simpler tier", "development/holdout scope". Thay bằng phạm vi thật: ca development (mô hình fold …) hoặc dữ liệu mới (mô hình đầy đủ), kèm thẻ độ tin cậy của T1, T2 và TP.
- Thanh runtime: hiện "FREEZE v1 · SHA-256 verified", RAM và commit. Bỏ "Tier: v4 simpler".
- Ô Model:
  - P1 (chính, mặc định).
  - P3 Dense, P0 GATv2, G2 (so sánh).
  - P2: tắt, kèm tooltip lý do.
- Ô Prediction scope: "Ca development (kiểm định chéo)" và "Dữ liệu mới".
- Panel C: bỏ dòng "GNN3 BLOCKED". Sau khi phân tích, panel hiện kết quả dạng card. Không để vùng trống lớn với chữ "Incident loaded…": thay bằng hướng dẫn 3 bước có biểu tượng.
- **Ca mẫu mặc định** phải có đồ thị đủ cạnh để DKG 2D/3D đẹp. Không dùng ca chỉ có 1 nút như ảnh cũ. Chọn một ca RCAEval có trace, ví dụ Train Ticket hoặc Sock Shop.
- Giữ ô Edge control (Normal / Remove / Shuffle) và cho chạy với P1.

## Bước 3 – Nội dung cho 14 mục ở thanh bên
Mỗi mục là một trang thật, có nội dung, cùng phong cách. Không để mục nào trống hoặc chỉ hiện "coming soon".

| Mục | Nội dung |
|---|---|
| 01 Tổng quan | Thẻ KPI của sự cố đang mở: trạng thái T1, gốc T2 kèm độ tin cậy, số dịch vụ TP dự báo, họ lỗi T4. Hàng thẻ "Độ tin cậy sản phẩm" cho từng nhiệm vụ |
| 02 Sơ đồ topology | DKG 2D/3D cỡ lớn: nút gốc đỏ đậm nhạt theo độ tin cậy, dịch vụ bị ảnh hưởng màu cam, đường lan truyền nổi bật; di chuột hiện điểm từng nguồn và trọng số P1 |
| 03 Hạ tầng | Danh sách dịch vụ, vai trò T0 (luật, hoặc nhãn "Gợi ý" từ học máy), bậc vào/ra |
| 04 Ứng dụng | Đường gọi giữa dịch vụ (từ trace), tần suất gọi |
| 05 Telemetry | Biểu đồ metric theo thời gian của dịch vụ gốc và lân cận; đánh dấu cutoff và thời điểm bắt đầu lệch; z hiển thị theo trần 30 |
| 06 Sự cố | T1: dải thời gian các cửa sổ bình thường/bất thường kèm xác suất |
| 07 Điều tra nguyên nhân | T2: top-5 ứng viên; với mỗi ứng viên, thanh xếp chồng cho thấy điểm từng nguồn (GATv2, MLP, RF, max_z) nhân trọng số P1; nhãn tin cậy hoặc từ chối kèm lý do |
| 08 Phân tích ảnh hưởng | TP: dịch vụ × horizon dạng heatmap; cột so sánh GATv2; đồ thị lan truyền |
| 09 Phát lại | Evidence timeline: kéo thanh trượt để xem DKG lớn dần theo thời gian |
| 10 Báo cáo | T4 – Đề xuất xử lý (kết luận, bằng chứng, kiểm tra, hành động có chip rủi ro, ưu tiên theo dõi, mức chắc chắn); nút Đã kiểm tra / Bỏ qua; xuất Markdown/PDF |
| 11 Pipeline | Sơ đồ kiến trúc giống Hình 3.1 trong đề án: DKG → đặc trưng → MLP / GATv2 FULL / RF / max_z → P1 → hiệu chỉnh → từ chối → T4 |
| 12 Mô hình & đánh giá | Bảng "Kết quả tốt nhất hiện đạt" của từng nhiệm vụ; bảng phương pháp (đọc từ FREEZE.json); biểu đồ độ chính xác theo độ phủ; nút **"Tự kiểm định"** chạy lại các ca development và ra số khớp FINAL_RESULTS, kèm tải CSV |
| 13 Dataset | RCAEval (735 ca, 3 hệ thống, RE1–RE3), COHORT-26 và Corpus B: dùng cho việc gì và giới hạn của từng bộ |
| 14 Nghiên cứu | Ablation (bỏ RW, JK, nút ảo, cạnh); G1–G3 kèm histogram G2; kết quả tinh chỉnh TP/T0 (Prompt E); T4a luật và học máy; A4 sandbox lịch sử |

- Biểu đồ dùng thư viện local, cùng bảng màu: đỏ là gốc, cam là ảnh hưởng, xanh ngọc là bình thường hoặc điểm nhấn, xám là không có dữ liệu.
- Ngôn ngữ VI/EN: mọi chữ mới có đủ hai bản.

## Bước 4 – Đánh bóng giao diện
- Thống nhất khoảng cách, cỡ chữ, bo góc và màu theo các card hiện có. Gom style vào biến CSS dùng chung.
- Trạng thái đang chạy: skeleton/spinner trong card, không để màn hình đứng im.
- Bố cục co giãn tốt ở 1366×768 và 1920×1080.
- Thẻ T4 dùng lại style card của panel C, không dùng khối chữ trần.
- Kiểm tra tương phản chữ trên nền tối: chữ nhỏ không quá mờ.

## Bước 5 – Kiểm thử
- Toàn bộ chức năng cũ vẫn chạy: parse file, DKG 2D/3D, timeline, chat, xuất PNG/JSON, đổi VI/EN.
- Có test cho:
  - Rò rỉ (mô hình fold).
  - Tự kiểm định khớp FINAL_RESULTS.
  - Nhập dữ liệu mới: hợp lệ, thiếu file, đồ thị rỗng.
  - Chuỗi cấm: "holdout", "out-of-sample", "v4 simpler", "GNN3 BLOCKED", "checkpoint unavailable", và tên GNN0/1/2/GNN-P trong chữ hiển thị.
  - Cả 14 mục đều có nội dung.
- Chạy toàn bộ test và báo số lượng.

## Bước 6 – Ảnh cho đề án
Chụp ở 1920×1080, lưu trong `docs/screenshots/`:
- `wb_overview.png` (01)
- `wb_topology_3d.png` (02)
- `wb_telemetry.png` (05)
- `wb_root.png` (07)
- `wb_impact.png` (08)
- `wb_report_t4.png` (10)
- `wb_models.png` (12)
- `wb_selfcheck.png` (12)
- `wb_ingest_new.png` (dữ liệu mới)
- `wb_edges_removed.png`

Báo cáo: danh sách file đã sửa, kết quả Bước 0, số test, đường dẫn các ảnh.
