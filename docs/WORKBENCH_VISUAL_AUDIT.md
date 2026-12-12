# Kiểm kê hình Workbench `/v3/`

Cập nhật 12/12/2026. Phạm vi là hình đang dùng làm ảnh minh họa và biểu đồ động trong Workbench; không thay đổi mô hình, checkpoint, ngưỡng hay dữ liệu gốc.

## Hình tổng quát trong giao diện

Đã bổ sung sơ đồ sản phẩm cục bộ, không tải từ CDN:

| Tệp | Vị trí | Nội dung |
|---|---|---|
| `web/logrca-v3/workbench-overview-vi.svg` | Thẻ Tổng quan phía trên Workbench và mục Pipeline, giao diện VI | Dữ liệu → kiểm tra schema/cutoff → DKG có nguồn cạnh → T0/T1/T2/TP/T4 → kết quả có bằng chứng hoặc từ chối |
| `web/logrca-v3/workbench-overview-en.svg` | Thẻ Tổng quan phía trên Workbench và mục Pipeline, giao diện EN | Cùng luồng bằng tiếng Anh |

Sơ đồ ghi rõ T0 dùng resolver luật, T1/T2 dùng P1, TP dùng `max_z` sớm, T4 chỉ đề xuất bước kiểm tra và cần người vận hành xác nhận, còn T3 là diễn giải thăm dò. Nhãn này mô tả đường sản phẩm, không khẳng định tất cả đầu vào mới đều có đủ telemetry để chạy mọi tác vụ.

## Ảnh chụp cũ

Toàn bộ ảnh sau được chụp ngày 10/12/2026. Giữ nguyên làm lịch sử; không dùng để mô tả giao diện hiện hành cho tới khi chụp lại:

| Ảnh | Mục | Vấn đề cần xử lý khi chụp lại |
|---|---|---|
| `wb_overview.png` | Tổng quan | Bố cục và nhãn trước các cập nhật gần đây |
| `wb_topology_3d.png` | Topology 3D | Mẫu topology tĩnh cũ; cần chụp lại với trạng thái nguồn cạnh rõ ràng |
| `wb_telemetry.png` | Telemetry | Trạng thái dữ liệu/biểu đồ cũ, chưa chứng minh giao diện hiện tại |
| `wb_root.png` | T2 nguyên nhân gốc | Điểm mẫu cũ; không dùng làm kết quả hiện hành |
| `wb_impact.png` | TP ảnh hưởng | Mẫu cũ lặp xác suất giữa horizon; cần thay bằng fixture có đầu ra đúng theo từng cặp/horizon |
| `wb_report_t4.png` | T4 | Nội dung khuyến nghị cũ; cần kiểm tra nhãn rủi ro và yêu cầu xác nhận |
| `wb_models.png` | Mô hình | Biểu đồ T4a đặt cạnh cấu hình đóng băng gây nhầm lẫn; đã chuyển biểu đồ sang Nghiên cứu |
| `wb_selfcheck.png` | Tự kiểm định | Có cách gọi “held-out” không phù hợp; đã đổi phần chữ giao diện sang kiểm định chéo |
| `wb_ingest_new.png` | Nhập dữ liệu mới | Ảnh chụp trạng thái cũ, không kiểm chứng phân tích mới |
| `wb_edges_removed.png` | Đối chứng bỏ cạnh | Ảnh thí nghiệm, không phải ảnh mô tả luồng sản phẩm |
| `wb_recommend_confident.png` | T4 | Ví dụ minh họa cũ; chỉ giữ làm tư liệu, không đại diện dữ liệu mặc định |

## Sửa phân loại hình/biểu đồ

- Biểu đồ độ chính xác–độ phủ T4a đã rời thẻ cấu hình `FREEZE v1`, chuyển sang Nghiên cứu và được gắn nhãn thăm dò trên development – kiểm định chéo.
- Sơ đồ luồng tổng quát được thêm vào Tổng quan và Pipeline. Nó là sơ đồ mô tả sản phẩm, không phải kết quả thực nghiệm.
- Mục Dữ liệu tách RCAEval development khỏi phần kiểm tra độc lập chưa có và khỏi các corpus lịch sử. Không còn trình bày COHORT-26/Corpus B như dữ liệu sản phẩm đang đánh giá.
- Phần provenance dùng “phát lại kiểm định chéo”; không gọi các fold RCAEval là holdout độc lập.

## Việc còn cần trước khi phát hành ảnh

Ảnh chụp giao diện sau sửa chưa được tạo trong lượt này vì phiên trình duyệt điều khiển không khả dụng. Cần mở `/v3/` trong trình duyệt và chụp lại Tổng quan, Topology, Telemetry, T1, T2, TP, T4, Dữ liệu, Mô hình, Nghiên cứu và trạng thái dữ liệu mới/abstain. Cho tới khi có ảnh mới, chỉ sơ đồ SVG mới được xem là hình hiện hành; các PNG trên là tư liệu cũ.
