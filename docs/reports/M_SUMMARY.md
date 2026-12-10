# Prompt M · DKG Workbench

## Nguyên nhân và cách sửa

| Điểm kiểm tra | Nguyên nhân | Thay đổi |
| --- | --- | --- |
| 1. Bố cục 2D | Lưới theo thứ tự đầu vào, không biểu diễn tầng gọi. | Duyệt đồ thị gọi để xếp tầng từ trái sang phải, quét barycenter bốn lượt. Nút cô lập có dải riêng. Khi gặp chu trình, bố cục chọn điểm bắt đầu theo thứ tự ổn định và giữ các cạnh ngược. |
| 2. Lớp phủ | CSS đặt lớp phủ ở `display:grid` kể cả khi có thuộc tính hidden. Bộ vẽ 3D vẫn cập nhật khung khi đang ở 2D. | CSS ẩn rõ lớp phủ và renderer không được chọn. Dừng cập nhật WebGL khi ở 2D. |
| 3. Khung cắt / khó đọc | Đồ thị dùng viewBox cố định trong một cột hẹp cùng canvas 3D. | Panel B chiếm hàng riêng trên màn rộng, cao 520 px, viewBox theo kích thước bố cục. Thêm Vừa khung, zoom con lăn, kéo nền và kéo nút. |
| 4. Gốc T2 | Màu nền phụ thuộc điểm và chưa có nhãn top-1 rõ ràng. | Gốc được chốt có nền đỏ và nhãn xác suất. Khi từ chối, viền đứt đánh dấu ba ứng viên. |
| 5. Đường lan truyền | Truy cập theo chiều gọi đi xuống và cầu nối chưa truyền định danh gốc vào công cụ. | Duyệt từ gốc ngược về các caller, giữ mũi tên theo hướng gọi gốc. Chỉ phát theo các mốc onset thực sự có trong đặc trưng hiển thị. |
| 6. Màu TP | Chú giải thiếu viền cam và tín hiệu bất thường sớm. | Thêm giải thích viền cam TP, chấm vàng bất thường sớm, gốc, ứng viên, nút chọn và nguồn cạnh. |
| 7. Chữ | Nhãn nhỏ, hộp đồ thị hẹp. Trong 3D, phép kiểm hướng camera dùng vectơ ngược nên loại các nhãn khi nhìn thẳng. | Nhãn 2D tối thiểu 12 px khi vừa khung, có nét nền tối. 3D sửa hướng camera, tăng cỡ chữ, đặt nhãn dưới nút theo bố cục tầng. |
| Nút 3D | Reset, xoay, bố cục lực, giảm hiệu ứng, fullscreen và tìm nút chưa nối callback. | Nối vào renderer, đồng bộ trạng thái công tắc và hủy chuyển động camera đang chạy khi reset. Tự xoay nghỉ trong lúc chọn nút. |

## Kiểm tra

- Full checkout và checkout ban đầu được nạp qua file picker. Với full checkout, chuỗi frontend → api-gateway → checkout-service → payment-service → payment-db nằm ở tầng **0 → 1 → 2 → 3 → 4**. Gốc hiện **56,4%**. Nút không chồng tâm theo tổng bán kính. Bật đường lan truyền tô đúng **4 cạnh** ngược từ gốc về frontend.
- Đếm giao nhau giữa hai cạnh không chung đầu mút trên full checkout. Dùng đoạn thẳng nối tâm ở cả hai bố cục, **11 trước → 7 sau**. Lấy mẫu 33 điểm trên mỗi đường Bézier hiển thị cũng cho **7** giao nhau sau khi sửa.
- Đã xác nhận zoom và Vừa khung, phát theo onset, tìm nút, Đặt lại, Tự xoay, Bố cục lực, Giảm hiệu ứng, vào và thoát fullscreen trong Chrome. Nút chọn mở chi tiết T0/T2/TP và metric, danh sách caller/callee, cùng nút tới phần log/spans đã lọc.
- Đã kiểm tra trường hợp 0 cạnh bằng ca development Sock Shop với đối chứng Remove. Cả 21 nút vẫn hiện và có dòng giải thích. Chưa kiểm tra trên một snapshot RCAEval tự nhiên có 0 cạnh.
- Mốc onset hiển thị theo khung metric 15 giây hiện có. Hai dịch vụ có thể cùng mốc nếu lệch trong cùng khung. Đường nối từ gốc về caller phục vụ điều tra, chưa xác nhận nhân quả.
- 99 test Python đạt. Smoke Playwright riêng cho Prompt M. SHA-256 FREEZE v1 vẫn là `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`.

## Tệp và ảnh

- Giao diện: `web/logrca-v3/app.js`, `index.html`, `dkg-layout.js`, `dkg-controls.js`, `dkg3d.js`, `dkg3d.css`.
- Kiểm thử: `docs/thesis_src/check_workbench_m.cjs`.
- [Ảnh DKG trước đó](docs/workbench_screens/after-dkg.png) · [2D phân tầng](docs/workbench_screens/m-dkg-2d.png) · [Đường về caller](docs/workbench_screens/m-dkg-path.png) · [3D](docs/workbench_screens/m-dkg-3d.png) · [0 cạnh](docs/workbench_screens/m-dkg-noedge.png).
