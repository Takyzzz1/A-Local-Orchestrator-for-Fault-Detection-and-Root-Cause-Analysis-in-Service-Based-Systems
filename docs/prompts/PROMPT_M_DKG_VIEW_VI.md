# PROMPT M — Làm lại khung nhìn DKG (2D/3D) trong Workbench /v3/ cho rõ và dùng được khi demo

## Hiện trạng
Ảnh chụp khi nạp `checkout-incident-v2.json` cho thấy: “20 dịch vụ · 21 cạnh”, nhưng đồ thị rất khó đọc.

Mã nguồn hiện tại đã đọc và xác định được nguyên nhân:

1. **Bố cục 2D xếp lưới theo thứ tự chữ cái** (`web/logrca-v3/app.js`, đoạn `const columns=Math.ceil(Math.sqrt(result.names.length*1.5))…state.positions=…`). Thứ tự này không theo chiều gọi, nên cạnh cắt chéo lung tung và không nhìn ra đường `frontend → api-gateway → checkout-service → payment-service → payment-db`.
2. **Lớp phủ “Chưa có dữ liệu. Nạp hoặc dán sự cố để dựng DKG.” vẫn hiện** dù đã có 20 nút. `draw3d()` ghi đè nội dung `#emptyGraph` theo trạng thái riêng của renderer 3D, kể cả khi đang ở chế độ 2D.
3. **Đồ thị bị cắt.** Chỉ thấy hàng nút đầu; các cạnh dừng đột ngột ở khoảng 1/4 khung. Cần kiểm tra phần tử nào đang che: canvas 3D, lớp phủ, chiều cao `.graph-stage` hoặc `viewBox` 900×520.
4. **Không thấy nút gốc.** Chú giải có “Ứng viên root” màu đỏ nhưng không nút nào đỏ. Hiện `t2Root` chỉ bật khi `t2.abstain===false`, còn màu nền phụ thuộc `--root-score`.
5. **Nút “Đường lan truyền” đi sai chiều.** `pathEdges()` đi từ gốc theo chiều `src → dst`, tức theo chiều gọi xuống dưới. Nhưng lỗi ở payment-db lan **ngược lên** các dịch vụ gọi nó (payment-service → checkout-service → api-gateway → frontend). Với gốc là nút lá, kết quả gần như rỗng.
6. **Viền cam** ở auth-db, auth-service, catalog-db là nhóm TP, nhưng chú giải không có mục cho viền cam.
7. Nhãn chữ 9 px, quá nhỏ khi trình chiếu.

## Ràng buộc
- Chỉ sửa giao diện và cách trình bày. **Không** đổi mô hình, FREEZE v1, γ\*, T, trọng số, đặc trưng, hay kết quả T0–T4.
- Chạy offline. Nếu cần thư viện bố cục (ví dụ dagre hoặc elkjs), đặt vào `web/vendor/` cùng giấy phép; **không dùng CDN**. Nếu tự viết thì càng tốt.
- Giữ phong cách tối hiện có. Ứng dụng vẫn chỉ đọc. Không commit `.secrets/`.

## Yêu cầu

### A. Bố cục 2D phân tầng theo chiều gọi (mặc định khi nạp telemetry)
- Tầng 0 là các nút không có ai gọi tới (frontend, các worker). Tầng k là khoảng cách gọi dài nhất từ tầng 0. Nút cô lập xếp ở một dải riêng phía dưới, ghi “không có quan hệ gọi”.
- Xếp từ trái sang phải theo tầng. Trong mỗi tầng, sắp nút theo barycenter (2–4 vòng quét) để giảm cạnh cắt nhau.
- Tự tính `viewBox` theo kích thước bố cục, có lề, kèm nút **Vừa khung**. Hỗ trợ zoom bằng con lăn và kéo nền để pan. Vẫn cho kéo từng nút như hiện nay.
- Cạnh vẽ dạng đường cong nhẹ (bezier) có mũi tên, nhãn giao thức (HTTP, gRPC…) hiện khi rê chuột.
- Với `checkout-incident-full.json`, kết quả phải là: frontend ở tầng 0, api-gateway ở tầng 1, checkout-service ở tầng 2, payment-service ở tầng 3, payment-db ở tầng 4. Các nhánh catalog, cart, auth, order và message-broker tách rõ.

### B. Mã hóa trực quan theo kết quả phân tích
- **Gốc T2 top-1:** nền đỏ, viền sáng, kèm nhãn “Gốc · 56,4%”. Lấy đúng độ tin cậy đã hiệu chỉnh từ kết quả.
  - Nếu T2 đang từ chối (abstain), không tô gốc. Thay vào đó tô top-3 bằng viền đỏ nét đứt, kèm nhãn “Ứng viên 1/2/3”.
- **Ứng viên 2–3:** nền đỏ nhạt dần theo điểm.
- **Đã bất thường sớm** (`early_anomaly`): chấm vàng nhỏ góc trên kèm thời điểm bắt đầu lệch (+0 s, +8 s…). Lấy thời điểm từ `diagnostic_evidence`; không có thì bỏ.
- **TP dự báo bị ảnh hưởng:** viền cam.
- Kích thước nút theo max robust z, có giới hạn trên và dưới.
- Chú giải phải khớp đủ các mục: Gốc, Ứng viên, Đã bất thường, Dự báo ảnh hưởng, Đang chọn, Quan hệ quan sát, Quan hệ suy ra.
- Chữ nhãn ≥ 12 px, có viền tối để đọc được trên nền tối.

### C. Đường lan truyền đúng chiều
- `pathEdges()` đi từ gốc **ngược chiều gọi** (`dst → src`) cho cạnh CALL, tới các nút tầng 0.
- Khi bật: làm mờ mọi thứ khác và tô sáng chuỗi `payment-db ← payment-service ← checkout-service ← api-gateway ← frontend`. Nếu có thời điểm bắt đầu lệch, ghi lên từng nút.
- Thêm nút **Phát lan truyền**: các nút sáng lần lượt theo thời điểm bắt đầu lệch. Chỉ dùng số liệu có sẵn, không bịa thời điểm.

### D. Sửa lỗi lớp phủ và bị cắt
- `#emptyGraph` chỉ hiện khi **cả** dữ liệu DKG rỗng. Không để `draw3d()` ghi đè lớp phủ khi đang ở 2D.
- Tại mỗi thời điểm chỉ một trong `svg#graph2d` / `canvas#graph3d` được hiển thị. Kiểm tra z-index và chiều cao để đồ thị chiếm hết `.graph-stage`. Có thể tăng chiều cao lên khoảng 520 px trên màn rộng.
- Khi nạp tệp telemetry, mặc định mở **2D**. 3D vẫn dùng được, cũng dùng tọa độ tầng làm trục x, và tắt tự xoay khi đang chọn nút.

### E. Bảng chi tiết khi chọn nút
- Hiển thị: tên, vai trò T0, điểm T2 (hạng, độ tin cậy), dự báo TP, top-3 metric với robust z (“≥ 30 (chạm trần)” nếu bằng 30) và thời điểm bắt đầu lệch.
- Kèm danh sách dịch vụ gọi tới và dịch vụ nó gọi.
- Có nút “Xem log/spans của dịch vụ này” để chuyển sang tab Trace đã lọc.

## Kiểm thử
- Playwright, nạp lần lượt: `demo/checkout-incident-full/checkout-incident-full.json`, `demo/checkout-incident/checkout-incident.json`, và một snapshot RCAEval có 0 cạnh.
- Kiểm tra:
  - Số tầng và vị trí tầng như mục A.
  - Không có hai nút chồng nhau: khoảng cách tâm ≥ 2 lần bán kính.
  - Lớp phủ bị ẩn khi có nút.
  - Nút payment-db có lớp `root`.
  - Bật Đường lan truyền thì đúng 4 cạnh được tô.
  - Snapshot 0 cạnh vẫn vẽ đủ nút và có ghi chú “không có quan hệ gọi”.
  - Đếm số lần cạnh cắt nhau trước và sau khi sửa, rồi báo cáo.
- Chụp `docs/workbench_screens/m-dkg-2d.png`, `m-dkg-path.png`, `m-dkg-3d.png`, `m-dkg-noedge.png`.
- Toàn bộ test cũ cộng test mới phải pass.

## Báo cáo: `M_SUMMARY.md`
Ghi nguyên nhân của từng lỗi 1–7, các file đã sửa, số cạnh cắt nhau trước và sau, ảnh trước và sau, số test pass, và việc còn chưa làm được.
