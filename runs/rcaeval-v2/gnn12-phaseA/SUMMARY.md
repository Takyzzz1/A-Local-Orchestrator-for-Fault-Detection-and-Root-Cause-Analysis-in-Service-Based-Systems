# Giai đoạn A — placebo GNN1 và mốc GNN2

Dùng **14 split dev đã khóa**, seed 1305, giữ nhóm ca lặp nguyên vẹn. Mỗi split loại outer tương ứng khỏi fit và chấm. Không mở holdout RCAEval, không giải mã mục tiêu niêm phong và không quét lưới. [Split](SPLITS.json) · [SHA-256](SPLITS.sha256)

**GNN1 đã đóng.** Kết quả placebo cho thấy AUC thật **0,948** chủ yếu phản ánh tín hiệu lỗi (placebo **0,509**), dù trôi theo thời gian còn thấy ở Train Ticket (placebo **0,601**) và FAR placebo toàn bộ là **14,37%** tại ngưỡng 0,5. Giữ nguyên thiết kế lấy mẫu thật. [Placebo](GNN1_PLACEBO.md) · [Kiểm toán đường tắt cũ](GNN1_SHORTCUT.csv)

## GNN2 trên cùng split

Đặc tả cho phép metric **[0, +60)** giây sau tiêm để xếp hạng sau quan sát. Neo **[−180, −60)** và cấu trúc đồ thị dùng dữ liệu trước tiêm. Đã kiểm tra biên tensor 30 giây theo log cutoff và rằng z tính lại từ cửa sổ cho phép khớp tensor đã đăng ký khi cắt trần ở 30. Mốc max z giữ z không cắt trần. Dịch vụ gốc dùng để tạo nhãn ứng viên từ metadata benchmark. Tên, ID, nhãn gốc và thời điểm tiêm không vào feature RF/MLP. Mốc tần suất riêng đếm theo tên chuẩn hóa trong từng hệ thống **chỉ từ tập fit**. Ứng viên chưa có tần suất nhận 0. Tập dev hợp lệ có 7, 6, 5 dịch vụ từng bị tiêm ở OB, SS, TT tương ứng. [Đếm theo fold và hệ thống](GNN2_ROOT_COUNTS.csv)

| Phương pháp | Hit@1 ± SD | Hit@3 ± SD | MRR ± SD |
|---|---:|---:|---:|
| Ngẫu nhiên, kỳ vọng | 0,0487 ± 0,0059 | 0,1461 ± 0,0176 | 0,1700 ± 0,0164 |
| Max robust z không cắt trần | 0,5807 ± 0,0516 | 0,8505 ± 0,0505 | 0,7312 ± 0,0357 |
| Bậc vào | 0,0355 ± 0,0250 | 0,2101 ± 0,0431 | 0,2097 ± 0,0315 |
| Bậc ra | 0,0274 ± 0,0137 | 0,2481 ± 0,0513 | 0,2054 ± 0,0270 |
| Tổng bậc | 0,0835 ± 0,0332 | 0,2373 ± 0,0646 | 0,2436 ± 0,0396 |
| Tần suất làm gốc | 0,0910 ± 0,0441 | 0,4234 ± 0,0766 | 0,3496 ± 0,0481 |
| RF cấu trúc tĩnh | 0,1187 ± 0,0386 | 0,4232 ± 0,0539 | 0,3248 ± 0,0319 |
| MLP không cạnh | 0,7758 ± 0,0612 | 0,8962 ± 0,0417 | 0,8472 ± 0,0444 |
| RF đầy đủ | **0,8392 ± 0,0511** | **0,9308 ± 0,0362** | **0,8929 ± 0,0370** |

Trung bình **31,39 ứng viên/ca** trên các split chấm. RF tĩnh chỉ dùng bậc, khoảng cách có hướng từ nút vào và giao thức. Hit@1 thấp hơn RF đầy đủ **0,7205**. Tần suất và cấu trúc tĩnh không tái lập hiệu năng của RF đầy đủ. MLP không cạnh chạm giới hạn 200 vòng lặp ở một lượt outer TT. Báo cáo giữ kết quả đó. [Từng fold, hệ thống và số ứng viên](GNN2_BASELINES.csv) · [Trung bình và SD](GNN2_BASELINES_AGGREGATE.csv)

**Top 10 RF đầy đủ**, theo độ giảm impurity trung bình: z memory khung 2 (0,2259), memory khung 1 (0,1762), duration khung 2 (0,1141), duration khung 1 (0,0826), CPU khung 2 (0,0753), anchor duration (0,0658), anchor CPU (0,0423), z CPU khung 1 (0,0287), network khung 2 (0,0257), anchor rate (0,0206). Cả mười thuộc metric trong neo hoặc cửa sổ cho phép. Không thấy nhóm định danh hoặc cấu trúc đứng đầu. Kiểm tra này không loại trừ mọi proxy của hệ thống. [Importances đầy đủ](GNN2_RF_IMPORTANCE.csv)

**Đo CPU, một fold.** Outer OB, GATv2 residual flat độ sâu 2, khung 30 giây, cấu hình mặc định đầu tiên và cạnh thật. Trong 396 ca fit đã khóa, dùng 341 fit và 55 ca dừng sớm theo nhóm. Chấm 94 ca dev. Chạy 38 epoch, tốt nhất ở epoch 28. Tensor hóa + fit + suy luận mất **3,94 giây**, riêng fit + suy luận **3,75 giây**, sau khi đã đọc và dựng đặc trưng. Hit@1/3/MRR là **0,819/0,872/0,861**, chỉ áp dụng cho fold timing. Ngoại suy đơn giản 126 fit GNN2 ở cùng tốc độ là **8,3 phút**, chưa gồm I/O, kiểm tra và sai khác theo fold hoặc biến thể. Không có timing mới cho GNN1 vì đã đóng. [Chi tiết phép đo](GNN2_GATV2_TIMING.json)

## GNN2 — Giai đoạn B trên cùng 14 split

**Chốt GNN2:** RF đầy đủ là mô hình chính. Cạnh thật có tín hiệu nhỏ nhưng ổn định so với xáo cạnh trong GATv2 (**+0,0121 Hit@1**, thắng **13/14 fold**). GATv2 cạnh thật vẫn thấp hơn RF đầy đủ **0,0349 Hit@1**. Không quét lưới.

RF đầy đủ lấy nguyên điểm Giai đoạn A. Không có điểm từng ứng viên hoặc model đã lưu để truy lại hạng gốc và quan hệ giữa gốc với dự đoán đứng đầu. Mục phân tích ca sai chưa thực hiện vì giữ yêu cầu không fit lại RF đầy đủ. [Giải thích dữ liệu còn thiếu](RF_ERROR_ANALYSIS.md)

RF hàng xóm thêm trung bình, max và hiệu so với nút cho từng z theo khung và kênh, tách nút gọi với nút được gọi. Đặc trưng tĩnh gốc giữ nguyên ở hai bản RF hàng xóm. RF cố định seed 1305 và dùng 5 seed xáo đồ thị. GATv2 flat residual độ sâu 2, 30 giây, cấu hình mặc định, dùng 3 seed và dừng sớm trong các nhóm fit. Phép xáo đổi đích trong từng ca, giữ bậc vào/ra và không sinh tự nối hoặc cạnh trùng mới. Tính qua các lượt xáo, 61,14% lượt ca có cạnh đổi và 61,64% lượt cạnh đổi. [Kiểm toán xáo cạnh](GNN2_PHASEB_SHUFFLES.csv)

| Phương pháp | Hit@1 | Hit@3 | MRR | SD Hit@1 giữa seed |
|---|---:|---:|---:|---:|
| RF đầy đủ, đã lưu | 0,8392 | 0,9308 | 0,8929 | — |
| RF + hàng xóm thật | 0,8094 | 0,9174 | 0,8733 | — |
| RF + hàng xóm xáo | 0,8061 | 0,9176 | 0,8708 | 0,0023 |
| MLP không cạnh, đã lưu | 0,7758 | 0,8962 | 0,8472 | — |
| GATv2 cạnh thật | 0,8043 | 0,9112 | 0,8662 | 0,0072 |
| GATv2 bỏ cạnh | 0,7970 | 0,9037 | 0,8599 | 0,0093 |
| GATv2 cạnh xáo | 0,7922 | 0,8965 | 0,8554 | 0,0061 |

**Chưa đạt cổng “đồ thị giúp”.** GATv2 cạnh thật hơn bản xáo **0,0121 Hit@1** ở **13/14 fold**, với SD của hiệu giữa seed **0,0032**. So với RF đầy đủ, GATv2 cạnh thật thấp hơn **0,0349**, chỉ thắng **1/14 fold** và chỉ thắng đồng thời hai đối chứng ở **1/14 fold**. RF hàng xóm thật cũng chỉ thắng đồng thời hai đối chứng ở **1/14 fold**. Cặp RF hàng xóm thật và RF đầy đủ chỉ có một seed fit, nên không ước lượng được SD giữa seed của cặp này.

GATv2 cạnh thật **0,8043 > 0,776**, nên không kích hoạt cổng lỗi huấn luyện. Cả hai điều kiện để đề xuất lưới đều chưa xảy ra. **Không đề xuất hoặc chạy lưới.** 126 lượt GATv2 trên CPU mất tổng cộng **667,4 giây** cho tensor hóa, fit và suy luận (trung bình 5,30 giây/lượt), chưa kể đọc dữ liệu và chạy RF. Holdout RCAEval vẫn niêm phong.

[Điểm từng fold, hệ thống và seed](GNN2_PHASEB.csv) · [SD theo fold và hệ thống](GNN2_PHASEB_FOLD_SD.csv) · [Trung bình theo hệ thống](GNN2_PHASEB_SYSTEM_SUMMARY.csv) · [Kết quả áp cổng](GNN2_PHASEB_GATE.json) · [Thời gian](GNN2_PHASEB_TIMING.csv)
