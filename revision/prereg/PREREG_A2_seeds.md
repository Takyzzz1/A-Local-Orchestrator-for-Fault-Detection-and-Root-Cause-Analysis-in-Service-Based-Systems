# PREREG A2: mở rộng seed lên 5

**Trạng thái:** đăng ký trước; chỉ chạy trên development, không dùng để tạo mô hình holdout. FREEZE v1, folds và cấu hình giữ nguyên.

## Phạm vi và thiết kế
- Giữ nguyên các fold hiện hữu cho từng bảng kết quả chính và cùng cấu hình/model code của FREEZE v1.
- Kiểm kê seed đã chạy từ manifest/log nguồn trước khi chạy. Nếu đã có 3 seed thì chỉ thêm 2 seed; nếu số khác, chỉ bổ sung để tổng đạt đúng 5, không thay seed cũ. Chỉ dùng seed ID cố định mới: 4 và 5 khi ba seed hiện tại là 1,2,3; nếu seed hiện hành khác thì đăng ký danh sách tương ứng trong log trước khi chạy.
- So sánh T1, T2, TP; P0–P3; RF, MLP, GATv2 và max_z trên cùng folds. Không retrain/điều chỉnh FREEZE cho holdout.

## Chỉ số và phân tích
- Báo cáo mỗi cấu hình: trung bình ± độ lệch chuẩn qua 5 seed cho metric đã đăng ký trong bảng nguồn, gồm Hit@1, Hit@3 và MRR nếu có.
- Tính chênh lệch paired theo cùng fold/case: P1−RF, P1−P3-Dense, P1−max_z. Bootstrap cặp 10.000 lần, lấy mẫu lại đơn vị case trong từng fold, seed cố định 20261223; báo CI percentile 95%.
- Không loại ca sau khi xem kết quả; ghi số fold, ca và seed thực sự chạy cùng đường dẫn output.

## Dừng và tính toàn vẹn
Nếu không xác định được seed/fold hiện có hoặc thiếu đầu vào, dừng, ghi rõ thiếu gì; không báo số chưa chạy. Không truy cập/chấm holdout và không thay quality gate.
