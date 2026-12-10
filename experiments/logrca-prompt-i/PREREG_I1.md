# Prompt I1 · Cạnh kiến trúc

Giữ FREEZE v1, split và dữ liệu gốc. Bổ sung cạnh có hướng từ manifest và endpoint mã nguồn ở revision ghi trong CSV, dùng catalog và bí danh có sẵn. Hợp cạnh vào từng đồ thị development; giữ nguyên nút. Tính tỷ lệ ca có ít nhất một nạn nhân ngoài gốc tới được trong các ca có nạn nhân. Báo có hướng và vô hướng. K* là phân vị 90 kiểu higher của số bước có hướng trên các cặp nối được, tối thiểu 1, theo Bước 0.

T2 dùng GATv2 FULL, MLP và P1, 14 fold và seed 1305–1307, cùng siêu tham số đã khóa. So đồ thị gốc, bổ sung, bỏ cạnh và xáo giữ bậc. Tái tính các đặc trưng phụ thuộc cạnh và fit fusion trên OOF của fit. Báo Hit@1 theo trục và hệ thống, SD seed, CI percentile ghép cặp bootstrap nhóm ca 10.000 lượt, seed 1305. So sánh độ giảm P1 với 0,0027 / 0,0024. TP dùng gốc dự đoán OOF, báo AP toàn bộ và nhóm mới ảnh hưởng, so với max_z sớm. Chỉ cân nhắc FREEZE v2 nếu cải thiện trên cả hai trục và CI ghép cặp xác nhận lợi ích của truyền tin.
