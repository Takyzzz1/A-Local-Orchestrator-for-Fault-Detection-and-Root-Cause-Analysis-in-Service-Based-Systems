# Triển khai tín hiệu gốc mềm · Khóa trước khi fit C

Upstream GATv2 lịch sử fit nội bộ dùng seed cố định 1305, hidden 16, L2, dropout 0,1, AdamW 0,001, weight decay 0,001 và 20 epoch. Phần học downstream dùng điểm upstream ngoài nhóm từ hai fold bên trong scope tương ứng. Phần chấm nội bộ dùng upstream fit trên đúng inner-train; phần ngoài fold dùng dự đoán v2 đã khóa của checkpoint ứng dụng. Dùng AP theo ca trên nhóm mới để chọn epoch; gộp đều horizon có điểm trong từng fold cho cổng. Không xem kết quả ngoài fold trước khi lựa chọn.
