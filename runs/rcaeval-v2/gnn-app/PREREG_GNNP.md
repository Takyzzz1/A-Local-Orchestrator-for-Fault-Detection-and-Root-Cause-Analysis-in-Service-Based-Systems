# Phần 5 · Dự báo lan truyền

Thăm dò trên dữ liệu đã dùng, 14 fit/val khóa. CPU, seed 1305–1307, ngân sách 2 giờ, giới hạn dừng 4 giờ. Dùng nhãn A1 của gnnp-v2, ba horizon [61,121), [121,241), [241,361), ngưỡng z≥3. Quan sát [0,60), neo [−180,−60), onset bin 15 giây. Hai miền thời gian rời nhau. Nhóm mới bị ảnh hưởng là dịch vụ đo được và chưa vượt ngưỡng trong quan sát. Cổng dữ liệu A1 đã qua với 279 lượt dương mới. Không đọc nhãn niêm phong.

Hai cấu hình scratch và chuyển encoder, GATv2 residual L2 hidden 16 dropout 0,1. Cạnh gọi DKG trước inject, tắt cạnh host. Đặc trưng như GNN2 ONSET cộng cờ gốc và hai khoảng cách gọi xuôi/ngược chuẩn hóa bởi số nút. Ba logit, BCE chỉ trên các nút đo được, chưa bất thường sớm. AdamW lr 0,001 decay 0,001, 20 epoch, batch 64. Mỗi cấu hình cạnh thật/bỏ cạnh/xáo cạnh giữ bậc. Giữ khoảng cách gốc như đặc trưng đầu vào trong cả ba bản để đo riêng đóng góp truyền tin.

SHA-256 của `gnnp-v2/A1_TARGETS.jsonl`: `976b54998b373e8a6e4307dbc58696205bf71a7189e3d9fca3b92c4a22f4f0ba`.

Gốc học từ dự đoán ngoài nhóm của GATv2 thuần Phần 4. Validation có cả oracle và dự đoán Phần 4, định danh gốc oracle là đầu vào riêng của phép thử trần. Với nested CV, gốc được fit lại bằng GNN2 scratch cố định seed 1305 bên trong từng tập học nội bộ, cross-fit trong nhóm học nội bộ. Chọn mode và seed theo AP trung bình ca trên horizon có dương mới của hai validation nội bộ, hòa ưu tiên scratch rồi seed nhỏ. Lưu một checkpoint cạnh thật mỗi fold.

RF/MLP cùng đặc trưng không truyền tin, max z sớm, BFS xuôi hoặc ngược và PageRank theo báo cáo rw-baselines. Ghi dự đoán rồi ghép nhãn. Báo AP trung bình ca có dương, AP gộp và tỷ lệ dương, theo fold/horizon/hệ thống/gốc, cả mọi dương và dương mới. Cổng căn cứ AP theo ca của nhóm mới dùng gốc dự đoán, cạnh thật phải thắng mốc không truyền tin tốt nhất và bản xáo ở đa số fold có điểm, với chênh trung bình lớn hơn SD giữa seed.
