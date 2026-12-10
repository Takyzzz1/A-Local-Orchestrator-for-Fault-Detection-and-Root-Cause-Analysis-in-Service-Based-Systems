# Giao thức chấm holdout RCAEval đã khóa

**Trạng thái: chưa mở.** Chỉ chấm sau khi người dùng xác nhận riêng. Trước lần chấm, xác minh Git commit, FROZEN_PIPELINE.json, checksum từng artifact, checksum split và niêm phong RCAEval. Chốt danh sách điểm dự đoán từ các mô hình đã khóa trước khi đọc mục tiêu chấm. Một lượt đánh giá dùng chung cho mô hình chính và mọi đối chứng. Ghi một biên bản mở độc quyền có commit, hash dự đoán, thời điểm và phạm vi. Nếu xảy ra lỗi sau khi mở, lưu sự cố và kết quả dở dang; không tự chạy lần hai. Không đổi mô hình, đặc trưng, split, ngưỡng, mục tiêu hoặc quy trình chấm sau khi xem kết quả.

## Phạm vi và phương pháp

- Giữ nguyên 14 outer trong SPLITS.json: 3 fold theo hệ thống và 11 fold theo họ lỗi. Mỗi artifact fit trên **toàn bộ dev của outer tương ứng**, tức hợp của fit và validation trước đây. Không dùng một model fit trên hợp của cả 735 ca để chấm các outer. Seed 1305. Không chọn lại tham số trên holdout.
- Phát hiện lỗi dùng **RF GNN1** với metric, mặt nạ thiếu và bậc trung bình của đồ thị. Bỏ offset, vị trí bản ghi, timestamp, độ dài và số điểm khỏi tensor. Ngưỡng 0,5. Công thức cửa sổ giữ nguyên, gồm cửa sổ âm [−60,0), dương [0,+60), neo [−180,−60) giây so với tiêm. Placebo dùng cặp [−180,−120) và [−120,−60), neo [−300,−180), giữ nguyên model và ngưỡng.
- Xếp hạng nguyên nhân gốc dùng **RF đầy đủ GNN2**. Đối chứng cùng danh sách ứng viên là max robust z không cắt trần, MLP không cạnh, GATv2 cạnh thật, GATv2 xáo cạnh giữ bậc và kỳ vọng thứ hạng ngẫu nhiên đồng đều. Max z và ngẫu nhiên không có tham số cần fit. GATv2 dùng cấu hình mặc định đã kiểm tra, fit 60 epoch cố định trên toàn bộ dev, không tách riêng dừng sớm. Metric **[0,+60)** giây được phép cho xếp hạng sau quan sát. Neo và cấu trúc đồ thị dùng thông tin trước tiêm. Tên dịch vụ, nhãn vai trò và thời điểm tiêm không là đặc trưng của mô hình.

## Đơn vị chấm và khoảng tin cậy

- **GNN1:** Đơn vị dự đoán là cửa sổ, đơn vị ghép là ca. Báo ROC-AUC trên cặp thật và FAR trên cửa sổ âm tại ngưỡng 0,5. Placebo báo AUC sớm/muộn, FAR trên cả hai cửa sổ đều bình thường và số cặp hợp lệ. Chấm placebo như phép kiểm tra trôi, không gộp vào AUC thật.
- **GNN2:** Đơn vị chấm là ca. Báo **Hit@1** chính, kèm **Hit@3** và **MRR**. Tính kỳ vọng khi đồng hạng bằng hoán vị đều trong nhóm bằng điểm. Dùng cùng ứng viên cho mọi phương pháp. Báo riêng số ca thiếu gốc trong tập ứng viên hoặc thiếu cửa sổ đủ điều kiện, kèm mẫu số và độ phủ. Điểm chính tính trên các ca đủ điều kiện theo đặc tả đã đăng ký.
- **CI 95%:** Bootstrap 10.000 lượt, seed 1305, lấy mẫu lại nhóm ca lặp có hoàn lại. Một nhóm là hệ thống × họ lỗi × dịch vụ tiêm đã chuẩn hóa. Giữ toàn bộ ca trong nhóm, hai cửa sổ của mỗi ca và các dự đoán của mọi phương pháp trong cùng lượt lấy mẫu. Dùng phân vị 2,5% và 97,5%. Chênh lệch phương pháp dùng bootstrap ghép cặp trên cùng nhóm. Báo số nhóm và ca trong từng lát, không coi các cửa sổ hay ứng viên là mẫu độc lập.
- Báo riêng từng fold, từng hệ thống và tổng gộp **theo từng trục LOFO**. Một ca có thể xuất hiện ở cả trục hệ thống và trục họ lỗi, nên không gộp chung hai trục thành hai quan sát độc lập. Nếu một lát không đủ nhãn để tính AUC, ghi thiếu cùng mẫu số. Giữ toàn bộ kết quả âm.

Không có bước mở hay giải mã nhãn holdout nào trong lượt đóng băng này.
