# Prompt E · Đăng ký trước

Development – kiểm định chéo. Giữ nguyên FREEZE v1, GNN1/GNN2, ngưỡng, temperature, split, nhãn, dữ liệu gốc và checkpoint A4. Không đọc dữ liệu niêm phong. Dùng 14 fold RCAEval (3 hệ thống, 11 loại lỗi), seed 1305–1307. GNN0 dùng 3 lượt giữ riêng hệ thống và cùng seed. INPUTS.sha256 xác định đầu vào và mã chạy.

## GNN-P

Giữ 3 horizon, mặt nạ cặp có nhãn chưa bất thường sớm và snapshot [0,+60) đã khóa. Gốc GNN2 là argmax P1 từ CAL-root OOF và FUSION-root val đã lưu; nhóm lặp giữ nguyên hoặc gộp bảo thủ theo hệ thống × họ lỗi khi metadata không có tên gốc liên ca. E1 dùng max_z sớm, PPR từ gốc (alpha 0,15), khoảng cách hai chiều chia n+1, cờ downstream, chênh onset theo khung 15 giây và cờ đủ onset. E1-RF dùng bộ RF chẩn đoán 48 cây theo cấu hình dự án; E1-GATv2 dùng WholeNetwork FULL, L3, 12 epoch, AdamW 0,001, weight decay 0,001. Hai mô hình dùng cùng đầu vào nút. E2 là P1 học hệ số không âm, z-score theo ca giữa các nút, trên max_z và hai nguồn E1 OOF.

Hiệu chỉnh và học fusion lồng trong từng block dự đoán OOF của nguồn gốc. Chia block theo nhóm thành ba phần, xoay phần học E1, phần học trọng số P1 và phần tạo logit hiệu chỉnh. Với outer val, E1 fit toàn bộ fit và P1 fit từ điểm E1 OOF. Thử nhiệt độ [0,5;3] cùng ngưỡng tối đa coverage dưới điều kiện accuracy fit ≥ 0,70. E3 áp riêng cho max_z với điểm cắt đã khóa theo fold. Mỗi họ điểm thử gộp và tách theo hệ thống, dùng calibrator gộp khi hệ thống val chưa có trong fit. Ngưỡng trống dẫn đến abstain. Báo số cạnh và cặp nhãn theo fold Sock Shop cùng ngưỡng và các mức trả lời. Mốc max_z v1 giữ nguyên.

Cổng thay thế yêu cầu accuracy ≥ 0,70 và coverage ≥ 0,85 trên cả hai trục, mỗi fold hệ thống có coverage >0, và accuracy trung bình hai trục giảm không quá 0,01 so với v1 hoặc coverage trung bình hai trục tăng ≥0,05. Chọn trong ứng viên qua cổng theo accuracy trung bình hai trục cao nhất, hòa thì chọn coverage cao hơn rồi theo tên. Chạy ba đối chứng cho ứng viên học từ gốc được chọn (hoặc có accuracy cao nhất nếu không có ứng viên học từ gốc qua cổng): bỏ cạnh, xáo giữ bậc, gốc ngẫu nhiên theo hash(seed,case) đều refit cổng/đầu ra trên cùng split. Nếu phương pháp được chọn là E3, các đối chứng đồ thị không ảnh hưởng công thức max_z; vẫn kiểm ứng viên học từ gốc tốt nhất.

## GNN0

R1 dùng đồ thị catalog đóng băng, bậc vào/ra, tỷ phần bậc theo hệ thống, entry/leaf/hub, RWPE hai chiều và hash 32 chiều cho trigram tên. Telemetry dùng đặc trưng STRICT pre-inject đã đăng ký. Điều kiện thiếu thống kê lưu lượng caller–callee so sánh được trên cả ba hệ thống: chỉ có tỷ phần cạnh, không diễn giải là tỷ lệ lưu lượng. LR C=1, RF 48 cây depth 5, GATv2 nhỏ theo AppModel 20 epoch. R2 giữ câu trả lời resolver và chỉ xét ML trên phần còn lại. Nested LOSO ở hai hệ thống fit để fit temperature [0,5;3] và ngưỡng confidence cho ML đạt accuracy fit ≥0,85. Resolver theo fit trong từng lượt. Báo thêm macro-F1 dự đoán bắt buộc; coverage và accuracy đối với mẫu trả lời là chính. So với resolver v1 coverage 0,5843. R2 chỉ qua cổng nếu accuracy ≥0,85, coverage ≥0,6843 và mỗi fold accuracy ≥0,70. Chọn accuracy trước, coverage sau, rồi theo tên.

## Số liệu và đóng băng

Accuracy và coverage gộp theo đơn vị chấm trên từng trục. CI 95% bootstrap theo ca GNN-P (giữ các lượt lặp của cùng ID cùng nhau) và theo dịch vụ GNN0, 10.000 lượt, seed bootstrap 1305. SD mẫu giữa ba seed. Ghi thời gian CPU theo lượt. Nếu có ứng viên thắng thì fit lại trên toàn bộ dev, hiệu chỉnh phát hành từ điểm OOF, nạp lại và kiểm tra ba ca; checkpoint GNN1/GNN2 của FREEZE_v2 trỏ đúng v1. Nếu không có ứng viên qua cổng, giữ nguyên v1. So logit GNN1/GNN2 bằng checkpoint v1 trên ba fixture development.

### Sửa lỗi thực thi GNN0

Lượt đầu GNN0 phát cảnh báo log(0) vì RF cho xác suất bằng 0 ở một số lớp. Các kết quả đó bị loại trước khi xem điểm, lưu riêng vào thư mục audit. Chặn xác suất dưới 1e-8 trước khi lấy log, giống mức đã dùng cho lớp vắng, và tính NLL bằng logsumexp. Giữ nguyên mô hình, tiêu chí, ngưỡng, lưới nhiệt độ, fold và seed.
