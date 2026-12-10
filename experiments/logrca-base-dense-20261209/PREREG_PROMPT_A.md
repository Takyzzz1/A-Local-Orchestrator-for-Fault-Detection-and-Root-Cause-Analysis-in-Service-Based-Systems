# Đăng ký trước Prompt A · MLP và GATv2 FULL

Thực hiện Prompt A trong bộ prompt thay thế ngày 09/12. Dừng tại báo cáo Prompt A trước khi chuyển sang Prompt B. RCAEval dùng 14 split fit/val đã khóa cho GNN1/GNN2/GNN-P và ba lượt P2 cho GNN0. Corpus B chỉ dùng 168 ca dev đã khóa, năm lượt giữ lại họ. GNN0 Corpus B bị chặn do thiếu nhãn vai trò cùng mapping. Không mở tập chấm niêm phong hoặc dữ liệu đánh giá ngoài.

## GATv2 và MLP trên cùng đầu vào

GATv2 FULL, lưới L={2,3,4,6}, ablation và cross-fit tương thích với PREREG_STEP2.md của lượt đang chạy. Dùng lại các artefact GATv2 ngoài nhóm và val từ lượt đó sau khi xác minh sidecar SHA-256, thứ tự nút, khóa ca/cửa sổ, mapping và phạm vi học/đoán. Các tệp mới được ghi độc quyền vào thư mục này, có checksum nguồn GATv2. Bỏ cạnh cho cổng là cô lập nút thật sự; ablation chỉ bỏ cạnh gọi vẫn giữ virtual node và được lưu riêng.

MLP mỗi nhiệm vụ có hai lớp ẩn 16 chiều, ELU và LayerNorm, không xét cạnh hoặc virtual node trong forward. MLP dùng đúng đặc trưng nút FULL, các thành phần PPR, RWPE và embedding walk khớp với GATv2 trong từng lượt học, cùng phép chiếu SVD fit-only. GNN1 dùng mean/max pooling toàn đồ thị, GNN2 dùng listwise loss trên ứng viên hợp lệ, GNN0 và GNN-P dùng cùng nhãn và mask như GATv2. 15 epoch cố định, AdamW 0,001, weight decay 0,001, batch tối đa 64, cùng CPU và seed 1305–1307. Kiểm tra RAM và ổ đĩa tối thiểu 3 GiB trước fold và trong quá trình train. Thứ tự GNN2 → GNN-P → GNN1 → GNN0.

## Logit, tham chiếu và cổng

Khớp từng train/predict block đã khóa của GATv2. Tập học MLP và RF của block chỉ gồm nhóm train của block. Kiểm tra không có nhóm trùng train/predict, không thiếu slot, mỗi ca fit có một block OOF, val học mô hình trên fit. Lưu logit MLP, GATv2 FULL, xáo, cô lập, ablation bỏ riêng cạnh gọi, và RF tương ứng. RF_full GNN2 dùng log-odds của xác suất đã chặn vào [10⁻⁶, 1−10⁻⁶]; RF_STRICT GNN0 dùng log xác suất từng lớp theo mapping L2_COARSE cố định. Các RF còn lại dùng đặc trưng gốc theo task làm chẩn đoán, cũng chuyển sang log-odds. Các biến đổi RF đơn điệu đối với bài toán xếp hạng; không gọi xác suất RF là logit nguyên sinh.

Mốc mạnh nhất lấy từ MLP, RF, max z, probe và prior tương thích trên cùng phạm vi, chọn theo điểm trung bình cặp. Báo kèm GATv2 P0 cũ, PPR thuần và RF + PPR cùng đối chứng khi tương thích. Cổng cần cận dưới CI cặp > 0, hai đối chứng cạnh làm mất ít nhất nửa mức tăng và lát yếu nhất không giảm. Báo SD seed, số ca duy nhất và số lượt val để phân biệt các fold RCAEval lặp ID. GNN1 RCAEval thiếu luật probe tương ứng nên trạng thái cổng là BLOCKED kể cả khi tính được AUC của các mô hình khác. Kết quả là thăm dò trên development.
