# Phần 3 — GNN1 phát hiện lỗi

Thăm dò trên RCAEval đã dùng. Dùng đúng 14 fit/val của SPLITS đã khóa, CPU, seed 1305–1307. Không đọc nhãn niêm phong. Ngân sách 2 giờ, dừng nếu vượt 4 giờ hoặc vi phạm sàn 3 GiB. Trước các biến thể mới, tái lập RF cũ với 48 cây depth 5 seed 1305 trên đầu vào lịch sử của từng fit; AUC trung bình cần khớp mốc 0,948 trong ±0,001.

Hai cửa sổ thật [−60,0), [0,60) và cùng neo [−180,−60). Placebo quan sát [−180,−120), [−120,−60), neo [−300,−180). Hai phía cùng độ dài, DKG giữ nguyên. Đặc trưng node là neo đã mask, max/khung robust z, mask, onset trong chính cửa sổ với bin 15 giây và z≥3. Bỏ timestamp, offset tuyệt đối, vị trí trong bản ghi, độ dài và số điểm. Dùng metadata dự đoán không nhãn, ghi xác suất theo slot trước khi ghép dấu thật. Ca thiếu cặp placebo báo mẫu số.

GATv2 residual L2 hidden 16 dropout 0,1, graph readout mean+max, BCE, AdamW lr 0,001 decay 0,001, batch 64, 20 epoch cố định. Hai cấu hình scratch/transfer, ba bản thật/bỏ cạnh/xáo giữ bậc cho mỗi cấu hình, ba seed. Outer transfer chỉ dùng encoder đúng fold. Inner transfer tạo encoder chỉ trên nhóm fit nội bộ (tối đa 512 cửa sổ, 1 epoch, cùng mask 20%). Dùng hai inner GroupKFold trong fit theo nhóm hệ thống × họ lỗi × dịch vụ tiêm để chọn mode và seed theo AUC, hòa ưu tiên scratch rồi seed nhỏ. Lưu một checkpoint cạnh thật đã chọn mỗi fold.

RF 48 cây depth 5 và MLP hidden 12, tối đa 200 vòng, cùng đặc trưng sau readout mean+max không truyền tin. Báo ROC-AUC và FAR thật ở 0,5, AUC và FAR placebo, từng hệ thống (TT riêng), fold và SD giữa seed. Cổng cấu trúc dùng AUC thật của cạnh thật so với bỏ cạnh và xáo cạnh cùng mode; đa số fold và chênh lệch trung bình lớn hơn SD chênh giữa seed. Phép thử placebo là chẩn đoán thời gian, không chọn mô hình bằng điểm placebo.
