# PREREG A10: đánh giá online khi không biết thời điểm lỗi

Chỉ dùng RCAEval development và dữ liệu Hotel đã có. Không thu mới, không sửa FREEZE v1. Đăng ký này phải được commit/hash trước khi chạy.

## Replay trực tuyến
Đưa chuỗi metric vào tuần tự theo khung 30 giây. Với mỗi khung, baseline là cửa sổ trượt 2 phút ngay trước khung hiện tại, dùng median/MAD trượt. Không dùng thời điểm tiêm lỗi để tạo baseline hay quyết định cảnh báo. Chấm T1 ở từng khung; cảnh báo tại khung đầu tiên xác suất đạt ngưỡng T1 hiện có, giữ nguyên ngưỡng.

## Chỉ số
Báo cáo theo tập dữ liệu và tổng hợp, kèm CI 95% bootstrap theo ca: tỷ lệ ca có cảnh báo đầu tiên trong [0,+180 giây]; độ trễ cảnh báo đầu tiên trừ thời điểm tiêm (median, p90); số cảnh báo/giờ trên đoạn bình thường trước −60 giây. Cố định 10.000 bootstrap resample, seed 20261223. Ca không cảnh báo được tính là miss, không đưa vào latency median/p90; n latency được báo riêng.

## T2 và độ nhạy
Tại mốc cảnh báo đầu tiên, chấm Hit@1, Hit@3, MRR; ca không phát hiện là miss trong tỷ lệ phát hiện và không có T2 alert-time. So sánh với kết quả chuẩn đã lưu, không chấm lại GAIA. Phân tích độ nhạy dùng các mốc cắt −30, +30, +60 giây so với mốc chuẩn đã đăng ký; báo riêng từng mốc, cùng tập ca và cùng scorer.

## Báo cáo và giới hạn
Báo số ca, số phát hiện, CI, latency median/p90, false alarms/hour, T2 và khoảng tin cậy, đường dẫn/hash đầu vào-kết quả. Nếu FREEZE v1 nguyên trạng giảm kết quả, ghi đó là hạn chế; tuyệt đối không huấn luyện lại/điều chỉnh ngưỡng để sửa kết quả. Loại dữ liệu không đủ chuỗi thời gian được liệt kê, không tự thay tiêu chí.
