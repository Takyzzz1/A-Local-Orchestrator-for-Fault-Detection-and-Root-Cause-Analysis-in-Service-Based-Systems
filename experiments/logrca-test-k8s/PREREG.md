# Pha A · Giao thức dự kiến cho Hotel Reservation

Trạng thái: hồ sơ trình duyệt cho đợt thu chính thức. Chỉ dự kiến chạy pilot kỹ thuật trước khi gửi duyệt. Pilot được đánh dấu riêng và không tham gia huấn luyện, hiệu chỉnh hoặc chấm.

## Hệ thống, cỡ mẫu và tải

- Hotel Reservation duy nhất thuộc TEST Pha A. Nguồn triển khai là DeathStarBench tại commit `6ecb09706140f8730b5385c08f1386c654c3c526`, giấy phép GPL-2.0. Manifest pilot lấy từ commit này. Image ứng dụng công khai được ghim theo digest trong PILOT_IMAGES.csv. Chưa có bằng chứng image upstream được build từ chính commit của manifest.
- Cụm kind 0.27.0, Kubernetes v1.32.2, một nút. Một replica mỗi dịch vụ. Docker báo 8,27 GB RAM khả dụng cho máy ảo, nên chọn triển khai tuần tự. Prometheus lưu 30 phút, Jaeger giới hạn 50.000 trace trong bộ nhớ. Không bật Loki hoặc Istio.
- Dự kiến 50 ca, gồm hai lượt cho mỗi tổ hợp của năm lỗi CPU, MEM, DISK, DELAY, LOSS và năm dịch vụ geo, search, profile, rate, reservation. Xáo thứ tự bằng seed 2026. Ước tính 10 giờ thu, chưa gồm tải image, pilot, và thời gian xử lý ca hỏng.
- Tải hỗn hợp 60% tìm phòng, 20% gợi ý, 10% đăng nhập, 10% đặt phòng. Dùng tài khoản thử nghiệm upstream. Seed 2026, chọn lại tốc độ 10–30 yêu cầu mỗi giây sau mỗi 45 giây. Trace nền phải chứng minh dịch vụ đích thực sự có lưu lượng.
- Hai ca pilot dự kiến kiểm CPU tại geo và tại search. Mỗi ca có tối thiểu 300 giây nền, 240 giây giữ lỗi và 180 giây hồi phục. Tiêm giới hạn trong container đích. Đợt chính thức cần ghi chính xác phiên bản công cụ và tham số lỗi trong phụ lục trước thu; không dùng pilot để chọn tham số theo điểm mô hình.

## Thu và kiểm định chất lượng

- Ghi mốc tiêm, xác nhận lỗi có hiệu lực, kiểm tra hồi phục. Lấy metric cAdvisor/Prometheus và trace Jaeger. Xuất metrics.csv, traces.csv, inject_time.txt, nhãn gốc riêng và log nếu có. Chỉ đánh dấu một ca hợp lệ khi đường tải, metric nền/sớm và trace cho thấy thu thập đúng, lỗi có hiệu lực và cụm không bị lỗi ngoài kịch bản.
- Trước và trong từng ca, ghi tiến trình huấn luyện và tải CPU nền ngoài các thành phần pilot vào nhật ký. Dừng hoặc đánh dấu loại ca nếu có GRU, huấn luyện khác hoặc tác vụ nặng ngoài cụm. Ghi việc kiểm soát này trong data card cùng thời điểm đo, số ca bị loại và lý do. GRU tiếp tục sau khi kết thúc đợt thu và khi máy rảnh.
- Tách pilot và test chính thức. Khi thu chính thức được duyệt, ghi SHA-256 cho từng ca, niêm phong nhãn và chỉ chấm sau khi lưu dự đoán. Chỉ dọn bộ đệm telemetry của đúng ca sau khi xác nhận bản xuất.

## Chấm một lần

- Dùng FREEZE v1 nguyên trạng, SHA-256 `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`. Đối chứng gồm ngẫu nhiên, max_z, RF_full và GATv2 FULL. T1 báo AUC, độ đúng và độ phủ. T2 báo Hit@1, Hit@3, MRR, độ đúng và độ phủ. TP báo AP, độ đúng và độ phủ. Bootstrap ghép cặp phân tầng theo loại lỗi, 10.000 lượt.
- Pha A ưu tiên FREEZE v1. Trước khi mở nhãn, cần chốt một trong hai cách: chấm v1 một lần, hoặc giữ nguyên niêm phong đến khi v2 cũng đóng băng để chấm cùng lượt. Nếu chấm v1 trước và sau đó phát triển v2, dùng một tập kiểm tra độc lập mới cho v2.
