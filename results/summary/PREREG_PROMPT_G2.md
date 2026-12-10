# Prompt G2 – Đăng ký trước T4a-ML

Development – kiểm định chéo. Giữ hai trục, fold, seed 1305–1307 và chế độ gốc oracle/P1 của Prompt G. Gốc P1 từ logit fit OOF/val đã lưu. Điều kiện T2 theo đúng ngưỡng, nhiệt độ và luật loại đồng hạng của Prompt G. Xác minh chuỗi hash của Prompt G.

Đặc trưng được dựng riêng ngoài FREEZE v1. Chỉ dùng cửa sổ [-180,-60) làm neo và [0,60) làm đầu vào. Chuyển counter thành tốc độ không âm. Theo từng tên metric quan sát được, dùng max/mean robust z tuyệt đối, độ dốc z có dấu, onset z tuyệt đối từ 3 và cờ onset. Đưa thêm max robust z trung bình theo nhóm metric của hàng xóm upstream và downstream từ DKG đã khóa. Tách proxy kết nối theo token metric mạng trước nhóm lỗi ứng dụng, giữ kênh chưa biết như metric riêng. Không dùng danh tính dịch vụ, ID ca, tham số tiêm lỗi, tên hệ thống hay nhãn làm đặc trưng. Template log lỗi chỉ dùng tổng lượt và số template khác nhau trên RE3 có timestamp, container và message; bỏ thông điệp điều khiển tiêm lỗi. RE2 logts không có severity, giữ thiếu. Không dùng văn bản log trực tiếp làm đặc trưng.

Hai mô hình cố định: LogisticRegression C=1, max_iter=600 và RandomForest 100 cây, max_depth=8, min_samples_leaf=3. DictVectorizer, log1p có dấu, MaxAbsScaler fit riêng trên train mỗi lượt. Inner GroupKFold (tối đa 3, nhóm hệ thống × mã lỗi gốc) tạo xác suất OOF của phần fit. Lớp vắng ở inner có logit sàn log(1e-8). Tìm nhiệt độ bằng NLL OOF trong [0.5,3]. Chọn ngưỡng tối đa độ phủ OOF với accuracy >=0.70 trên phần T2 chấp nhận. Fit lại trên toàn bộ fit và áp nhiệt độ/ngưỡng lên val. Nếu không có ngưỡng hợp lệ thì từ chối toàn bộ.

Báo cáo accuracy bắt buộc, accuracy chọn lọc, coverage, ma trận nhầm lẫn theo hai trục và hai chế độ gốc. CI 95% percentile, 2000 bootstrap, lấy mẫu theo ID ca để giữ các lượt lặp giữa fold và seed cùng nhau. Đối chiếu luật Prompt G trên đúng tập chấm. Phát hành khi accuracy chọn lọc >=0.70 và coverage >=0.30, cả hai trục P1. Nếu có nhiều ứng viên đạt, ưu tiên coverage tối thiểu giữa hai trục cao hơn rồi accuracy trung bình. Chỉ bật theo họ cho họ có metric chọn lọc đạt 0.70 và có lượt trả lời trên cả hai trục; nếu không có ứng viên qua cổng chung, giữ hướng điều tra chung.

## SHA-256
- `254ef3c019652e7121c2812de9b2f7939fbf37dd8b4283d649069821dad9eeb5`  `scripts/audit_prompt_g2.py`
- `85d8122fa936c793811708545710d73fcc74d7f8fc3f9e350a712ac42276b331`  `scripts/run_prompt_g.py`
- `e9546af1da43201ef0780ad6458a27edd173f33f6511b8ae97441c6961b964a3`  `experiments/logrca-prompt-g-20261210/PREREG_PROMPT_G.md`
- `3abe6801d48bb8993b8fc3c1a88282b3d30e8569202a4dc2711e0bedc42bdb48`  `experiments/logrca-prompt-g-20261210/T4_PREDICTIONS.csv`
- `4b3b88f3fe05ef013fa4f40e4c9a2a1b859b3bd91b250ae98d83c1de9aa86011`  `runs/rcaeval-v2/parquet-RE1-OB/MANIFEST.csv`
- `fbd15a3d04caae5398b61ae2eb12870ff7680877a4ee87bd12b0cc7c4f3a054a`  `runs/rcaeval-v2/parquet-RE1-SS/MANIFEST.csv`
- `ffdc927df3935fd58c3a6903932cc9b0894122e19130a527b2f6ec63f85207c6`  `runs/rcaeval-v2/parquet-RE1-TT/MANIFEST.csv`
- `996c10ec371570ef0f6a8b55544f4eab8a3e6f75ecf1cf9065f7b95313f91677`  `runs/rcaeval-v2/parquet-RE2-OB/MANIFEST.csv`
- `b26fd25ecdfa52eccb003c31f006bddacd4d675b516243fc6d663d329bb979b5`  `runs/rcaeval-v2/parquet-RE2-SS/MANIFEST.csv`
- `6ea95e8113fa863c872bf9ecd8f5098bcd2fe996e0c9361849fbd5b5840d5e7d`  `runs/rcaeval-v2/parquet-RE2-TT/MANIFEST.csv`
- `da956ea791df99e14f8c3b40ba394958cd5ab51b7c803886a92eef8a300e45a2`  `runs/rcaeval-v2/parquet-RE3-OB/MANIFEST.csv`
- `fa0fb2e54d2c1ac97400eff22cef0a7e41562ca672bbe0cd85742406794da33d`  `runs/rcaeval-v2/parquet-RE3-SS/MANIFEST.csv`
- `63c74bab35e71d539595744413651135e2a4257889b239dc706d9b6072886e18`  `runs/rcaeval-v2/parquet-RE3-TT/MANIFEST.csv`
