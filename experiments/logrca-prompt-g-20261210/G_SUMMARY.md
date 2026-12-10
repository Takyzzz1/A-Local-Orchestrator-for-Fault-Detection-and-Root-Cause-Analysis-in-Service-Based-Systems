# Prompt G – Đề xuất xử lý sau chẩn đoán

Development – kiểm định chéo. Đăng ký trước ở commit e41e16d. Giữ FREEZE v1. Đánh giá T4a dùng cache 735 ca, đúng val đã khóa. Trục loại lỗi có các ca lặp qua fold. Hợp các lượt val có 525 ID duy nhất; phạm vi 735 là toàn bộ tập phát triển dùng trong phép chia. Các số gộp dưới đây tính theo lượt ca–fold–seed. Số ID duy nhất ghi riêng.

| Trục | Gốc | Lượt / ID | Accuracy bắt buộc | Accuracy trên phần trả lời | Coverage |
|---|---|---|---:|---:|---:|
| fault_type | oracle | 4725 / 466 | 28.70% | 50.00% | 5.33% |
| fault_type | P1 | 4725 / 466 | 27.28% | 60.62% | 4.08% |
| system | oracle | 885 / 221 | 38.64% | — | 0.00% |
| system | P1 | 885 / 221 | 36.72% | 37.50% | 0.90% |

T4a dùng gốc P1 không đạt 70% trên phần trả lời ở cả hai trục. Chỉ CPU và delay từng được trả lời. Bộ nhớ, đĩa, kết nối và ứng dụng không có lượt trả lời chọn lọc. Kênh network là proxy gộp, chưa xác nhận mất gói. Cache không có bằng chứng log theo nhóm đủ để tính z-score log.

Workbench dùng hướng điều tra chung khi T2 trả lời và chỉ đề xuất thu thêm bằng chứng khi T2 từ chối. Danh mục theo họ lỗi chỉ được thử trong kiểm thử chức năng. Chưa đo tỷ lệ vi phạm Qwen trên 735 ca. Thời gian CPU của lượt đánh giá T4a là 6,33 giây.

## Ma trận nhầm lẫn

Hàng là nhãn thật. `guess` là dự đoán bắt buộc. `predicted` áp cả ngưỡng và mặt nạ họ lỗi.

### fault_type / oracle / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 249 | 633 | 0 | 0 | 0 | 0 | 0 |
| memory | 216 | 144 | 0 | 0 | 0 | 0 | 0 |
| disk | 243 | 639 | 0 | 114 | 0 | 0 | 0 |
| delay | 45 | 156 | 0 | 963 | 0 | 0 | 0 |
| connection | 72 | 222 | 0 | 636 | 0 | 0 | 0 |
| application | 342 | 0 | 0 | 42 | 9 | 0 | 0 |

### fault_type / oracle / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 42 | 0 | 0 | 0 | 0 | 0 | 840 |
| memory | 0 | 0 | 0 | 0 | 0 | 0 | 360 |
| disk | 66 | 0 | 0 | 12 | 0 | 0 | 918 |
| delay | 0 | 0 | 0 | 84 | 0 | 0 | 1080 |
| connection | 18 | 0 | 0 | 24 | 0 | 0 | 888 |
| application | 0 | 0 | 0 | 6 | 0 | 0 | 387 |

### fault_type / P1 / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 249 | 633 | 0 | 0 | 0 | 0 | 0 |
| memory | 216 | 144 | 0 | 0 | 0 | 0 | 0 |
| disk | 234 | 644 | 0 | 118 | 0 | 0 | 0 |
| delay | 112 | 158 | 0 | 894 | 0 | 0 | 0 |
| connection | 104 | 241 | 0 | 580 | 2 | 0 | 3 |
| application | 342 | 1 | 0 | 50 | 0 | 0 | 0 |

### fault_type / P1 / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 28 | 0 | 0 | 0 | 0 | 0 | 854 |
| memory | 0 | 0 | 0 | 0 | 0 | 0 | 360 |
| disk | 28 | 0 | 0 | 12 | 0 | 0 | 956 |
| delay | 0 | 0 | 0 | 89 | 0 | 0 | 1075 |
| connection | 9 | 0 | 0 | 21 | 0 | 0 | 900 |
| application | 0 | 0 | 0 | 6 | 0 | 0 | 387 |

### system / oracle / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 33 | 81 | 0 | 0 | 0 | 0 | 0 |
| memory | 12 | 156 | 0 | 0 | 0 | 0 | 0 |
| disk | 15 | 99 | 0 | 24 | 0 | 0 | 0 |
| delay | 6 | 15 | 0 | 153 | 0 | 0 | 0 |
| connection | 6 | 99 | 0 | 81 | 0 | 0 | 0 |
| application | 90 | 6 | 0 | 6 | 3 | 0 | 0 |

### system / oracle / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 0 | 0 | 0 | 0 | 0 | 0 | 114 |
| memory | 0 | 0 | 0 | 0 | 0 | 0 | 168 |
| disk | 0 | 0 | 0 | 0 | 0 | 0 | 138 |
| delay | 0 | 0 | 0 | 0 | 0 | 0 | 174 |
| connection | 0 | 0 | 0 | 0 | 0 | 0 | 186 |
| application | 0 | 0 | 0 | 0 | 0 | 0 | 105 |

### system / P1 / guess

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 33 | 81 | 0 | 0 | 0 | 0 | 0 |
| memory | 12 | 156 | 0 | 0 | 0 | 0 | 0 |
| disk | 15 | 99 | 0 | 24 | 0 | 0 | 0 |
| delay | 17 | 21 | 0 | 136 | 0 | 0 | 0 |
| connection | 9 | 99 | 0 | 78 | 0 | 0 | 0 |
| application | 101 | 0 | 0 | 4 | 0 | 0 | 0 |

### system / P1 / predicted

| Nhãn thật | cpu | memory | disk | delay | connection | application | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 0 | 0 | 0 | 0 | 0 | 0 | 114 |
| memory | 0 | 0 | 0 | 0 | 0 | 0 | 168 |
| disk | 0 | 0 | 0 | 0 | 0 | 0 | 138 |
| delay | 0 | 0 | 0 | 3 | 0 | 0 | 171 |
| connection | 0 | 0 | 0 | 4 | 0 | 0 | 182 |
| application | 1 | 0 | 0 | 0 | 0 | 0 | 104 |

## Kiểm thử và ví dụ Workbench

Bộ test mã nguồn được chạy theo danh sách tệp test, với **87 test đạt**. Chạy khám phá đệ quy từ thư mục gốc gặp lỗi quyền đọc ở một thư mục dữ liệu cũ. Ba test T4 kiểm tra ràng buộc danh mục, nhánh từ chối T2 và việc phát hiện tên dịch vụ, số liệu hoặc thao tác không có trong JSON.

- Có gốc nghi vấn: [JSON](../../docs/screenshots/wb_recommend.json) và [ảnh Workbench](../../docs/screenshots/wb_recommend.png).
- T2 từ chối do thiếu đặc trưng trong bản sao của fixture: [JSON](../../docs/screenshots/wb_recommend_abstain.json) và [ảnh Workbench](../../docs/screenshots/wb_recommend_abstain.png).
- Xuất báo cáo: đã xác minh Markdown chứa trạng thái người vận hành đánh dấu. Nút In / lưu PDF dùng trình in của trình duyệt. [Ảnh](../../docs/screenshots/wb_report_export.png).

## T3 Qwen

Lượt thử kỹ thuật ban đầu nhận 4 phản hồi đạt kiểm tra và 1 lỗi sinh/phân tích JSON. Artefact: `QWEN_PILOT.csv`. Ca lỗi đã chạy được khi điều chỉnh ngân sách token. Lượt chính dùng JSON gọn, tối đa 8 mục theo dõi và ngân sách sinh 384 token. Log tiếp tục ở `QWEN_NARRATION.csv`. Kết quả trên toàn bộ 735 ca chỉ được tổng hợp khi có đủ 735 dòng.

[Tiến độ và tỷ lệ khi hoàn tất](QWEN_STATUS.md).
