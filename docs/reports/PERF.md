# Prompt D · Thời gian suy luận RCAEval trên CPU

Đo thời gian thực từ lúc bắt đầu xử lý snapshot đến khi tạo xong kết quả trên CPU máy Windows, PyTorch dùng hai luồng. Mỗi tổ hợp chạy ba lần trong cùng tiến trình đã khởi động. Số đo bao gồm kiểm tra SHA-256, nạp checkpoint cho mỗi snapshot, tính đặc trưng random walk, suy luận và dựng đường gọi. HTTP, trình duyệt và thời gian khởi động Python nằm ngoài phép đo này.

| Snapshot | Nút | Cạnh | P1 (s, trung vị) | P3-Dense (s, trung vị) |
|---|---:|---:|---:|---:|
| TT · từ chối theo ngưỡng | 70 | 0 | 0,086 | 0,193 |
| SS · ảnh hưởng nhiều tầng | 21 | 12 | 0,095 | 0,204 |
| OB · demo | 13 | 0 | 0,082 | 0,178 |
| TT · demo | 72 | 0 | 0,083 | 0,192 |
| Ca dev nhiều nút nhất trong cache | 74 | 55 | 0,105 | 0,203 |
| Đồ thị mở rộng để kiểm tra giới hạn | 128 | 109 | 0,093 | 0,201 |

128 nút là giới hạn snapshot của ứng dụng và là kích thước lớn nhất đã xác minh cho cả hai chế độ. Phép đo ở 128 nút dùng đồ thị dev 74 nút mở rộng bằng một chuỗi cạnh và sao chép đặc trưng, nên đại diện cho kiểm tra dung lượng kỹ thuật. Các đồ thị dày hơn có thể có thời gian khác. Lượt mở trang Dense đầu tiên trong trình duyệt quan sát được 10,888 s trong lúc hệ thống chạy test, gồm nạp thư viện lần đầu ở tiến trình API; số này được ghi riêng với benchmark tiến trình đã khởi động.

P3-Dense refit và kiểm tra nạp lại dùng 97,047 giây CPU. Kết quả từng lần đo nằm trong [PROMPT_D_PERF.json](experiments/logrca-product-freeze-20261209/PROMPT_D_PERF.json).
