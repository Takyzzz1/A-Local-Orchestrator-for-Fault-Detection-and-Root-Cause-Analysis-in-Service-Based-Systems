# Prompt I2 · Vai trò dịch vụ

Đơn vị là dịch vụ canonical trong từng hệ thống. Bí danh dùng lại nhãn của dịch vụ canonical đã xác nhận. Định danh chưa xác nhận thuộc deployment giữ unknown, kể cả tên giống công nghệ đã biết. Chỉ bổ sung vai trò khi nguồn kiến trúc hoặc mã triển khai chứng minh cả danh tính và vai trò. Ghi người gán, nguồn và lý do. Không xem dự đoán resolver khi gán.

Chọn 20 dịch vụ bằng thứ tự SHA-256 của `1305:system:canonical`, gán hai lần cách nhau ít nhất 24 giờ, ẩn nhãn lần đầu ở lượt hai. Báo tỷ lệ trùng và Cohen κ trên L1. So resolver, RF_STRICT và R2-GATv2 bằng 3 fold giữ riêng hệ thống, seed 1305–1307; báo accuracy trên phần trả lời và coverage, CI 95% bootstrap theo dịch vụ trong hệ thống và SD seed. Unknown ngoài mẫu số accuracy có nhãn; báo riêng số chưa có nhãn. Ngưỡng của mô hình chỉ fit trên hệ thống học.
