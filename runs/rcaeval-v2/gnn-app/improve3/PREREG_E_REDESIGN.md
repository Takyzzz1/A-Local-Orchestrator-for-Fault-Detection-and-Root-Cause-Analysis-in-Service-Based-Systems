# Dữ liệu mô phỏng GNN3 · Sửa bộ sinh trước fit

Lượt sinh đầu có 276/1.424 ca tra theo họ lỗi sai, dưới cổng 30%. Chưa huấn luyện. Giữ đồ thị, ca, đặc trưng và bốn ánh xạ hành động đã đăng ký. Thay cờ hard bằng XOR của `q >= 0` với `replica <= 2`, trong đó q giữ nguyên từ PREREG. Bốn profile cân bằng hai nhánh trong mỗi họ lỗi và gốc. Dấu của q quyết định profile nào thuộc nhánh nào, nên vị trí gốc vẫn ảnh hưởng đến hành động ở cùng profile. Cân bằng này là can thiệp thiết kế mô phỏng, không phản ánh tỷ lệ trên testbed. Ghi riêng kết quả v1 và v2. Chỉ huấn luyện khi cổng prior v2 đạt.
