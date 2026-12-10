# Kiểm tra trước khi sửa Workbench

- DKG gọi đường sample khi mở trang. Phản hồi HTTP 200, 27.953 byte, chứa danh sách tên và cặp cạnh. ID của mẫu đóng băng không được đăng ký trong kho incident nhập thô nên GET DKG theo ID đó trả 404, 51 byte. Trong giao diện, DKG dùng bản chuyển đổi trực tiếp từ phản hồi sample; không phụ thuộc GET nói trên. Ca thiếu cạnh vẫn phải cho xem nút.
- Trace hệ thống theo đường cũ trả 404, 51 byte cho cùng ID. UI mẫu không gửi request này. Nhánh suy luận mẫu và upload JSON đóng băng chỉ cập nhật đồ thị và T4, bỏ qua nguồn spans/logs và bảng công cụ.
- Spans và Logs không có route riêng trước khi chỉnh. Hai URL trả 404, 22 byte. Parser cũ gom span và log cùng trường spans; giao diện chỉ có công tắc log trên cùng bảng.
- Chrome ghi một lỗi tài nguyên HTTP 404 và hai request API thành công cho health và sample. Không có lỗi module JavaScript trong lần mở này. Three.js lấy từ thư mục vendor cục bộ. Nhánh cũ không có lỗi 500 hay bằng chứng cho thấy đường dẫn tương đối làm hỏng nguồn dữ liệu.
