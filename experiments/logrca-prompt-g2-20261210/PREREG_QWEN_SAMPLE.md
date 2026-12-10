# Qwen T3 — Mẫu development cố định

Giữ 46 ID đầu trong thứ tự nhật ký đã báo ở G2, gồm cả lỗi runtime. Khóa danh sách bằng ID trước khi đọc trạng thái mới. Chọn thêm 104 ID từ 689 ID còn lại. Phân tầng theo hệ thống × RE × trạng thái T2 từ mô hình P1 đóng băng dùng để dựng JSON Qwen. Phân bổ tỷ lệ với số ID còn lại mỗi tầng bằng phần dư lớn nhất; hòa theo tên tầng. Trong mỗi tầng xếp SHA-256 của chuỗi 1305:<ID> tăng dần. Tập 150 ID gồm phần đã chạy và phần chọn theo hash, nên kết quả chỉ mô tả mẫu này. Dùng nhật ký hiện có cho ID đã chạy, giữ lần thử đầu.

Báo số thử, số phản hồi hợp lệ, số vi phạm nội dung/schema, số lỗi sinh hoặc parse nếu phân giải được từ log, số lỗi runtime khác, thời gian trung bình trên lượt đã ghi. Wilson 95% cho tỷ lệ vi phạm trên phản hồi chấm được. Báo riêng số lỗi runtime trên số lượt thử. Giữ Qwen local và prompt G. Chạy tuần tự, giữ cổng RAM/đĩa, có thể giảm yêu cầu bộ nhớ nếu thông số và ảnh hưởng được ghi lại. Không suy rộng ra toàn bộ 735 ca.
