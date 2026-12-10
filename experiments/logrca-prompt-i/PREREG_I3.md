# Prompt I3 · Pilot độc lập Corpus B

Dự kiến 40 episode mới, mỗi họ 8 ca: multihop quorum, quorum noisy missing, reply corruption, upstream explicit rejection, upstream response delay. Tạo ID mới theo họ và lượt, seed 1305; ghi đối chiếu ID và hash với các lần thu cũ. Mỗi lượt xác định mục tiêu can thiệp trước khi chạy. Gốc là dịch vụ trực tiếp nhận can thiệp theo cấu hình injector; T1 dùng các cửa sổ bình thường và sự cố, có mốc inject cố định. Episode thiếu trace, mốc thời gian hoặc metric phải ghi lỗi thu; không loại theo kết quả mô hình.

Thu trace và metric bằng collector sandbox hiện có. Lưu nhãn riêng trước suy luận. Dùng FREEZE v1 với ngưỡng và temperature hiện có, chạy dự đoán một lần và lưu trước khi ghép nhãn. Báo Hit@1 T2 với từ chối tính vào mẫu số, accuracy và coverage T1/T2, Wilson 95% theo ca cho tỷ lệ và số lỗi thu. Đây là kiểm tra độc lập quy mô nhỏ trên sandbox. Chỉ tiếp tục khi kiểm tra tài nguyên, Docker, Kubernetes và đường thu trace thành công.
