# A8. Kiểm thử
Nguồn: chạy repo gốc `pytest src/logrca/tests -q --import-mode=importlib -p no:cacheprovider`, 35 passed; 20 hàm test tĩnh. LogRCA-submission có lỗi do thiếu artefact và fixture; chi tiết `revision/A8_submission_failures.md`, commit `9f35a5d1`.

Đoạn dán: “Bộ kiểm thử sản phẩm trong repo nghiên cứu đạt 35/35 lượt kiểm thử ở lần chạy được ghi nhận. Bộ nộp độc lập đạt 25 lượt và còn 10 lỗi khi chạy toàn bộ; kiểm tra từng node cho thấy một số lỗi liên quan artefact split/ledger không có trong bộ nộp và fixture/API chưa sẵn sàng. Vì vậy số 35/35 chỉ mô tả repo nghiên cứu; không khẳng định bộ nộp đã đạt toàn bộ kiểm thử.”
