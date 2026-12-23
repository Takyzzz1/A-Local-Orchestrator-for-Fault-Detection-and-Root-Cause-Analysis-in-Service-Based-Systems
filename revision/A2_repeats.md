# A2. Lặp seed và độ tin cậy
Nguồn luận văn: `docs/thesis_src/NUMBERS_CHECK.md` mục quanh dòng 912, `V24_NUMBER_AUDIT.md`; nguồn cấu hình/kết quả: FREEZE v1 `experiments/logrca-product-freeze-20261209/FREEZE.json` và bảng results tương ứng. Luận văn mô tả seed lặp và cross-validation; audit hiện tìm thấy các phép thử ba seed nhưng chưa xác nhận danh sách seed thống nhất cho mọi bảng. Không bịa ID seed.

Đoạn dán: “Các kết quả chính được tổng hợp qua ba seed theo giao thức đã dùng trong thí nghiệm phát triển; các phép so sánh giữ cùng fold. Khoảng tin cậy được bootstrap trên các fold sau khi tổng hợp theo seed, như ghi trong hồ sơ số liệu. Do không có đăng ký seed bổ sung và bộ đầu ra đầy đủ đã kiểm chứng trong phiên rà soát này, luận văn giữ nguyên kết quả ba seed và không tuyên bố đã mở rộng lên năm seed.”

Ghi chú: không tái tính mean±SD/CI nếu không xác định được đúng bảng và file seed gốc.
