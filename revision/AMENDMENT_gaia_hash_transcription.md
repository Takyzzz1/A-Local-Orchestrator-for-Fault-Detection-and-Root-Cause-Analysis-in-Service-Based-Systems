# Amendment hậu nghiệm: chuỗi hash GAIA

Ngày lập: 2026-12-23. Đây là ghi chú hậu nghiệm, không thay đổi preregistration hay dữ liệu.

- Chuỗi được ghi trong preregistration: `f616e96d05f6425a0348e98c70cd4a6bbaa86afafb32e512dda3c3c365d9606` (63 ký tự; không phải SHA-256 hợp lệ).
- SHA-256 tính trực tiếp từ `runs/external-eval-v1/RESULTS_TEST_B.json`: `f616e96d05f6425a0348e98c70cd4a6bbaa86afafbf32e512dda3c3c365d9606` (64 ký tự).
- Phép chèn một ký tự `f` sau tiền tố `afafb` vào chuỗi đăng ký cho kết quả bằng chuỗi hiện tại (`True`).
- File nằm dưới đường dẫn bị `.gitignore` (`runs/`), không có lịch sử Git cho file.
- Giới hạn: không có bản gốc độc lập để so sánh byte, nên chưa thể chứng minh file không đổi.

**Kết luận:** lỗi chép hash là giải thích khả dĩ nhất; không chấm lại GAIA.
