# Prompt J – Chèn bộ hình ba khung vào đề án (v6)

## Bối cảnh
- Mã nguồn đề án: `docs/thesis_src/`, bản mới nhất là v5.
- Đã có 4 hình mới kiểu ba khung A/B/C, 300 dpi, tỷ lệ khoảng 12 × 5 inch, nền trắng:
  - `docs/thesis_src/img/fig_kientruc_3khung.png`
  - `docs/thesis_src/img/fig_randomwalk_3khung.png`
  - `docs/thesis_src/img/fig_ketHop_hieuChinh_3khung.png`
  - `docs/thesis_src/img/fig_giaothuc_danhgia_3khung.png`
- Script vẽ lại các hình nằm ở `docs/thesis_src/figs_3panel/` (`sty.py`, `fig1.py`…`fig4.py`). Chạy từ thư mục đó, cần matplotlib và font Inter.
- Mọi con số trong hình lấy từ đề án v5: Bảng 4.4, 4.6, 4.8, 4.12, 4.13; Hình 3.10; mục 3.4.5. Đồ thị RWPE được tính trực tiếp trên đồ thị ví dụ 8 dịch vụ.

## Việc cần làm
1. Đặt các hình vào đúng vị trí bằng `@IMG <file> | 16 | <chú thích>`. Mỗi hình rộng 16 cm, tức hết khổ chữ.
   - **Hình 3.1 (kiến trúc tổng quát)** → thay bằng `fig_kientruc_3khung.png`.
     - Chú thích: "Kiến trúc LogRCA: (A) dựng đồ thị tri thức động có thời điểm cắt, (B) đặc trưng đồ thị và hai mô hình gốc, (C) kết hợp logit P1, hiệu chỉnh và quyết định trả lời/từ chối."
   - **Mục 3.4 (random walk đủ sâu)** → thêm `fig_randomwalk_3khung.png` ngay sau đoạn mở đầu mục.
     - Chú thích: "(A) Walk cũ dừng ở nút cụt so với walk mới hai chiều có khởi động lại, (B) PPR theo ứng viên xuất phát từ Redis, (C) RWPE phân biệt vị trí nút."
     - Nếu các hình nhỏ cũ (walk trước/sau, PPR từ Redis, RWPE) lặp lại đúng nội dung này thì bỏ chúng và đánh số lại các hình phía sau. Giữ nguyên câu dẫn trong văn bản, chỉ sửa số hình.
   - **Mục 3.6 (kết hợp logit) và 3.7 (hiệu chỉnh)** → thay hình P1 tính tay (Hình 3.10) bằng `fig_ketHop_hieuChinh_3khung.png`.
     - Chú thích: "(A) P1 tính tay tại Redis, (B) bốn cách kết hợp P0–P3 và G1–G3 với Hit@1 tìm gốc, (C) hiệu chỉnh nhiệt độ và ngưỡng từ chối trên 100 cặp dự báo ảnh hưởng."
   - **Hình 4.1 (hai trục kiểm định chéo)** → thay bằng `fig_giaothuc_danhgia_3khung.png`.
     - Chú thích: "Giao thức đánh giá: (A) hai trục kiểm định chéo, (B) học trên fit và chấm trên val trong mỗi fold, (C) kiểm toán phát hiện “holdout” trùng 735/735 ca."
2. Văn bản phải nhắc tới từng khung (A), (B), (C) ít nhất một lần. Ví dụ: "Hình 3.1(B) cho thấy một lớp GATv2 tại nút i…".
3. Cập nhật danh mục hình. Đánh số lại liên tục. Kiểm tra không còn câu nào trỏ tới số hình cũ.
4. Build lại thành `Claude outputs/De_an_thac_si_LogRCA_v6.docx` và PDF. Giữ nguyên v5.
5. Xuất PDF, mở 4 trang có hình mới, xác nhận hình không bị mờ và không tràn lề. Lưu ảnh kiểm tra vào `docs/thesis_src/check/`.
6. Báo lại:
   - Danh sách hình đã thay hoặc bỏ.
   - Số hình mới.
   - Số trang v6.
