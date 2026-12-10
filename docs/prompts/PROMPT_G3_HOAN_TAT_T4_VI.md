# Prompt G3 – Hoàn tất T4: chế độ thăm dò, sửa hiển thị z, chốt Qwen, cập nhật đề án

## Bối cảnh
- Repo: `C:\Users\12050\OneDrive\Desktop\LogRCA`. Giữ FREEZE v1 và quyết định phát hành của G2: T4a-ML **không** được phát hành chính thức. Không đổi PREREG_PROMPT_G2.
- Số liệu G2 với gốc P1:
  - Accuracy bắt buộc (trả lời mọi ca):
    - LR: 74,37% [70,52; 78,13] theo loại lỗi, 82,82% [78,29; 87,36] theo hệ thống.
    - RF: 73,59% và 80,23%.
  - Accuracy chọn lọc: 96–100%, nhưng coverage chỉ 8–18%.
- Nhận định cần kiểm tra và ghi vào báo cáo: coverage thấp chủ yếu do **ngưỡng fit quá chặt**, chưa phải do mô hình yếu.
  - Inner GroupKFold theo (hệ thống × mã lỗi) khó hơn phép chia ngoài, nên accuracy OOF bên trong thấp, kéo ngưỡng lên cao.
  - Dấu hiệu: trên val, accuracy chọn lọc gần 100%, cao hơn nhiều so với mục tiêu 70%.
  - Đây là quan sát **sau khi** đã thấy kết quả. Chỉ được ghi là hạn chế phương pháp và hướng phát triển, **không** dùng để đổi quyết định phát hành.

## Việc 1 – Kiểm chứng nhận định về ngưỡng (chỉ phân tích, không đổi quyết định)
- Với LR và RF (gốc P1, hai trục): báo accuracy OOF bên trong khi coverage 100%, và ngưỡng γ được chọn ở từng lượt fold–seed.
- So với accuracy bắt buộc trên val.
- Vẽ đường accuracy theo coverage trên val. Đánh dấu điểm γ đã chọn và vạch 0,70.
- Ghi kết luận vào `G3_THRESHOLD_NOTE.md`.

## Việc 2 – Chế độ "Gợi ý họ lỗi (thăm dò)" trong Workbench
- Mặc định **tắt**. Bật bằng công tắc "So sánh / thăm dò", giống cách P3-Dense được hiện.
- Khi bật, thẻ T4 hiện thêm:
  - Họ lỗi có xác suất cao nhất của T4a-LR.
  - Xác suất đã hiệu chỉnh.
  - Nhãn cố định: "Thăm dò – chưa đạt quy tắc phát hành (coverage < 30%). Độ chính xác đo khi trả lời mọi ca: ~74% (giữ riêng loại lỗi), ~83% (giữ riêng hệ thống), development – kiểm định chéo."
  - Nếu ca nằm trên ngưỡng G2 (thuộc nhóm "chắc chắn"), ghi thêm "Trên ngưỡng tin cậy" và hiện các bước kiểm tra theo họ lỗi đó từ playbook, kèm nhãn rủi ro.
- **Hành động đề xuất chính vẫn là playbook chung.** Chế độ thăm dò chỉ thêm thông tin, không thay hành động chính.
- Thêm test:
  - Công tắc tắt thì không có họ lỗi nào được hiện.
  - Nhãn "Thăm dò" luôn đi kèm khi họ lỗi được hiện.

## Việc 3 – Sửa hiển thị z-score
- Ảnh `wb_recommend.png` đang hiện các giá trị như `robust z = 2.16e+13` do mức nền gần như không đổi (MAD ≈ 0). Hội đồng sẽ hỏi chỗ này.
- Hiển thị theo đúng trần đã dùng khi dựng đặc trưng (z = 30):
  - z ≤ 30: 1 chữ số thập phân.
  - z > 30: "> 30 (mức nền gần như không đổi)".
  - Tooltip giải thích: mức nền phẳng nên mọi thay đổi nhỏ cũng có z rất lớn.
- Bỏ chữ "Rủi ro: Thấp" bị lặp khi đã có chip rủi ro.
- Chụp lại `wb_recommend.png`. Chụp thêm `wb_recommend_explore.png` khi bật chế độ thăm dò.

## Việc 4 – Chốt phần đánh giá Qwen (không để phụ thuộc RAM)
- Runtime đã tự dừng vì thiếu RAM, mới chạy 46/735 ca.
- Ghi `PREREG_QWEN_SAMPLE.md` **trước khi** đọc thêm kết quả:
  - Mẫu phân tầng cố định 150 ca, gồm 46 ca đã chạy và 104 ca chọn bằng hash ID với seed 1305, phân tầng theo hệ thống × RE × trạng thái T2 (trả lời / từ chối).
  - Chỉ số: tỷ lệ vi phạm kèm CI Wilson 95%, tỷ lệ lỗi sinh/phân tích JSON, thời gian trung bình.
- Giảm RAM nếu cần: ngữ cảnh nhỏ hơn, bản lượng tử hóa nhỏ hơn, chạy tuần tự, giải phóng bộ nhớ giữa các ca. Ghi lại cấu hình.
- Tiến trình 735 ca có thể chạy tiếp nếu máy cho phép. Đề án báo số của mẫu 150 ca và ghi rõ đó là mẫu.

## Việc 5 – Cập nhật đề án (v4, giữ v3)
- Mục T4 (Chương 3 và 4.9.6) viết theo mạch:
  1. Luật cũ thất bại vì kênh: bộ nhớ chạm trần z ở 474/735 ca, ánh xạ dạng substring, kênh mạng là proxy gộp.
  2. Học có giám sát học được: accuracy bắt buộc 74–83%; khi chắc chắn thì 96–100%.
  3. Quy tắc đã đăng ký yêu cầu coverage ≥ 30%. Coverage chỉ 8–18%, nên không phát hành.
  4. Phân tích sau (Việc 1): ngưỡng fit bằng inner CV quá chặt. Ghi là hạn chế, kèm hướng phát triển (sơ đồ inner CV khớp với phép chia ngoài, đăng ký trước).
  5. Workbench: playbook chung là chính; gợi ý họ lỗi ở chế độ thăm dò, có nhãn.
- Thêm bảng rule / LR / RF (gốc P1, hai trục, có cả accuracy bắt buộc) và hình accuracy theo coverage ở Việc 1.
- Cập nhật tỷ lệ vi phạm Qwen theo mẫu 150 ca. Nếu chưa xong thì để `@PENDING`.
- Thay Hình 4.12 bằng ảnh mới. Dùng ảnh thăm dò nếu phù hợp.
- Rà lại Kết luận (Hạn chế, Hướng phát triển) cho khớp.

## Việc 6 – Kiểm thử và báo cáo
- Toàn bộ test phải đạt. Trước đó là 89 test; báo số lượng mới.
- Báo cáo gồm:
  - `G3_THRESHOLD_NOTE.md`.
  - Kết quả Qwen hoặc tiến độ.
  - Ảnh mới.
  - Đường dẫn đề án v4.
