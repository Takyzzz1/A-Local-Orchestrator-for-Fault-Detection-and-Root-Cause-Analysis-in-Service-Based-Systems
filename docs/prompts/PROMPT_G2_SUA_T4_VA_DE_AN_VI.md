# Prompt G2 – Thử lại T4a bằng học có giám sát, sửa thẻ T4 và các chỗ lệch trong đề án

## Bối cảnh
- Repo: `C:\Users\12050\OneDrive\Desktop\LogRCA`. Giữ FREEZE v1. Không sửa splits, labels, dữ liệu gốc. Không commit `.secrets/`.
- Kết quả Prompt G (`experiments/logrca-prompt-g-20261210/G_SUMMARY.md`): T4a dùng luật "nhóm chỉ số lệch nhất" không đạt.
  - Ngay cả khi dùng **gốc thật**, luật vẫn sai về hệ thống:
    - Lỗi CPU bị đoán là memory 633/882 lượt.
    - Không bao giờ đoán ra disk, connection, application (cột bằng 0).
    - Kênh network là proxy gộp.
    - Không có z-score log.
  - Vậy vấn đề nằm ở **luật và kênh đặc trưng**, chưa phải giới hạn của dữ liệu.
- Ứng viên học có giám sát đã được nêu trong Prompt G nhưng chưa chạy.
- Đừng để Qwen đang chạy (735 ca) bị gián đoạn. Các việc dưới đây không được dừng tiến trình đó.

## Phần 1 – Chẩn đoán kênh đặc trưng (làm trước, báo lại)
1. Với từng hệ thống (OB, SS, TT) và từng nguồn (RE1, RE2, RE3): liệt kê các metric có sẵn tại dịch vụ gốc, và ánh xạ sang nhóm (CPU, bộ nhớ, đĩa, mạng–độ trễ, mạng–mất gói/kết nối, ứng dụng).
2. Vì sao cột disk, connection, application luôn bằng 0? Thiếu metric, lỗi ánh xạ tên, hay chuẩn hóa sai?
3. Vì sao memory bị chọn quá nhiều? Ví dụ: memory tăng đơn điệu nên z-score luôn lớn, hoặc thang đo khác.
4. Log: có thể tính tần suất mẫu log lỗi (template) theo dịch vụ trong cửa sổ không?
5. Nếu tìm thấy lỗi ánh xạ thì sửa, rồi ghi rõ "sửa lỗi hiện thực, không đổi luật".

## Phần 2 – Ứng viên học có giám sát T4a-ML (đăng ký trước)
- Ghi `PREREG_PROMPT_G2.md` kèm SHA-256 và commit **trước khi chấm**.
- Đặc trưng tại dịch vụ gốc:
  - Toàn bộ vector z-score theo từng metric, gồm z lớn nhất, trung bình và độ dốc trong cửa sổ.
  - Thời điểm bắt đầu lệch của từng metric.
  - Tần suất template log lỗi, nếu có.
  - Tóm tắt các dịch vụ hàng xóm (lệch trung bình của downstream/upstream), vì lỗi độ trễ/mất gói thường hiện ở bên gọi.
- Mô hình: LR, RF, có thể thêm LightGBM nếu đã cài. Chuẩn hóa trong từng fold.
- Đánh giá đúng fold và seed của FREEZE v1, trên hai trục, với gốc thật và gốc P1:
  - Accuracy bắt buộc.
  - Accuracy và coverage sau khi hiệu chỉnh nhiệt độ và đặt ngưỡng ≥ 0,70 (fit trên phần fit, chấm trên val).
  - Ma trận nhầm lẫn.
- Quy tắc chọn (chốt trước): T4a-ML được phát hành khi, với **gốc P1**, accuracy trên phần trả lời ≥ 0,70 trên cả hai trục **và** coverage ≥ 0,30 trên cả hai trục.
  - Nếu chỉ một số họ lỗi đạt (accuracy theo họ ≥ 0,70 và có lượt trả lời), chỉ mở đề xuất theo họ cho các họ đó. Các họ còn lại giữ hướng điều tra chung.
  - Nếu không đạt, giữ nguyên Workbench hiện tại. Không đổi quy tắc sau khi đã thấy kết quả.

## Phần 3 – Sửa thẻ "Đề xuất xử lý" trong Workbench
Các lỗi thấy trong `docs/screenshots/wb_recommend.png`:
1. **"tin cậy 100%"** trông không thật.
   - Kiểm tra lại giá trị đã hiệu chỉnh.
   - Hiển thị tối đa 1 chữ số thập phân.
   - Nếu ≥ 99,5% thì ghi "> 99%".
   - Ghi rõ đây là độ tin cậy của T2, không phải của đề xuất.
2. **Tên dịch vụ ẩn danh** (svc-002…). Nếu fixture có tên thật (cartservice, redis…) thì hiện tên thật. Nếu dữ liệu buộc phải ẩn danh, ghi chú lý do.
3. **Phần "Bằng chứng" chỉ có đường gọi.** Thêm 2–3 metric lệch nhất tại gốc (tên metric, z-score, thời điểm bắt đầu lệch) và log lỗi tiêu biểu nếu có.
4. **Lỗi logic:** T2 đã trả lời mà vẫn hiện bước "[playbook/abstain]". Bước dành cho trường hợp từ chối chỉ được hiện khi T2 từ chối. Thêm test cho trường hợp này.
5. **"Hành động đề xuất: Chuyển sang các bước kiểm tra ở trên"** quá yếu. Khi T4a từ chối, ghi hành động chung có ý nghĩa cho dịch vụ gốc, lấy từ playbook mục "chung". Ví dụ:
   - So sánh với lần triển khai gần nhất.
   - Kiểm tra tài nguyên, kết nối và log lỗi của dịch vụ.
   - Cân nhắc cô lập hoặc chuyển tải nếu ảnh hưởng lan rộng.
   Mỗi hành động có nhãn rủi ro.
6. **"Ưu tiên theo dõi"** đang liệt kê 21 dòng dịch vụ × horizon.
   - Gom theo dịch vụ.
   - Chỉ hiện top 5 theo độ tin cậy của TP, kèm horizon sớm nhất và độ tin cậy.
   - Phần còn lại cho vào mục "xem thêm" có thể mở ra.
7. **Ví dụ "T2 từ chối"** hiện được tạo bằng cách xóa đặc trưng trong fixture, nên là ca giả. Chọn một **ca development mà T2 từ chối thật** (không qua ngưỡng) và chụp lại ảnh `wb_recommend_abstain.png`.
8. Thẻ dùng đúng style của Workbench (card, chip, màu), không để chữ trần trên nền.

## Phần 4 – Sửa các chỗ lệch trong đề án v2
Sửa trong `docs/thesis_src/`, build lại thành `De_an_thac_si_LogRCA_v3.docx` và PDF. Giữ nguyên bản v2.
1. **Hình 3.2** (chuỗi công cụ, `pipeline_vi.png`) vẫn dùng tên GNN0, GNN1, GNN2, GNN-P, GNN3. Vẽ lại bằng tên T0, T1, T2, TP, T3, T4, đúng phương pháp ở Bảng 3.1. Rà toàn bộ hình khác xem còn tên cũ không.
2. **Mục 4.9 (kết quả ứng dụng)** đang mô tả trang `/v3/frozen.html` và dùng ảnh của trang đó.
   - Nếu Prompt D3 (nối pipeline vào Workbench) đã xong: thay bằng ảnh Workbench (`wb_*.png`) và mô tả luồng nhập → DKG → kết quả → đề xuất.
   - Nếu chưa: ghi `@PENDING` và báo lại.
3. **Hình 4.12** (thẻ T4) dài và hẹp, khó đọc. Chụp lại sau Phần 3, cắt gọn và đặt rộng khoảng 15 cm.
4. **Mục T4:** cập nhật theo kết quả Phần 2, dù đạt hay không. Viết theo mạch:
   - Luật thất bại vì sao (ma trận nhầm lẫn khi dùng gốc thật).
   - Đã thử gì tiếp theo.
   - Quyết định ra sao.
   - Workbench làm gì khi chưa chắc.
5. **Tỷ lệ vi phạm Qwen:** khi QWEN_STATUS báo đủ 735 ca, điền số vào mục 4.9.6 và Bảng tóm tắt. Nếu lúc build chưa xong thì để `@PENDING`.
6. Ghi chú trong báo cáo: chưa kiểm tra trong Word desktop. Học viên sẽ mở bằng Word để kiểm tra công thức và cập nhật mục lục bằng F9.

## Phần 5 – Kiểm thử và báo cáo
- Toàn bộ test phải đạt. Trước đó là 87 test; báo số lượng mới.
- Viết `G2_SUMMARY.md` gồm:
  - Chẩn đoán kênh đặc trưng.
  - Bảng T4a-ML và luật cũ trên hai trục, gốc thật và gốc P1, kèm CI.
  - Ma trận nhầm lẫn.
  - Quyết định phát hành.
- Ảnh mới: `wb_recommend.png`, `wb_recommend_abstain.png` (ca từ chối thật).
- Danh sách thay đổi trong đề án v3.
