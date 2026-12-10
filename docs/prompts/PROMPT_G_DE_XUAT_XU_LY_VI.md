# Prompt G – Đề xuất xử lý sau chẩn đoán (T4)

## Bối cảnh
- Repo: `C:\Users\12050\OneDrive\Desktop\LogRCA`. Sản phẩm đóng băng: FREEZE v1.
- Tên nhiệm vụ hiển thị:
  - T0 – vai trò dịch vụ.
  - T1 – phát hiện lỗi.
  - T2 – nguyên nhân gốc.
  - TP – lan truyền ảnh hưởng.
  - T3 – giải thích bằng LLM, đang ở mức thăm dò.
- Hiện hệ thống trả lời "lỗi ở đâu" và "lan tới đâu", nhưng **chưa trả lời "nên làm gì"**.
- T2 trả về dịch vụ gốc, **không trả về loại lỗi** (CPU, bộ nhớ, mạng…).
- RCAEval có nhãn loại lỗi cho từng ca, nên có thể kiểm định một bước suy ra loại lỗi.

## Mục tiêu
Thêm nhiệm vụ **T4 – Đề xuất xử lý**. Nhiệm vụ này phải:
- Xác định được, kiểm định được và giải thích được.
- **Chỉ đề xuất, không tự thực thi.** Con người duyệt mọi hành động.
- **LLM chỉ diễn đạt lại.** LLM không được tự nghĩ ra hành động ngoài danh mục.

## Ràng buộc
- Không sửa FREEZE v1, checkpoint, splits, labels hay dữ liệu gốc. Không commit `.secrets/`.
- Trước khi chạy đánh giá: ghi `PREREG_PROMPT_G.md` (luật ánh xạ, danh mục hành động, chỉ số, ngưỡng) kèm SHA-256 rồi commit.
- Luật suy loại lỗi được viết **trước** khi xem kết quả. Chỉ được chỉnh một lần trên phần fit, chấm trên val, cùng fold với FREEZE v1.
- Mọi số liệu ghi "development – kiểm định chéo".

## Bước 1 – Suy ra loại lỗi từ bằng chứng (T4a)
- Tại dịch vụ gốc do T2 dự đoán, lấy z-score của từng nhóm chỉ số: CPU, bộ nhớ, đĩa, độ trễ, mất gói / lỗi kết nối, tỷ lệ lỗi ứng dụng, mẫu log lỗi.
- Luật đơn giản: nhóm chỉ số lệch nhiều nhất → họ loại lỗi (tài nguyên CPU, bộ nhớ, đĩa, mạng–độ trễ, mạng–mất gói, mã/ứng dụng). Có thể thêm một mô hình nhỏ (LR/RF) trên vector z-score nhóm làm ứng viên thứ hai, chọn theo quy tắc đăng ký trước.
- Ánh xạ nhãn loại lỗi thật của RCAEval vào các họ trên. Bảng ánh xạ đặt trong PREREG.
- Đánh giá trên hai trục kiểm định chéo:
  - Accuracy họ loại lỗi, (a) khi dùng gốc thật và (b) khi dùng gốc do T2 dự đoán.
  - Ma trận nhầm lẫn.
  - Hiệu chỉnh và ngưỡng từ chối để đạt ≥ 0,70 trên ca được trả lời. Báo coverage.
- Nếu một họ lỗi không đạt, ví dụ lỗi mã RE3, thì với họ đó T4a từ chối và chỉ đưa hướng điều tra chung.

## Bước 2 – Danh mục hành động (playbook)
- Tạo `configs/playbook_vi.yaml`. Mỗi họ lỗi có:
  - Bước kiểm tra xác nhận: chỉ số hoặc log cần xem.
  - Hành động khắc phục tạm thời. Ví dụ với CPU: tăng tài nguyên hoặc scale ra, giới hạn tải; với mạng: kiểm tra chính sách mạng, độ trễ giữa dịch vụ.
  - Hành động khắc phục gốc.
  - Mức rủi ro của từng hành động.
  - Lưu ý an toàn.
- Hành động viết ở mức chung, không chứa lệnh chạy trực tiếp trên hệ thống thật. Ghi nguồn tham khảo cho từng mục (tài liệu Kubernetes, SRE…) trong file.
- Một mục riêng "Khi hệ thống từ chối": các bước điều tra, như xem top-3 ứng viên của T2, thu thêm trace, mở rộng cửa sổ thời gian.

## Bước 3 – Ghép đề xuất (T4b)
Đầu vào: dịch vụ gốc và độ tin cậy (T2), họ lỗi và độ tin cậy (T4a), vai trò dịch vụ (T0), dịch vụ sẽ bị ảnh hưởng (TP), đường gọi.

Đầu ra có cấu trúc (JSON), mỗi phần ghi rõ dựa trên bằng chứng nào:
1. **Kết luận:** "Nghi lỗi [họ lỗi] tại [dịch vụ], tin cậy x%."
2. **Bằng chứng:** 2–3 chỉ số lệch nhất (z-score), log lỗi tiêu biểu, vị trí trên đồ thị.
3. **Kiểm tra trước khi xử lý:** lấy từ playbook.
4. **Hành động đề xuất:** xếp theo rủi ro tăng dần, lấy từ playbook.
5. **Ưu tiên theo dõi:** các dịch vụ TP dự báo sẽ bị ảnh hưởng, kèm horizon.
6. **Mức chắc chắn:** cao, trung bình hoặc từ chối, theo ngưỡng của T2 và T4a.

Quy tắc theo mức tin cậy:
- T2 từ chối → chỉ đưa hướng điều tra.
- T2 trả lời nhưng T4a từ chối → đưa hành động chung cho dịch vụ gốc ("kiểm tra dịch vụ X") cộng các bước xác nhận; không đưa hành động theo họ lỗi.

## Bước 4 – LLM diễn đạt (T3, có ràng buộc)
- LLM, dùng Qwen local đang có trong Workbench, **chỉ nhận JSON ở Bước 3** và viết lại thành đoạn văn dễ đọc.
- Prompt hệ thống cấm thêm hành động, dịch vụ hay con số không có trong JSON.
- Bộ kiểm tra sau sinh:
  - Mọi tên dịch vụ, con số và hành động trong câu trả lời phải có trong JSON.
  - Vi phạm thì dùng bản mẫu cố định (chế độ "Off · fixed templates").
- Đo tỷ lệ vi phạm trên toàn bộ ca development và báo lại.

## Bước 5 – Giao diện Workbench
- Thêm thẻ **"Đề xuất xử lý"** trong panel C · ANALYSIS, gồm đủ 6 phần ở Bước 3.
- Mỗi hành động có nhãn mức rủi ro và nút "Đã kiểm tra / Bỏ qua". Nút chỉ ghi nhận vào báo cáo, không thực thi gì.
- Mục 10 "Báo cáo": xuất báo cáo sự cố (Markdown/PDF) gồm chẩn đoán, bằng chứng, đề xuất và các bước người vận hành đã đánh dấu.
- Dòng ghi chú cố định: "Đề xuất mang tính hỗ trợ, cần người vận hành xác nhận trước khi thực hiện."

## Bước 6 – Kiểm thử và báo cáo
- Test:
  - T4b luôn chỉ lấy hành động có trong playbook.
  - Ca T2 từ chối thì không có hành động theo họ lỗi.
  - Bộ kiểm tra LLM bắt được tên dịch vụ hoặc con số bịa ra.
  - Chạy toàn bộ test và báo số lượng.
- Viết `G_SUMMARY.md` gồm:
  - Accuracy và coverage của T4a trên hai trục, với gốc thật và gốc dự đoán.
  - Ma trận nhầm lẫn.
  - Các họ lỗi bị từ chối.
  - Tỷ lệ vi phạm của LLM.
  - Thời gian CPU.
  - Hai ví dụ đầu ra đầy đủ: một ca trả lời và một ca từ chối.
- Ảnh chụp: `docs/screenshots/wb_recommend.png`, `wb_recommend_abstain.png`, `wb_report_export.png`.
