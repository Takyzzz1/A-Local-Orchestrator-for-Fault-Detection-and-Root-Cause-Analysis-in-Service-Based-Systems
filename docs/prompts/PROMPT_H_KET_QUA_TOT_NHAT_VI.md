# Prompt H – Bỏ khung "cổng bắt buộc", trình bày kết quả tốt nhất hiện đạt (chạy sau G3)

> G3 đã xong: có đề án v4, công tắc thăm dò T4a (mặc định tắt), hiển thị z > 30, và mẫu Qwen 150 ID đã khóa. Prompt này sửa tiếp trên kết quả đó. Kết quả phân tích ngưỡng trong `G3_THRESHOLD_NOTE.md` được viết thành một phát hiện về phương pháp, không phải "cổng".

## Mục tiêu
Đề án và Workbench hiện nhiều chỗ viết theo kiểu "cổng / quy tắc phát hành / đạt – không đạt": cổng nghiên cứu, coverage ≥ 85% cho TP, ≥ 30% cho T4a, ≥ 10 điểm cho T0… Cách viết này khiến người đọc thấy hệ thống "trượt" ở nhiều chỗ.

Đổi sang cách trình bày: **với mỗi nhiệm vụ, đây là kết quả tốt nhất hiện đạt được, bằng phương pháp nào, và đánh đổi ra sao.**

## Ràng buộc (giữ nguyên)
- Không sửa FREEZE v1, checkpoint, splits, labels hay dữ liệu gốc. Không commit `.secrets/`.
- **Không xóa** các file PREREG, SUMMARY hay lịch sử thí nghiệm trong `experiments/`. Chỉ đổi cách trình bày trong đề án và giao diện.
- **Không đổi con số nào.** Mọi số liệu vẫn lấy từ file kết quả, ghi "development – kiểm định chéo", và có trong NUMBERS_CHECK.md.
- Không viết sai sự thật: không gọi là "kiểm tra độc lập". Không nói truyền tin GATv2 đã được chứng minh có giá trị riêng. Kết quả đối chứng bỏ cạnh vẫn được ghi, nhưng là **một phát hiện**, không phải "cổng không đạt".

## Việc 1 – Đề án (v5, giữ v4)
1. **Mục 3.7 (đánh giá):**
   - Đổi "Cổng chấp nhận" thành **"Cách so sánh các phương pháp"**: so với mốc mạnh nhất, khoảng tin cậy ghép cặp, đối chứng bỏ/xáo cạnh, độ lệch giữa seed. Đây là **công cụ để hiểu kết quả**, không phải điều kiện đạt/trượt.
   - Đổi "Quy tắc chọn sản phẩm" thành **"Chọn phương pháp cho ứng dụng"**: với mỗi nhiệm vụ, chọn phương pháp có kết quả development tốt nhất; khi hai phương pháp gần nhau thì ưu tiên phương pháp ổn định hơn và dễ giải thích hơn.
   - Bỏ công thức PASS/cổng. Giữ công thức hiệu chỉnh nhiệt độ, ECE và ngưỡng từ chối, vì đây là **tính năng** của ứng dụng (biết từ chối khi không chắc), không phải cổng.
   - Mục tiêu 70%: viết là **"mục tiêu độ tin cậy của ứng dụng"**, đạt được nhờ hiệu chỉnh và từ chối.
2. **Bảng "Kết quả tốt nhất hiện đạt"** đặt ở đầu mục kết quả sản phẩm Chương 4, và lặp lại ngắn gọn trong Kết luận. Mỗi dòng: nhiệm vụ | phương pháp đang dùng | độ chính xác / độ phủ (hai trục) | phương án thay thế tốt nhất và đánh đổi.
   - T1, T2: P1 (giữ số hiện có).
   - TP: max_z, cho độ phủ cao nhất (78–80% đúng, 87–100% độ phủ). GATv2 cho độ chính xác cao nhất (87% đúng) nhưng trả lời khoảng một nửa. Trình bày như **hai điểm tốt nhất theo hai tiêu chí**.
   - T0: bộ luật, 100% đúng trên 58,43%. GATv2 kết hợp luật: 99,37% / 59,18%.
   - T4a: LR, **74,37% / 82,82% khi trả lời mọi ca** (gốc P1). Khi chỉ trả lời ca chắc chắn: 96–100% đúng trên 8–18% ca. Luật cũ: 27–37%.
3. **Thay toàn bộ cách nói "đạt/không đạt"** bằng câu mô tả kết quả và đánh đổi. Ví dụ:
   - "E2 không qua cổng coverage 85%" → "E2 trả lời được khoảng 70% số cặp, ít hơn max_z, nên ứng dụng dùng max_z để phủ được nhiều cặp hơn".
   - "Cổng nghiên cứu không đạt" → "Khi bỏ cạnh khỏi nguồn GATv2, P1 chỉ giảm 0,0027 / 0,0024. Phần lớn lợi ích đến từ đặc trưng random walk và việc kết hợp nhiều nguồn; giá trị riêng của bước truyền tin cần nghiên cứu thêm."
   - Bỏ các cột "Đạt ≥ 70%" và "Qua cổng" trong bảng. Thay bằng số liệu thật.
4. P2 vẫn ghi "không thực hiện được do dữ liệu các nhiệm vụ không khớp nhau", vì đây là lý do dữ liệu, không phải cổng.
5. Rà lại Tóm tắt, Abstract, Mở đầu, Kết luận, các hộp NOTE và chú thích hình/bảng cho thống nhất. Tìm các từ "cổng", "đạt", "không đạt", "qua cổng", "quy tắc phát hành", "gate", "PASS" và sửa từng chỗ.

## Việc 2 – Workbench
1. **T4 – Đề xuất xử lý:** bỏ công tắc thăm dò của G3. T4a-LR trở thành kết quả bình thường, luôn hiện:
   - Hiện họ lỗi khả năng cao nhất, kèm xác suất và nhãn độ chính xác đo được: "~74% (giữ riêng loại lỗi) / ~83% (giữ riêng hệ thống), development – kiểm định chéo".
   - Ca có xác suất trên ngưỡng G2: gắn nhãn **"Chắc chắn cao"** (96–100% trên các ca này), hiện các bước kiểm tra và hành động theo họ lỗi từ playbook.
   - Ca dưới ngưỡng: hiện họ lỗi là **"Khả năng cao nhất"**, kèm bước kiểm tra để xác nhận. Hành động chính vẫn là playbook chung.
   - Luôn giữ dòng: "Đề xuất mang tính hỗ trợ, cần người vận hành xác nhận trước khi thực hiện."
2. **TP:** max_z là kết quả chính. GATv2 hiện ở cột so sánh, kèm nhãn độ chính xác / độ phủ.
3. Xóa mọi chữ "chưa đạt quy tắc phát hành", "qua cổng", "gate", "thăm dò – chưa đạt" khỏi giao diện.
4. Hiển thị z-score đã sửa ở G3, giữ nguyên. Kiểm tra lại chữ "Rủi ro: …" có bị lặp với chip rủi ro không.
   5. Chụp lại `wb_recommend.png`, `wb_recommend_abstain.png`, và `wb_recommend_confident.png` (ca có nhãn "Chắc chắn cao").
6. Test:
   - Không còn các chuỗi "gate", "qua cổng", "quy tắc phát hành", "chưa đạt" trong phần chữ hiển thị.
   - Họ lỗi luôn có nhãn độ chính xác đi kèm.
   - Hành động theo họ lỗi chỉ hiện khi ca ở mức "Chắc chắn cao".

## Việc 3 – Qwen (tiếp tục mẫu 150 ID đã khóa)
- Không đổi mẫu. Chạy tiếp tới đủ 150 lượt.
- Báo riêng ba con số, mỗi số kèm CI Wilson 95%:
  - Tỷ lệ vi phạm trên các phản hồi hợp lệ.
  - Tỷ lệ lỗi runtime.
  - Tỷ lệ rơi về bản mẫu cố định.
- Ghi chú trong đề án: cả 150 ID đều là ca T2 trả lời, vì T2 từ chối rất ít (dưới 0,5%). Nhánh từ chối dùng bản mẫu cố định, không qua Qwen.

## Việc 4 – Kiểm thử và báo cáo
- Toàn bộ test phải đạt. Trước đó là 89 test; báo số lượng mới.
- Báo cáo:
  - Danh sách chỗ đã đổi cách nói trong đề án (trước → sau).
  - Bảng "Kết quả tốt nhất hiện đạt".
  - Ảnh mới.
  - Đường dẫn đề án v5.
  - Kết quả Qwen.
