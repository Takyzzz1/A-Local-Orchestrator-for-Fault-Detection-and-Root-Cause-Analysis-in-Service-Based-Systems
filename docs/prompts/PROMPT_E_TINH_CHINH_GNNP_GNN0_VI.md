# Prompt E – Áp dụng theo mức tin cậy và tinh chỉnh GNN-P, GNN0

## Bối cảnh
- Repo: `C:\Users\12050\OneDrive\Desktop\LogRCA`.
- Bản đóng băng hiện tại là FREEZE v1 (`experiments/logrca-product-freeze-20261209/`). Bảng sản phẩm (accuracy / coverage, development – kiểm định chéo):

| Nhiệm vụ | Phương pháp | Giữ riêng loại lỗi | Giữ riêng hệ thống | Đánh giá |
|---|---|---|---|---|
| GNN1 phát hiện lỗi | P1 | 79,78% / 99,83% | 85,88% / 100% | Đạt – giữ nguyên |
| GNN2 nguyên nhân gốc | P1 | 86,30% / 99,83% | 88,31% / 99,55% | Đạt – giữ nguyên |
| GNN-P ảnh hưởng | max_z sớm (không phải GNN) | 77,90% / 100% | 79,93% / 86,73% | Yếu – cần tinh chỉnh |
| GNN0 vai trò | Resolver luật | — | 100% / 58,43% | Yếu – cần tinh chỉnh |

- Lý do GNN-P yếu:
  - Fold giữ riêng Sock Shop abstain toàn bộ.
  - Accuracy khi fit chỉ 74,54%, sát ngưỡng 70%.
  - Temperature theo hệ thống dao động 0,63–54,6.
  - Phương pháp chính là baseline thống kê, không phải GNN.
- Lý do GNN0 yếu:
  - Coverage chỉ 58%.
  - Nhánh học máy có macro-F1 0,33.
  - Chỉ có 89 ca có nhãn.
- RCAEval không có tập kiểm tra độc lập: mọi kết quả là "development – kiểm định chéo".

## Ràng buộc
- **KHÔNG sửa GNN1 và GNN2.** Giữ nguyên checkpoint, ngưỡng và temperature của FREEZE v1.
- Không sửa splits, labels, dữ liệu gốc, checkpoint A4 hay FREEZE v1. Không commit `.secrets/`.
- Dùng đúng các fold đã có (3 fold hệ thống, 11 fold loại lỗi) và seed 1305–1307.
- Ngưỡng và temperature chỉ được fit trên phần fit, chấm trên phần val (nested).
- Trước khi chạy: ghi `PREREG_PROMPT_E.md`, gồm ứng viên, chỉ số, quy tắc chọn và SHA-256, rồi commit. Không đổi quy tắc sau khi đã thấy kết quả.
- Báo cáo mọi ứng viên, kể cả ứng viên thua.

## Phần 1 – GNN-P (dự báo ảnh hưởng)
Ý tưởng chính: ảnh hưởng lan từ gốc lỗi theo đồ thị gọi, nên dự báo ảnh hưởng **dựa vào gốc do GNN2 dự đoán**. Đây cũng là nhiệm vụ mà cấu trúc đồ thị đáng lẽ có giá trị nhất.

Ứng viên:
1. **E1 – Đặc trưng có điều kiện theo gốc.** Với mỗi cặp dịch vụ–horizon, thêm:
   - PPR từ gốc dự đoán của GNN2 (dùng OOF, không dùng nhãn gốc thật).
   - Số bước từ gốc trên DKG, theo cả hai hướng.
   - Cờ "nằm ở downstream của gốc".
   - Độ trễ thời gian giữa bất thường của gốc và của dịch vụ.
   - max_z hiện tại.
   Mô hình: LR hoặc RF nhỏ, cộng thêm GATv2 FULL dùng cùng đặc trưng.
2. **E2 – P1 cho GNN-P.** Fusion logit chuẩn hóa của max_z, E1-RF và E1-GATv2, trọng số học trên OOF giống GNN2.
3. **E3 – Hiệu chỉnh ổn định.**
   - Giới hạn temperature trong khoảng [0,5; 3].
   - Thử thêm bộ hiệu chỉnh gộp (không theo hệ thống) so với bộ hiệu chỉnh theo từng hệ thống.
   - Báo riêng lý do Sock Shop abstain hết: thiếu cạnh, thiếu nhãn hay do ngưỡng?
4. **Đối chứng bắt buộc** cho ứng viên tốt nhất:
   - Bỏ cạnh.
   - Xáo trộn cạnh.
   - Thay gốc dự đoán bằng gốc ngẫu nhiên. Nếu kết quả không giảm thì đặc trưng theo gốc không có giá trị thật.

Quy tắc thay thế max_z (chốt trước): ứng viên chỉ được thay max_z khi đạt đủ cả bốn điều kiện:
- Accuracy ≥ 0,70 trên **cả hai trục**.
- Coverage ≥ 0,85 trên cả hai trục.
- Không có fold hệ thống nào coverage bằng 0.
- Accuracy trung bình hai trục không thấp hơn max_z quá 0,01 **hoặc** coverage tăng ≥ 0,05.

Nếu không ứng viên nào đạt, giữ max_z và ghi rõ trong báo cáo.

## Phần 2 – GNN0 (vai trò dịch vụ)
Ứng viên:
1. **R1 – Đặc trưng cấu trúc.** Bậc vào/ra trên trace, tỷ lệ gọi, vị trí trong đồ thị (entry, leaf, hub), RWPE, token tên dịch vụ và đặc trưng telemetry theo loại tài nguyên. Mô hình: LR, RF, GATv2 nhỏ.
2. **R2 – Kết hợp luật và học máy.**
   - Luật trả lời trước.
   - Ca luật không trả lời thì dùng học máy, kèm xác suất đã hiệu chỉnh.
   - Chỉ trả lời khi accuracy trên fit ≥ 0,85. Ngưỡng cao hơn các tác vụ khác vì nhãn vai trò ít.
- Đánh giá theo fold hệ thống (leave-one-system-out) với 89 ca. Báo khoảng tin cậy bootstrap, vì cỡ mẫu nhỏ.
- Quy tắc thay thế (chốt trước): R2 chỉ thay luật khi đạt đủ ba điều kiện:
  - Accuracy ≥ 0,85.
  - Coverage tăng ≥ 0,10 so với 58,43%.
  - Không fold nào accuracy < 0,70.

Nếu không đạt, giữ luật. Phần học máy chỉ hiện "Gợi ý" trên giao diện.

## Phần 3 – Đóng băng v2
- Nếu có ứng viên thắng:
  - Refit trên toàn bộ development.
  - Nạp lại checkpoint và đối chiếu logit trên 3 ca.
  - Ghi `FREEZE_v2.json` với SHA-256. GNN1 và GNN2 trỏ về đúng checkpoint của v1.
- Giữ nguyên FREEZE v1.
- Giao diện Workbench (Prompt D3) đọc file FREEZE đang được chọn, nên đổi sang v2 không cần sửa giao diện.

## Phần 4 – Kiểm thử và báo cáo
- Test: GNN1 và GNN2 cho logit giống hệt v1 trên 3 ca dev.
- Test: FREEZE_v2 khớp hash.
- Chạy toàn bộ test và báo số lượng.
- Viết `E_SUMMARY.md`:
  - Bảng mọi ứng viên trên hai trục: accuracy, coverage, CI, SD giữa seed.
  - Kết quả các đối chứng.
  - Quyết định thay hay giữ, kèm lý do theo quy tắc đã chốt.
  - Bảng sản phẩm cuối cùng theo đúng mẫu bảng ở trên.
- Thời gian CPU của từng tác vụ.
