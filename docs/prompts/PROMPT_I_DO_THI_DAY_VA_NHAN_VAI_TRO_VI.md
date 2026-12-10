# Prompt I – Làm dày đồ thị, thêm nhãn vai trò, thử một tập kiểm tra mới

## Bối cảnh
- Repo: `C:\Users\12050\OneDrive\Desktop\LogRCA`. Sản phẩm: FREEZE v1. **Không sửa FREEZE v1, splits, labels gốc, dữ liệu gốc.** Không commit `.secrets/`.
- Các việc đang treo:
  - Đồ thị RCAEval thưa: OB và TT có trung vị 0 cạnh. Sock Shop có 12 cạnh, lấy từ tài liệu kiến trúc.
  - Vì đồ thị thưa nên đối chứng bỏ cạnh trong P1 chỉ giảm 0,0027. Giá trị riêng của truyền tin chưa được chứng minh.
  - T0 chỉ có 89 dịch vụ có nhãn.
  - Chưa có tập kiểm tra độc lập.
- Mọi việc dưới đây là **thí nghiệm bổ sung**. Mỗi việc ghi PREREG kèm SHA-256 và commit trước khi chấm, rồi báo kết quả dù tốt hay xấu.
- Chỉ đổi sản phẩm khi kết quả tốt hơn rõ ràng. Nếu đổi thì lưu thành FREEZE v2, giữ nguyên v1.

## Việc 1 – Cạnh kiến trúc cho Online Boutique và Train Ticket (ưu tiên cao nhất)
1. Dựng đồ thị gọi tĩnh cho OB và TT theo đúng cách đã làm với Sock Shop: lấy từ tài liệu kiến trúc chính thức hoặc mã nguồn công khai của hai hệ thống.
   - Ghi nguồn của **từng cạnh** vào `data/arch_edges/{ob,tt}.csv`, gồm: nguồn, đích, loại quan hệ, URL hoặc file:dòng.
   - Không suy cạnh từ nhãn hay từ kết quả mô hình.
2. Kiểm tra trước khi chạy mô hình:
   - Số nút và số cạnh mỗi hệ thống.
   - Tỷ lệ ca có đường đi từ gốc tới nạn nhân.
   - Đo lại K* bằng thủ tục của Bước 0.
3. Chạy lại đúng pipeline (cùng fold, seed 1305–1307, cùng siêu tham số đã đóng băng):
   - GATv2 FULL, MLP, P1.
   - Đối chứng bỏ cạnh và xáo cạnh, cho cả GATv2 FULL đơn lẻ lẫn P1.
4. Câu hỏi cần trả lời: khi có cạnh thật, bỏ cạnh có làm P1 giảm nhiều hơn 0,0027 / 0,0024 không?
   - Báo Hit@1 theo hai trục và theo từng hệ thống.
   - Kèm CI bootstrap ghép cặp.
5. Báo riêng TP: GATv2 có điều kiện theo gốc có tốt hơn max_z khi đồ thị có cạnh không?

## Việc 2 – Thêm nhãn vai trò dịch vụ (T0)
1. Gán vai trò cho mọi dịch vụ RCAEval chưa có nhãn: cổng/API, logic nghiệp vụ, cơ sở dữ liệu, cache, hàng đợi, giao diện…
   - Dựa trên tài liệu kiến trúc của từng hệ thống. Ghi nguồn từng nhãn vào `data/role_labels_v2.csv`.
   - Không dùng đầu ra của resolver để gán nhãn.
2. Ghi rõ ai gán nhãn. Gán một mẫu 20 dịch vụ hai lần, cách nhau, để đo độ nhất quán.
3. Chạy lại T0 với nhãn mới: luật, RF_STRICT, R2-GATv2, đánh giá giữ riêng hệ thống. Báo accuracy, coverage và CI.

## Việc 3 – Thử một tập kiểm tra mới, chưa từng chạm (pilot)
1. Dùng môi trường sandbox Kubernetes của Corpus B. Bật thu trace (OpenTelemetry/Jaeger nếu đã có, nếu chưa thì dùng collector sẵn có của dự án).
2. **Trước khi sinh dữ liệu**, ghi PREREG gồm:
   - Danh sách kịch bản lỗi và số ca (mục tiêu 30–60 ca).
   - Quy tắc gán nhãn gốc.
   - Mô hình sẽ chấm: FREEZE v1 nguyên trạng, không tinh chỉnh.
3. Sinh ca và niêm phong nhãn. Chạy FREEZE v1 **một lần**, rồi mở nhãn và chấm.
4. Báo Hit@1, accuracy/coverage của T1 và T2. Ghi rõ đây là "kiểm tra độc lập quy mô nhỏ trên sandbox", không thay cho benchmark công khai.
5. Nếu máy không đủ RAM hoặc thời gian, dừng sau bước 2 và báo lại số ca làm được.

## Báo cáo
- Viết `I_SUMMARY.md` gồm bảng kết quả từng việc, kèm CI và SD giữa seed.
- Kết luận ngắn cho câu hỏi "truyền tin có giá trị riêng khi đồ thị có cạnh không".
- Thời gian CPU của từng việc.
- Đề xuất có đổi sản phẩm sang FREEZE v2 hay không, và vì sao.
- Toàn bộ test phải đạt.
