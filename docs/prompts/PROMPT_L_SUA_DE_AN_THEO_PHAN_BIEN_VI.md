# PROMPT L — Sửa đề án v6 → v7 theo bản phản biện (7,8/10)

## Nguyên tắc
- Không sửa FREEZE v1, checkpoint, splits, nhãn, dữ liệu. Không chạy thí nghiệm mới để “đẩy” số. Chỉ được **tổng hợp lại số đã có** từ các file kết quả trong `results/` và `runs/`.
- Mọi số trong đề án phải truy được về file kết quả. Mỗi bảng mới phải ghi nguồn bằng đường dẫn file.
- Văn phong tự nhiên, không liệt kê máy móc. Không commit `.secrets/`.

## 1. Lỗi hình thức (bắt buộc)
- Trang bìa: điền các trường dưới đây và xóa hết placeholder `[...]`. Ngày tháng ghi đầy đủ.
  - Tên trường: `<<ĐIỀN>>`
  - Tên ngành: `<<ĐIỀN>>`
  - Mã số ngành: `<<ĐIỀN>>`
  - Người hướng dẫn: TS. Trần Thanh Trúc
  - Nơi và năm: Đà Nẵng, `<<ĐIỀN>>`
- Rà toàn văn tìm `[`, `TODO`, `XX`, `??` còn sót lại.
- Số test: cập nhật thành **99 test** (94 test cũ cộng 5 test endpoint của Prompt K). Sửa mọi chỗ còn ghi 84 hoặc 94.

## 2. Mâu thuẫn giữa tóm tắt và phạm vi về log
Tóm tắt đang viết như thể hệ thống gom và phân tích log, metric và quan hệ gọi. Trong khi đó, phạm vi ghi rõ chưa đánh giá bộ phát hiện trên log thô. Sửa tóm tắt, mở đầu và mục 1.x cho khớp như sau:
- **Đầu vào mô hình** là metric và quan hệ gọi đã chuẩn hóa thành snapshot.
- **Log và trace** chỉ được hiển thị làm bằng chứng cho người vận hành trong Workbench, và **không phải đặc trưng của mô hình**.

## 3. T4: tách rõ “bắt buộc trả lời” và “chọn lọc”
Người phản biện đọc nhầm “74,37% / 82,82% với độ phủ 11,72% / 8,25%”, nghĩa là đề án đang trình bày chưa rõ. Viết lại bảng T4 thành hai dòng tách bạch:
- **Bắt buộc trả lời (độ phủ 100%):** độ chính xác trên mỗi trục.
- **Chọn lọc theo ngưỡng:** độ chính xác và độ phủ tương ứng trên mỗi trục.

Lấy số từ file kết quả G2/G3, kiểm lại từng số. Thêm một câu kết luận thẳng: T4 hiện là **gợi ý có kiểm soát**, chưa phải bộ đề xuất tự động dùng hằng ngày. Tách bạch hai việc: LLM chỉ diễn giải lại, còn người vận hành quyết định.

## 4. Tổng quát hóa sang hệ thống chưa thấy: báo cáo từng hệ thống
Trục “giữ riêng hệ thống” (3 fold) **chính là** thí nghiệm phản biện đề nghị: huấn luyện trên 2 hệ thống, kiểm tra trên hệ thống thứ 3. Đề án hiện chỉ báo cáo số gộp.
- Thêm bảng **theo từng fold**, gồm các cột: Train (OB+SS) → Test TT, (OB+TT) → SS, (SS+TT) → OB. Mỗi fold ghi số ca, Hit@1 và MRR của P1, RF_full, GATv2 FULL, MLP. Lấy từ OOF đã lưu, **không huấn luyện lại**.
- Ghi rõ fold nào yếu nhất và vì sao (ví dụ số cạnh, loại lỗi).
- Ghi trung thực giới hạn: các fold này cũng được dùng khi chọn cấu hình, nên đây là **bằng chứng phát triển**, chưa phải tập kiểm tra niêm phong. Holdout bị hủy do trùng 735/735.
- Nếu OOF theo fold không có sẵn, ghi “không có sẵn” và liệt kê file còn thiếu. **Không được tự ước lượng.**

## 5. Giá trị riêng của truyền tin (message passing)
Viết lại tuyên bố đóng góp cho khớp bằng chứng. Mục 4.x và Kết luận cần nói rõ hai ý:
- Phần đóng góp chắc chắn đến từ **đặc trưng random walk đủ sâu (PPR, RWPE)** cùng **kết hợp logit P1**. Bằng chứng là ablation: bỏ walk giảm 0,041/0,067, bỏ PPR giảm 0,040/0,063.
- Giá trị riêng của truyền tin **chưa được chứng minh**. P1 với GATv2 bị bỏ cạnh chỉ giảm 0,0027/0,0024, và OB, TT có trung vị 0 cạnh.

Chuyển phần này thành một kết quả âm có giá trị, đặt trong mục “Phát hiện thực nghiệm”: trên dữ liệu thưa cạnh, thông tin cấu trúc được hấp thụ chủ yếu qua đặc trưng walk chứ không qua truyền tin. Đề xuất ở Hướng phát triển: thu trace đầy đủ để có đồ thị dày, rồi đo lại.

## 6. Tính mới: phát biểu lại đóng góp
Trong Mở đầu và Kết luận, ghi đóng góp theo ba nhóm, không phóng đại:
1. **Phát hiện thực nghiệm:**
   - Đo độ sâu cần thiết K\* = 2.
   - Chỉ ra random walk cũ chỉ đi 0,31–0,60 bước, và sửa thành walk hai chiều có restart.
   - Kết quả âm về truyền tin trên đồ thị thưa.
2. **Phương pháp tích hợp có kiểm chứng:**
   - Kết hợp logit P1 so với P0, P2, P3 và G1–G3.
   - Hiệu chỉnh nhiệt độ, rồi ngưỡng γ\* có từ chối trả lời.
   - Đánh giá bằng bootstrap ghép cặp có tiền đăng ký SHA-256.
3. **Sản phẩm:** bộ điều phối cục bộ T0–T4 chạy CPU, chỉ đọc, có Workbench.

Thêm một câu nói rõ các thành phần GATv2, PPR, RWPE, JK và temperature scaling đều đã có trong tài liệu. Đóng góp nằm ở **cách ghép, cách đo và kết quả kiểm chứng**.

## 7. Bảng mức độ hoàn thiện từng tác vụ
Thêm vào Chương 4 hoặc Kết luận một bảng trung thực:

| Tác vụ | Mức độ |
| --- | --- |
| T1 | Có kết quả nghiên cứu |
| T2 | Tốt nhất |
| TP | max_z, có hạn chế |
| T0 | Luật |
| T3 | Thăm dò |
| T4 | Gợi ý có kiểm soát |

Mỗi dòng ghi kèm con số tốt nhất đạt được và việc cần làm tiếp.

## 8. Hướng phát triển
Thêm các thí nghiệm sau, không thực hiện bây giờ:
- Tập kiểm tra niêm phong từ hệ thống mới, hoặc bộ dữ liệu công khai khác.
- Thu trace đầy đủ để đo lại truyền tin.
- Kiểm định T4 bằng kết quả trước và sau xử lý.
- Gắn nhãn vai trò dịch vụ cho T0.

## Đầu ra
- `De_an_thac_si_LogRCA_v7.docx` và `.pdf`.
- `L_SUMMARY.md`: danh sách thay đổi theo mục 1–8, nguồn số của bảng theo fold, và những mục không làm được kèm lý do.
