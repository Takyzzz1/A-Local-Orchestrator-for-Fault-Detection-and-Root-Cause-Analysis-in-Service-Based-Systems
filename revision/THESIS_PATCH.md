# Thesis patches ready to apply

## Mục 2.3.6; 4.2; Hình 4.1; 4.10; Kết luận 1
Thay đoạn bắt đầu bằng “Kết quả đánh giá ngoài…”: “Trên GAIA MicroSS gồm 963 ca, P1 đạt Hit@1 19,63% và Hit@3 48,81%; max_z đạt Hit@1 13,91%, random 10,32%. Trên Hotel v4.1, bảy ca hợp lệ cho P1 Hit@1 3/7 (CI 95% 14,3–71,4%), Hit@3 6/7 và MRR 0,671; max_z lần lượt đạt 2/7, 6/7 và MRR 0,556. Hotel là đánh giá mô tả nhỏ, chấm một lần theo cấu hình khóa; một ca invalid và 17 ca chưa chạy được trình bày riêng.”

## Mục 1.6.2; 3.7.1
“Các bảng phát triển sử dụng ba seed theo thiết kế được báo cáo và các fold giữ nguyên; khoảng tin cậy paired bootstrap lấy mẫu lại fold sau khi tổng hợp seed. Không có căn cứ xác nhận danh sách ID seed đồng nhất cho mọi bảng, vì vậy không liệt kê ID và không tuyên bố đã chạy năm seed.”

## Mục 3.5; 4.6.2
“GATv2 cho phép attention động theo cặp nút. Trọng số nhánh GATv2 trong P1 dương: T2 là 1,16 và 0,82; T1 là 1,18 và 1,05. Bỏ cạnh làm Hit@1 giảm 0,0027/0,0024; edge-shuffle G2 đạt 0,8837 so với 0,8844. Trung vị cạnh quan sát ở Online Boutique và Train Ticket bằng 0. Do đó giữ GATv2 vì attention động và không làm giảm kết quả trong phép thử, nhưng không kết luận message passing có lợi khi phần lớn ca không có cạnh quan sát.”

## Mục 3.7.4; Kết luận 4
“Huấn luyện lại chỉ nên cân nhắc khi hệ thống mới, topology thay đổi đáng kể, tỷ lệ abstain hoặc ECE vượt ngưỡng giám sát. Mỗi lần huấn luyện phải được đánh giá trên holdout mới, niêm phong độc lập; không tái sử dụng holdout đã công bố để điều chỉnh.” Chú thích hình slide 11: walk cũ 0,31–0,60 bước; walk mới 4,88–11,14 bước; K*=2 bao phủ 90% cặp.

## Mở đầu mục 3; Mục 4.9.2; 4.9.3
Phạm vi: 735 ca RCAEval, 3 hệ thống, 11 loại lỗi; T1/T2/TP là tác vụ định lượng, T3/T4 là thử nghiệm; cửa sổ đầu vào tối đa +60 s; tối đa 128 dịch vụ; chạy CPU cục bộ. Độ trễ ấm: P1 87,7 ms (P95 102,1), P3-Dense 198,3 ms (P95 211,9); lần gọi đầu P1 11,98 s; RSS sau khởi tạo xấp xỉ 471 MB; checkpoint chiếm khoảng 50–63%, hashing dưới 0,2%. Chỉ nêu đây là suy luận warm. Mục 4.9.3 thay “99 automated tests pass” bằng: “The product test suite contains 35 tests; LogRCA-release and LogRCA-submission each passed 34/35. The remaining A4 test requires a development bundle under the sealed `results/logrca-t2-v2/sealed/` directory, which was not copied. The release research suite had 45 passed, 1 failed, and 22 errors because required raw/cohort data or fixtures were unavailable.”

## Kết luận 3–4; A10
A10 chưa chạy vì yêu cầu giới hạn ổ đĩa ban đầu (còn dưới 20 GB) và chỉ thị bỏ qua tải dữ liệu. Không mô tả kết quả online như kết quả thực nghiệm. Nêu replay không-thời-điểm-lỗi là hướng đánh giá tiếp theo.

## T0; ký hiệu và slide 11
Mô tả T0 thành sáu vai trò: edge-api, business, data, messaging, security, support; ngoài ra có unknown. Hai mươi rule chia ba tầng 6/8/6; chỉ kết luận T1/T2. Chuẩn hóa Hit@1/Hit@3/MRR và T1/T2/TP giữa Chương 3 và phụ lục.

Nguồn số: các file `revision/A1_holdout.md`, `A3_gatv2.md`, `A5_retrain_policy.md`, `A7_results.md`, `A8_release_fix.md`; số seed/fold xem hạn chế đã ghi ở A2. Những đoạn này chưa được áp dụng vào DOCX vì source thesis không có trong worktree sạch.


## Mục 2.3.4 — Quy trình thu dữ liệu (prototype, chưa thu chính thức)

Đề án thiết kế quy trình thu dữ liệu có thể cấu hình theo hệ thống, gồm: (N1) đăng ký trước, tách và niêm phong nhãn; (N2) đo liều lỗi thực đạt và dùng effect gate; (N3) ghi liên tục và chọn onset ngẫu nhiên trong cửa sổ đã khóa; (N4) trộn ca sham; (N5) xác định ảnh hưởng dịch vụ từ trace; (N6) xuất snapshot theo data contract, lưu nguồn gốc cạnh và nối hash archive. Họ công cụ tiêm lỗi có thể giống RCAEval; điểm khác biệt được đề xuất nằm ở quy trình thu và kiểm chứng. Các thành phần mới được cài đặt một phần trong prototype `collection/kit/`. Exporter chưa chuyển telemetry thô thành feature vectors FREEZE v1 và runner chưa có system adapter hoàn chỉnh; chưa có chiến dịch chính thức hoặc kết quả thực nghiệm cho N1–N6.

## Kết luận, mục 4 — Hướng phát triển

Cần hoàn thiện adapter telemetry → FREEZE v1, kiểm chứng exporter và runner trên ít nhất hai hệ thống, rồi mới preregister và thu chính thức theo N1–N6. Prototype hiện tại chưa xác nhận tính tổng quát bằng dữ liệu thực; các kết quả thực nghiệm của đề án không bao gồm kết quả thu mới theo quy trình này.
