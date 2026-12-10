# Phụ lục giao thức chấm RCAEval

Phụ lục áp dụng cùng `HOLDOUT_PROTOCOL.md` đã khóa ở commit `a86864bea029e3053c3032665714c09b0279e796`. Mỗi outer fold dùng đúng bộ mô hình đã fit trên phần dev của fold đó. Hai mốc không cần fit dùng cùng danh sách ứng viên. Không gộp mô hình, xác suất hay điểm xếp hạng giữa các fold.

| Trục LOFO | Fold và số ca đăng ký | ID duy nhất | ID lặp trong trục |
|---|---|---:|---:|
| Hệ thống | OB 245, SS 245, TT 245 | 735 | 0 |
| Họ lỗi | cpu 120, mem 120, disk 120, delay 120, loss 120, socket 45, f1 26, f2 13, f3 26, f4 19, f5 6 | 735 | 0 |

Kiểm kê dùng ID ca và thông tin thành viên fold từ `phase1-taxonomy/FOLDS.csv`, đối chiếu số ca theo `SPLITS.json`, trước khi giải mã nhãn. Có 735 ID trùng giữa hai trục. Mỗi ID xuất hiện đúng một lần trên mỗi trục, vì vậy hai kết quả theo trục không độc lập.

- **Giữ lại hệ thống** đánh giá chuyển sang hệ thống mà mô hình của fold chưa thấy khi fit. Ba hệ thống trong benchmark chưa đủ để suy rộng sang hệ thống khác.
- **Giữ lại họ lỗi** đánh giá chuyển sang họ lỗi mà mô hình của fold chưa thấy khi fit, trong phạm vi các hệ thống thuộc benchmark. Báo cáo riêng các lát theo hệ thống.
- **Chỉ số chính** là Hit@1 của RF đầy đủ GNN2. Tính riêng theo trục trên các ca hợp lệ, gộp theo số ca, mỗi ID tính một lần trong mỗi trục. Báo mẫu số và độ phủ của từng trục.
- **Chỉ số phụ** gồm Hit@3 và MRR cho GNN2, ROC-AUC, FAR tại ngưỡng 0,5 và FAR placebo cho GNN1. Báo cả AUC sớm/muộn và số cặp placebo hợp lệ theo giao thức gốc. Báo điểm từng fold, từng hệ thống và đối chiếu dev với nhãn rõ ràng về phạm vi và mẫu số.
- **CI 95%** dùng bootstrap 10.000 lượt, seed 1305, lấy mẫu lại theo nhóm ca trong từng trục. Nhóm là hệ thống × họ lỗi × dịch vụ tiêm đã chuẩn hóa. Giữ toàn bộ ca, cửa sổ ghép cặp và phương pháp trong mỗi nhóm. Dùng phân vị 2,5% và 97,5%. Khoảng trên trục hệ thống phản ánh biến thiên theo nhóm ca trong ba hệ thống quan sát được.
- **GATv2** dùng 60 epoch cố định, có thể khác cấu hình Giai đoạn B, và chỉ là đối chứng.

Xác minh manifest, niêm phong, thành viên đủ 14 fold, toàn bộ dự đoán và độ phủ nhãn trước khi tính điểm. Khóa dự đoán trước khi mở nhãn. Một biên bản mở độc quyền dùng cho cả hai trục và tất cả phương pháp. Dừng khi có bất thường. Sau khi xem kết quả, giữ nguyên giao thức và phương pháp.
