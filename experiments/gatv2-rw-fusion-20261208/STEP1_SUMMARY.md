# Bước 1 · Random walk đủ sâu trên development

Đã chạy bảy bộ đặc trưng cho RF và GATv2, với cạnh thật, xáo cạnh giữ bậc và bỏ cạnh, seed 1305–1307. Phạm vi gồm 3 lượt P2 trên 89 dịch vụ RCAEval, 14 split fit/val cho từng nhiệm vụ theo ca RCAEval, và 5 lượt giữ lại họ trên 168 ca Corpus B đã băm trước. Điểm trong bảng là trung bình đồng trọng số theo fold và seed. Cột GATv2 + RW ghi biến thể walk hoặc đặc trưng walk có điểm cạnh thật cao nhất trong phạm vi tương ứng để mô tả độ lớn, không dùng kết quả trên các fold này để chọn cấu hình triển khai.

| Nhiệm vụ | Trục | Chỉ số | Đối chứng đã đăng ký | GATv2 gốc | GATv2 + RW cạnh thật | Xáo cạnh | Bỏ cạnh | SD seed | Cổng |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| GNN0 RCAEval | Hệ thống P2 | Macro-F1 L1 | RF_STRICT 0,3462 | 0,1993 | Legacy 0,2417 | 0,2341 | 0,1668 | 0,0573 | Không đạt |
| GNN1 RCAEval | Họ lỗi | AUC | Thiếu luật probe tương ứng | 0,9375 | PPR 0,9425 | 0,9407 | 0,9425 | 0,0080 | BLOCKED |
| GNN1 RCAEval | Hệ thống | AUC | Thiếu luật probe tương ứng | 0,9597 | RWPE 0,9619 | 0,9619 | 0,9719 | 0,0068 | BLOCKED |
| GNN1 Corpus B | Họ lỗi | AUC | Luật probe 0,9467 | 0,9529 | PPR 0,9612 | 0,9504 | 0,9554 | 0,0028 | Không đạt |
| GNN2 RCAEval | Họ lỗi | Hit@1 | RF_full 0,8322 | 0,7457 | PPR 0,7811 | 0,7703 | 0,8230 | 0,0191 | Không đạt |
| GNN2 RCAEval | Hệ thống | Hit@1 | RF_full 0,8647 | 0,7524 | Legacy 0,7614 | 0,7514 | 0,7739 | 0,0160 | Không đạt |
| GNN-P RCAEval | Họ lỗi | AP nhóm mới | Max z 0,9654 | 0,9564 | Token 0,9564 | 0,9574 | 0,9519 | 0,0058 | Không đạt |
| GNN-P RCAEval | Hệ thống | AP nhóm mới | Max z 0,9477 | 0,9145 | Hai chiều + restart 0,9191 | 0,9176 | 0,9126 | 0,0183 | Không đạt |

42 phép xét cổng không đạt, 14 bị chặn do thiếu luật probe tương ứng cho RCAEval, và không có phép xét nào đạt. GNN2 và GNN-P của Corpus B có số mô tả riêng và thiếu mốc RF_full/max z tương thích. CI bootstrap cặp, SD, điều kiện theo lược bỏ cạnh và kết quả nhóm yếu nhất lưu trong [STEP1_GATES.json](STEP1_GATES.json). [GNN0](STEP1_GNN0.md) · [GNN2](STEP1_GNN2.md) · [GNN-P](STEP1_GNNP.md) · [Corpus B](STEP1_CORPUS_B.md)

## Walk thực tế

Cùng ngân sách 12 vị trí và tám lượt lấy mẫu mỗi nút, số lần đi qua cạnh thật trung bình tăng từ 0,31 / 0,60 / 0,40 lên 7,64 / 11,14 / 4,88 ở OB / SS / TT. Số nút khác nhau ngoài nút xuất phát trung bình chỉ đạt 2,33 / 2,68 / 2,12. Một lần quay lại nút ban đầu hoặc lặp cạnh không mở rộng độ phủ. K* = 2 từ Bước 0. GNN2 chọn α = 0,15 cả 14 fold, tương đương 0,176 bước kỳ vọng, dù lưới đã cho phép đến 19 bước kỳ vọng. Các phép thử này chưa cho bằng chứng rằng mở rộng walk giúp GATv2 qua cổng. [Độ dài thực tế](STEP1_WALK_LENGTH.json) · [Tham số từng fold](STEP1_SELECTED.csv)

RCAEval chỉ dùng `fit` và `val` nội bộ. Trục lập fold theo họ có 1.575 lượt validation từ 466 ca duy nhất và trục theo hệ thống có 295 lượt từ 221 ca duy nhất. Các CI mô tả các fold có trùng ID, chưa xác nhận kết quả trên dữ liệu độc lập. [Số ca và mức trùng](STEP1_SCOPE.json) · [Điểm từng fold, hệ thống và seed](STEP1_FOLDS.csv)
