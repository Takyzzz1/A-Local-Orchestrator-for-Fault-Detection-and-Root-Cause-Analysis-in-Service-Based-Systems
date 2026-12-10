# Bước 2 · Đăng ký trước encoder GATv2 toàn mạng

Chỉ dùng development. RCAEval giữ nguyên 14 lát fit/val cho từng nhiệm vụ theo ca và ba lượt P2 của danh mục 89 dịch vụ. Corpus B dùng đúng 168 ca từ hai thư mục dev đã xác minh, LOFO năm họ. Corpus B thiếu taxonomy vai trò L1/L2_COARSE tương thích. Không đọc dữ liệu đánh giá ngoài, nhãn niêm phong hay checkpoint A4. Các artefact mới ghi độc quyền. `STEP2_INPUTS.sha256` khóa run­ner, kiến trúc, test, dữ liệu và đầu vào chấm. Tài nguyên tối thiểu trước mỗi fold và epoch là 3 GiB ổ đĩa, 3 GiB RAM. Ưu tiên GNN2 → GNN-P → GNN1 → GNN0.

## Mô hình và ngân sách

P0 huấn luyện một encoder riêng cho mỗi head. GATv2 nhận cạnh call và called_by riêng qua one-hot; virtual node có hai hướng riêng và chỉ nối trong cùng ca. Không dùng co_host vì thiếu định danh host có cutoff tương thích. Width 16, residual + ELU + LayerNorm, JK concat đầu ra từng lớp, rồi chiếu về 16. GNN0 dùng cross-entropy L2_COARSE và ánh xạ L1. GNN1 dùng mean/max pooling và BCE, GNN2 dùng listwise cross-entropy trên ứng viên, GNN-P dùng BCE có mặt nạ trên dịch vụ chưa bất thường ở cửa sổ sớm. Corpus B giữ đúng 3 ứng viên gốc và 4 downstream, một nhãn ảnh hưởng. Dự đoán ghi trước softmax/sigmoid. Mọi biến thể dùng 15 epoch, AdamW 0,001, weight decay 0,001, batch tối đa 64, seed 1305/1306/1307, CPU.

FULL gồm đặc trưng gốc như Bước 1, PPR hai chiều theo ứng viên (trọng số xuôi 1, ngược 0,2), RWPE 1–16 có hướng và vô hướng, và embedding ngữ cảnh token bậc vào/ra × bin z trước cutoff. Walk 12 bước, 8 lượt/nút, hai chiều, restart, p=0,5 q=2, SVD 8 chiều fit riêng. Outer P0 lấy K/α đã chọn trong fit ở Bước 1. GNN-P nhận gốc RF top-1 từ dự đoán ngoài nhóm trên tập học và từ RF tập học trên val. Với một họ Corpus B còn lại trong lần chọn lồng, dùng max z sớm làm neo cho phần học vì không có nhóm thứ hai để cross-fit.

Huấn luyện FULL ở L={2,3,4,6}. Chọn L bằng lát nhóm trong fit cố định (25%, seed 1305; P2 vai trò đổi hai hệ thống học), điểm chính tốt nhất, hòa chọn L nhỏ hơn. Mỗi ablation giữ nguyên L đó và bỏ riêng JK, virtual, RWPE, PPR, embedding walk hoặc toàn bộ đặc trưng walk. Vô hướng đồng nhất hai quan hệ call/called_by. Xáo cạnh giữ bậc rồi tính lại biến đồ thị. Bỏ cạnh call giữ virtual như một ablation một yếu tố. Kiểm tra bổ sung bỏ cả cạnh call lẫn virtual để cô lập nút thật sự.

## Cross-fit và điểm số

Cross-fit GroupKFold 2 trên fit mỗi fold; nhóm RCAEval theo hệ thống, họ lỗi và dịch vụ gốc, Corpus B theo họ, GNN0 theo hệ thống. Giữ cả hai cửa sổ GNN1 trong cùng nhóm. Tái chọn K và α, L, SVD trong phần học của từng lượt cross-fit, theo quy tắc fit-only; P2 một hệ thống học dùng K=2/α=0,15/L=2. Dùng cùng seed ở bản cạnh thật, bỏ cạnh và xáo. Ghi tập học, tập đoán, khóa ca/cửa sổ, catalog nút, head/mapping, siêu tham số, logit và SHA-256; outer val dự đoán bằng mô hình học toàn bộ fit. Các baseline định trước gồm P0 cũ, RF_STRICT, RF_full, luật probe, max z, PPR thuần, RF+PPR và RF+PPR bỏ cạnh từ Bước 1, prior lớp hoặc prior theo vị trí ứng viên học từ fit khi có nghĩa. Baseline nào thiếu telemetry, nhãn hoặc đối chiếu khóa thì ghi BLOCKED kèm lý do. Các mốc xếp hạng phải có cùng ứng viên, ca và scope. RF lịch sử không có đủ ba seed thì giữ cùng điểm tham chiếu cố định ở mỗi seed và ghi rõ.

Cổng giữ bootstrap cặp 10.000 lượt theo fold/họ, SD seed, cận dưới CI > 0 so với baseline mạnh nhất trên cùng scope, hai đối chứng làm mất ≥ nửa mức tăng và nhóm yếu nhất không giảm. Dùng bản cô lập nút thật sự cho cổng bỏ cạnh. Báo riêng hai trục RCAEval, số ca duy nhất, Hit@1/Hit@3/MRR, AUC, macro-F1 hoặc AP nhóm mới theo nhiệm vụ, và AP cả nhóm theo horizon. Các lát RCAEval có ID lặp và đã dùng để phát triển phương pháp.

## Điều kiện ghép Bước 3

Đăng ký riêng trước khi chạy. Không ghép nhãn/catalog khác mapping. RCAEval GNN0 là snapshot theo hệ thống, GNN1 có hai cửa sổ với slot che vị trí, GNN2 và GNN-P có snapshot sớm cùng catalog theo ca. P2 bốn head và P3 đủ bốn head cần bảng ánh xạ row/group/time hợp lệ; không phát tán logit vai trò hoặc logit cửa sổ sai thời điểm để lấp thiếu. GNN2/GNN-P có thể ghép khi xác minh chính xác khóa, catalog, thời điểm và provenance OOF. Phần thiếu đầu vào hợp lệ báo BLOCKED.
