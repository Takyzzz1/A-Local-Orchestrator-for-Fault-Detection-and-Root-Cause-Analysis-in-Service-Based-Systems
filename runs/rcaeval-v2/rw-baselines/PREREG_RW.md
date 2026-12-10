# Đăng ký trước — đối chứng random walk

Thăm dò trên dev RCAEval đã dùng để chọn mô hình. Không đọc hoặc giải mã nhãn niêm phong. Giữ đúng P2-STRICT ba split theo hệ thống của GNN0 và fit/val nội bộ của 14 split GNN2/GNN-P. GNN-P dùng ba horizon v2. Không chấm thêm outer. Chỉ dùng kết quả ngoài fold fit để báo, không chọn lại tham số theo chúng.

| Nguồn khóa | SHA-256 |
|---|---|
| GNN0 LADDER_SPEC.json | 6b40fc6c73da8c466a744a6e3b6c3095da7eba4a0e3d9b5e87ec724efac57428 |
| CLEAN_IDENTITIES.csv | 061a8c88e02b7a3dd6fd58ebb4a1b5cd28e8ab389df85fc5e6a98416eccb4a5d |
| L2_COARSE_MAP.csv | 54e5d127de9e434439994480f41e5f529f6eb39b6f30ec969370c663efb29c93 |
| GNN2/GNN-P SPLITS.json | 1159047f167a695c9fe77b2a5bc4e97c2050f56dfe278ba1ae057070e610abe9 |
| GNN-P A1_TARGETS.jsonl | 976b54998b373e8a6e4307dbc58696205bf71a7189e3d9fca3b92c4a22f4f0ba |
| RF REFIT_DEV_PREDICTIONS.jsonl | 70fbd4ed1ffe37266c6255490e833fb418e18911ea45284a9f5668fa1abdc14d |

## GNN0 — embedding bước đi node2vec với ngữ cảnh chung

- Đồ thị gọi có hướng từ đúng roster và dựng STRICT cũ, giữ nút cô lập. Mỗi nút 48 walk, tối đa 12 bước, ngữ cảnh hai phía trong bán kính 3. Chỉ chuyển theo chiều cạnh; nút cụt kết thúc walk. Trọng số node2vec lần lượt 1/p khi quay lại, 1 nếu ứng viên kề nút trước theo một trong hai chiều, 1/q nếu xa hơn. Sáu cấu hình: (p,q) = (1,1), (0,5;2), (2;0,5) × số chiều {4,8}.
- Hệ thống là đồ thị rời. Dùng ngữ cảnh cấu trúc chung thay node ID riêng: token là cặp bậc vào/bậc ra gom theo bốn bin 0,1,2–3,≥4. Với mỗi nút đếm token ở từng offset có dấu −3,−2,−1,+1,+2,+3, chuẩn hóa căn bậc hai của tỷ lệ, rồi dùng SVD không tâm fit trên hệ thống học. Đây là embedding cấu trúc từ walk thiên lệch node2vec, không dùng tên hoặc học vector skip-gram theo ID. Hệ thống chấm chỉ chiếu vào cùng cơ sở.
- RF 48 cây depth 5, STRICT đúng spec, chuẩn hóa fit-only, seed 1305–1309. Train dự đoán L2_COARSE và ánh xạ về L1. Chọn cấu hình thật bằng trung bình Macro-F1 L1 ở hai lượt đổi chéo fit/validation giữa hai hệ thống học, trung bình seed; hòa chọn tổ hợp đầu tiên. RF STRICT, STRICT+embedding thật và STRICT+embedding xáo dùng cùng seed. Xáo giữ bậc có hướng với seed seed+10000. Giữ nguyên STRICT khi xáo phần embedding. Chấm Macro-F1 trên lớp xuất hiện thật trong hệ thống chấm như ladder. So majority và frequency-random (1.000 lượt, seed 2541 + số thứ tự hệ thống). GATv2 P2 được trình bày bằng kết quả lịch sử L1; điểm L2 mịn cũ không đại diện L2_COARSE.

## GNN2 — personalized PageRank xếp hạng gốc

- Cùng ứng viên và cửa sổ [0,60) của Phase A, dùng max robust z không cắt trần. Vector restart tỷ lệ với z ≥0; fallback đều khi tổng bằng 0. Với mỗi cạnh gọi u→v, đưa v→u trọng số 1 và u→v trọng số β, cộng khi trùng hướng. Nhân trọng số với (1+log(1+z_{đích})), chuẩn hóa theo nút phát. Nút cụt đưa khối lượng về vector restart. Damping {0,55;0,75;0,90} × β {0,10;0,20}. Lặp tối đa 100 bước hoặc chuẩn L1 sai khác ≤10⁻¹².
- Chọn tốt nhất theo Hit@1 trên fit của từng split, hòa chọn cấu hình đầu tiên. Cạnh thật, cạnh xáo giữ bậc seed 1305–1307, không cạnh dùng chính max z. Giữ tham số đã chọn cho các đối chứng. Chấm Hit@1/3 và MRR, đồng hạng theo kỳ vọng hoán vị đều. Đặt cạnh RF/MLP và GATv2 cạnh thật lịch sử Giai đoạn A/B. Mốc không truyền tin mạnh nhất là mức tốt nhất giữa max z, RF đầy đủ, MLP và GATv2 bỏ cạnh; RF đầy đủ có đặc trưng cấu trúc tĩnh.

## GNN-P — khuếch tán từ gốc

- Trên đúng horizon v2 [61,121), [121,241), [241,361) và mask nhãn muộn, dùng PPR forward từ một gốc, trọng số cạnh ((1+log(1+z_{đích}))^gamma) từ z sớm. Nút cụt về gốc. Damping {0,55;0,75;0,90} × γ {0,5;1}, cùng giới hạn lặp. Gốc RF top-1 trong fit sinh từ cross-fit hai nhóm như v2; gốc RF val từ dự đoán dev đã ghi. Oracle nhận đúng một ID gốc từ bộ chấm trong lát chẩn đoán. Dự đoán trên toàn đồ thị. Nhãn, reachability từ gốc thật và mask muộn chỉ dùng để chọn trong fit hoặc để chấm sau dự đoán.
- Chọn theo AP theo ca cho nhóm mới với gốc RF, gộp đều các horizon xác định trong fit, hòa chọn tổ hợp đầu tiên. Báo cạnh thật, cạnh xáo giữ bậc (seed 1305–1307), BFS xuôi trên cạnh thật. Đặt cạnh max z sớm, RF, MLP và GATv2 v2. Cùng tham số cho hai chế độ gốc. Chấm AP trung bình theo ca có dương, AP gộp và tỷ lệ dương cho cả toàn bộ và nhóm mới.

## Cổng và báo cáo

Điểm chính GNN0 Macro-F1 L1, GNN2 Hit@1, GNN-P AP theo ca nhóm mới gốc RF. Với GNN-P gộp đều horizon xác định trong từng fold cho cổng. Chọn comparator mạnh nhất không truyền tin theo điểm tổng hợp báo cáo, không chọn lại theo từng fold; GNN0 là tốt nhất trong RF STRICT và hai prior, GNN-P trong max z, RF và MLP. Random walk thật phải thắng nghiêm ngặt cả comparator này và bản xáo ở đa số fold, và chênh lệch trung bình ghép cặp vượt SD mẫu của chênh trung bình giữa seed. PPR thật và các comparator cố định được lặp điểm cho phép đối chiếu seed. Báo cả điều kiện không đạt. Tổng hợp từng hệ thống, fold và riêng hai trục cho GNN2/GNN-P. GNN1 phát hiện đã đóng; GNN3 thiếu outcome hành động xác minh. Cả hai ngoài phạm vi random walk này.
