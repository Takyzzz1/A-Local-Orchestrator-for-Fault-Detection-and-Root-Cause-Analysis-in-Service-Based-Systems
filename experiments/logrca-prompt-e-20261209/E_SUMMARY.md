# Prompt E · Hiệu chỉnh GNN-P và GNN0

Development – kiểm định chéo. Các khoảng dưới đây là CI 95% bootstrap theo ca (GNN-P) hoặc dịch vụ (GNN0). SD là độ lệch chuẩn mẫu giữa ba seed. Accuracy chỉ tính trên đơn vị được trả lời.

## GNN-P theo cặp dịch vụ–horizon

| Phương pháp | Giữ riêng loại lỗi | Giữ riêng hệ thống | Coverage OB / SS / TT | Qua cổng |
|---|---|---|---|---|
| max_z v1 | 0.7790 / 1.0000 | 0.7993 / 0.8673 | — | Mốc |
| E1-RF/pooled | 0.8511 [0.7995; 0.8997], SD 0.0060 / 0.4856 [0.4446; 0.5296], SD 0.0190 | 0.8399 [0.7562; 0.9422], SD 0.0048 / 0.4238 [0.3001; 0.5407], SD 0.0061 | 0.8402 / 0.0000 / 0.0000 | coverage, no_zero |
| E1-RF/system | 0.8861 [0.8409; 0.9274], SD 0.0042 / 0.4837 [0.4184; 0.5475], SD 0.0129 | 0.8375 [0.7566; 0.9380], SD 0.0040 / 0.4297 [0.3025; 0.5487], SD 0.0061 | 0.8519 / 0.0000 / 0.0000 | coverage, no_zero |
| E1-GATv2/pooled | 0.8649 [0.8201; 0.9041], SD 0.0363 / 0.5027 [0.4727; 0.5325], SD 0.2683 | 0.8679 [0.8201; 0.9248], SD 0.0636 / 0.4690 [0.3880; 0.5358], SD 0.1760 | 0.6959 / 0.0074 / 0.3225 | coverage |
| E1-GATv2/system | 0.8660 [0.8247; 0.9037], SD 0.0318 / 0.5182 [0.4686; 0.5651], SD 0.1369 | 0.8727 [0.8238; 0.9290], SD 0.0685 / 0.4710 [0.3915; 0.5344], SD 0.1962 | 0.6920 / 0.0296 / 0.3252 | coverage |
| E2-P1/pooled | 0.8130 [0.7658; 0.8581], SD 0.0073 / 0.6395 [0.6008; 0.6798], SD 0.1975 | 0.8443 [0.7807; 0.9116], SD 0.0541 / 0.5369 [0.4646; 0.6067], SD 0.1920 | 0.6491 / 0.0000 / 0.5772 | coverage, no_zero |
| E2-P1/system | 0.8164 [0.7627; 0.8712], SD 0.0308 / 0.7005 [0.6141; 0.7782], SD 0.0470 | 0.8011 [0.7399; 0.8676], SD 0.0453 / 0.7168 [0.6289; 0.7959], SD 0.1208 | 0.7934 / 0.0889 / 0.8401 | coverage |
| E3-max_z/pooled | 0.7790 [0.7210; 0.8364], SD 0.0000 / 1.0000 [1.0000; 1.0000], SD 0.0000 | 0.7993 [0.7358; 0.8636], SD 0.0000 / 0.8673 [0.7692; 0.9426], SD 0.0000 | 1.0000 / 0.0000 / 1.0000 | no_zero |
| E3-max_z/system | 0.8332 [0.7703; 0.8918], SD 0.0000 / 0.7985 [0.6963; 0.8855], SD 0.0000 | 0.8070 [0.7421; 0.8727], SD 0.0000 / 0.8407 [0.7300; 0.9298], SD 0.0000 | 1.0000 / 0.0000 / 0.9268 | coverage, no_zero |

### Sock Shop

| Chỉ tiêu | v1 / E3 gộp |
|---|---|
| Lượt val mỗi seed | 99 ca, 45 cặp có nhãn, 54 ca có cạnh |
| E3 | 0 cặp trả lời, T=3.0000, ngưỡng 0.7278454662578284 |
| Nguyên nhân v1 | Ca có nhãn nhưng điểm tin cậy không qua ngưỡng: T đạt 54,5978, ngưỡng khoảng 0,5135; 0/45 cặp được trả lời mỗi seed. |

Đối chứng cạnh và gốc áp cho E1-GATv2/system.

| Đối chứng | Giữ riêng loại lỗi | Giữ riêng hệ thống |
|---|---|---|
| Cạnh thật, gốc P1 | 0.8660 [0.8247; 0.9037], SD 0.0318 / 0.5182 [0.4686; 0.5651], SD 0.1369 | 0.8727 [0.8238; 0.9290], SD 0.0685 / 0.4710 [0.3915; 0.5344], SD 0.1962 |
| no_edge | 0.8929 [0.8500; 0.9305], SD 0.0071 / 0.6935 [0.6354; 0.7497], SD 0.0985 | 0.8812 [0.8316; 0.9322], SD 0.0234 / 0.5959 [0.4990; 0.6747], SD 0.1506 |
| shuffled | 0.8497 [0.8080; 0.8890], SD 0.0793 / 0.5308 [0.4896; 0.5686], SD 0.1867 | 0.8378 [0.7891; 0.8865], SD 0.0236 / 0.3274 [0.2824; 0.3644], SD 0.1991 |
| random_root | 0.8636 [0.8232; 0.9012], SD 0.0316 / 0.5962 [0.5445; 0.6439], SD 0.1959 | 0.8507 [0.7918; 0.9179], SD 0.0760 / 0.4346 [0.3704; 0.4864], SD 0.2968 |

- `fault_type`: gốc ngẫu nhiên trừ gốc P1, Δ accuracy -0.0023, Δ coverage +0.0781. Đối chứng chưa cho thấy lợi ích nhất quán của gốc P1 trên cả hai chỉ số.

- `system`: gốc ngẫu nhiên trừ gốc P1, Δ accuracy -0.0220, Δ coverage -0.0364. Hai chỉ số đều giảm.

Quyết định GNN-P: giữ max_z v1.

E2-P1 với hiệu chỉnh theo hệ thống có coverage cao nhất trong các ứng viên học từ gốc, 70,05% / 71,68%, dưới 85% trên cả hai trục. E3 gộp giữ đúng accuracy và coverage của max_z v1 sau khi giới hạn temperature, kể cả việc từ chối toàn bộ cặp có nhãn ở Sock Shop. Với E1-GATv2, bản bỏ cạnh tăng cả accuracy và coverage trên hai trục. Kết quả này chưa chứng minh lợi ích của cạnh thật.

## GNN0 theo dịch vụ

| Phương pháp | Accuracy / coverage | Accuracy OB / SS / TT | Macro-F1 bắt buộc | Qua cổng |
|---|---|---|---:|---|
| R1-LR | — / 0.0000 [0.0000; 0.0000], SD 0.0000 | — / — / — | 0.1786 | — |
| R2-LR | 1.0000 [1.0000; 1.0000], SD 0.0000 / 0.5843 [0.4831; 0.6854], SD 0.0000 | 1.0000 / 1.0000 / 1.0000 | 0.1786 | Không |
| R1-RF | — / 0.0000 [0.0000; 0.0000], SD 0.0000 | — / — / — | 0.1949 | — |
| R2-RF | 1.0000 [1.0000; 1.0000], SD 0.0000 / 0.5843 [0.4831; 0.6854], SD 0.0000 | 1.0000 / 1.0000 / 1.0000 | 0.1949 | Không |
| R1-GATv2 | 0.7778 [0.4444; 1.0000], SD — / 0.0337 [0.0150; 0.0562], SD 0.0584 | 0.7778 / — / — | 0.1649 | — |
| R2-GATv2 | 0.9937 [0.9786; 1.0000], SD 0.0107 / 0.5918 [0.4906; 0.6891], SD 0.0130 | 0.9615 / 1.0000 / 1.0000 | 0.1649 | Không |
| resolver | 1.0000 [1.0000; 1.0000], SD 0.0000 / 0.5843 [0.4831; 0.6854], SD 0.0000 | 1.0000 / 1.0000 / 1.0000 | — | — |

Quyết định GNN0: giữ resolver và vai trò gợi ý cho ML.

R2-GATv2 tăng coverage 0,75 điểm phần trăm, thấp hơn mức tăng tối thiểu 10 điểm. Dữ liệu dùng bậc và tỷ phần cạnh theo hệ thống vì thiếu thống kê lưu lượng caller–callee đo đồng nhất trên ba hệ thống.

## Bảng sản phẩm

| Nhiệm vụ | Phương pháp | Loại lỗi | Hệ thống | Đánh giá |
|---|---|---|---|---|
| GNN1 | P1 | 79,78% / 99,83% | 85,88% / 100% | Giữ v1 |
| GNN2 | P1 | 86,30% / 99,83% | 88,31% / 99,55% | Giữ v1 |
| GNN-P | max_z v1 | 0.7790 / 1.0000 | 0.7993 / 0.8673 | Giữ v1 |
| GNN0 | Resolver v2-rule | — | 1.0000 [1.0000; 1.0000], SD 0.0000 / 0.5843 [0.4831; 0.6854], SD 0.0000 | Giữ v1 |

## CPU và xác minh

- GNN-P lượt chính: 1329.30 giây CPU. GNN0: 16.59 giây CPU cho fit/chấm, chưa gồm chuẩn bị catalog.
- CPU đối chứng GNN-P: no_edge 1336.30 giây, shuffled 1450.83 giây, random_root 1432.75 giây.
- Logit GNN1 và GNN2 khớp chính xác sau hai lượt nạp độc lập checkpoint v1 trên ba ca development.
- Không tạo FREEZE_v2.json vì không có ứng viên qua cổng; FREEZE v1 giữ nguyên.
- 84 test trong `tests/` và `src/logrca/tests/` đều đạt. `/v3/` và `/v3/frozen.html` mở cùng pipeline Prompt D; `/v3/index.html` mở Workbench nạp log và dựng DKG.
- Không dùng tập kiểm tra độc lập.
