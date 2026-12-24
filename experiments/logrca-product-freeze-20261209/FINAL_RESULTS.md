# Prompt C · Ngưỡng sản phẩm và đóng băng trên development

## Phạm vi đánh giá RCAEval

Kiểm tra ID được đăng ký trước tại `55e0bac`. Hai danh mục outer của `phase1-temporal` và `phase1-taxonomy` có cùng 735 ID duy nhất. Hợp ID `fit` và `val` từ `SPLITS.json` tái dựng tập refit Prompt C. **Giao nhau 735/735 ID**. Bước mở danh mục outer đã bị hủy tại `3aee096` vì dự án không có tập kiểm tra RCAEval độc lập. Toàn bộ RCAEval được dùng cho development, đánh giá bằng kiểm định chéo giữ riêng theo hệ thống (3 fold) và theo loại lỗi (11 fold).

| Nguồn | Online Boutique | Sock Shop | Train Ticket | Tổng |
|---|---:|---:|---:|---:|
| RE1 | 125 | 125 | 125 | 375 |
| RE2 | 90 | 90 | 90 | 270 |
| RE3 | 30 | 30 | 30 | 90 |
| **Tổng** | **245** | **245** | **245** | **735** |

Kiểm tra chỉ dùng ID, thông tin thành viên split và trường nguồn/hệ thống của chỉ mục. Phụ lục chỉ dùng điểm, dự đoán và nhãn dẫn xuất đã lưu từ development. Dữ liệu niêm phong vẫn nguyên trạng.

Chọn P1 cho GNN1 và GNN2, max_z sớm cho GNN-P, resolver v2-rule cho GNN0. Ngưỡng và temperature được fit trên OOF development. GNN1 chấm đúng cả hai cửa sổ của ca. GNN-P chấm đúng tất cả quyết định dịch vụ–horizon có nhãn trong ca; ca thiếu toàn bộ nhãn muộn không vào mẫu số accuracy/coverage. Số ca chấm lặp giữa các fold và seed; các kết quả này chưa được xác nhận độc lập.

## Risk–coverage trên val · tham chiếu Prompt C ban đầu

| Nhiệm vụ / trục | Ca duy nhất đủ chấm | Lượt đủ chấm / tổng lượt | Accuracy ca trả lời | Coverage | Lượt fold–seed dưới 0,70 | Lượt abstain tất cả | ECE trước | ECE sau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fault/fault_type | 466 | 4725 / 4725 | 0.7978 | 0.9983 | 0 | 0 | 0.0360 | 0.0402 |
| fault/system | 221 | 885 / 885 | 0.8588 | 1.0000 | 0 | 0 | 0.0406 | 0.0383 |
| impact/fault_type | 100 | 1200 / 4725 | — | 0.0000 | 0 | 33 | 0.0943 | 0.0960 |
| impact/system | 62 | 213 / 885 | — | 0.0000 | 0 | 9 | 0.1731 | 0.0829 |
| role/system | 89 | 89 / 89 | 1.0000 | 0.5843 | 0 | 0 | — | 0.1249 |
| root/fault_type | 466 | 4725 / 4725 | 0.8630 | 0.9983 | 0 | 0 | 0.0745 | 0.0765 |
| root/system | 221 | 885 / 885 | 0.8831 | 0.9955 | 0 | 0 | 0.0761 | 0.0770 |

ECE là trung bình trọng số theo số điểm chấm của từng fold. Đơn vị ECE là cửa sổ cho GNN1, ứng viên top-1 theo ca cho GNN2, dịch vụ–horizon có nhãn cho GNN-P và dịch vụ cho resolver. Resolver không phát xác suất thô nên ECE trước và temperature là N/A; độ tin cậy là tần suất đúng theo tier được làm trơn. Mục tiêu 0,70 được áp khi chọn ngưỡng trên fit; mọi lượt val dưới 0,70 được giữ nguyên trong bảng và tệp CAL.

| Phạm vi | Tối thiểu / tối đa ngưỡng fit hữu hạn | Tối thiểu / tối đa temperature |
|---|---|---|
| fault/fault_type | 0.5001 / 0.5074 | 0.8588 / 0.9459 |
| fault/system | 0.5001 / 0.5035 | 0.8540 / 0.9565 |
| impact/fault_type | — | 0.6568 / 1.1436 |
| impact/system | — | 0.6337 / 54.5978 |
| role/system | 0.2000 / 0.9500 | — |
| root/fault_type | 0.1306 / 0.2306 | 0.9382 / 1.1918 |
| root/system | 0.1442 / 0.3144 | 0.9459 / 1.0859 |

## Độ ổn định GNN2 Corpus B

| Phương pháp | 1305 | 1306 | 1307 | SD |
|---|---:|---:|---:|---:|
| P1 | 0.8200 | 0.9467 | 0.8133 | 0.0751 |

## Cổng nghiên cứu và checkpoint

P1 GNN2 vượt RF_full trên hai trục dev với CI dương. Bỏ cạnh chỉ làm giảm Hit@1 0,0027 và 0,0024, dưới một nửa mức tăng. Đối chứng này phù hợp với giá trị của đặc trưng sẵn có, gồm random walk, và phối hợp điểm. Kết quả chưa xác định riêng tỷ trọng do random walk so với telemetry và RF, và chưa chứng minh giá trị riêng của truyền tin.

| Nhiệm vụ | Phương pháp | Seed | L / K / alpha | Temperature ban đầu | Ngưỡng ban đầu |
|---|---|---:|---|---:|---:|
| fault | P1/real | 1305 | 6 / 4 / 0.15 | 0.8834 | 0.5013 |
| root | P1/real | 1305 | 6 / 3 / 0.15 | 1.0193 | 0.1751 |
| impact | max_z | — | — | 0.9469 | — |
| role | v2-rule | — | — | — | 0.5000 |

GNN1/GNN2 đã refit GATv2, MLP, RF và SVD trên 735 ca dev, cùng P1 học từ các nguồn OOF dev. Checkpoint được nạp lại và đối chiếu logit trên ba ca dev. GNN-P lưu điểm cắt max_z và bộ hiệu chỉnh theo cặp. GNN0 lưu bảng tier cùng mã resolver được khóa theo hash.

## Bảng sản phẩm sau phụ lục

Mỗi ô ghi accuracy trên đơn vị được trả lời / coverage. Ngưỡng chọn trên fit, điểm tính trên val. GNN-P chấm từng cặp dịch vụ–horizon có nhãn thuộc nhóm chưa bất thường sớm đã đăng ký. GNN1/GNN2 chấm theo ca và GNN0 chấm theo dịch vụ.

| Nhiệm vụ | Phương pháp và trạng thái | Giữ riêng loại lỗi | Giữ riêng hệ thống |
|---|---|---:|---:|
| GNN1 | P1 · chính, đã khóa | 79,78% / 99,83% | 85,88% / 100% |
| GNN1 | P3-Dense · so sánh, chưa hiệu chỉnh hoặc khóa | — | — |
| GNN2 | P1 · chính, đã khóa | 86,30% / 99,83% | 88,31% / 99,55% |
| GNN2 | P3-Dense · so sánh trên dev, chưa khóa | 82,50% / 100% | 85,31% / 100% |
| GNN-P | max_z sớm · chính, đã khóa | 77,90% / 100% | 79,93% / 86,73% |
| GNN-P | P3-Dense · so sánh trên dev, chưa khóa | 81,06% / 99,52% | 77,31% / 88,40% |
| GNN0 | Resolver v2-rule · chính, đã khóa | — | 100% / 58,43% |

max_z sớm trả lời 5.226/5.226 lượt cặp trên trục loại lỗi và 882/1.017 trên trục hệ thống. Các lượt cặp có lặp giữa fold và seed. Fold giữ riêng Sock Shop abstain toàn bộ. Bộ hiệu chỉnh phát hành dùng 813 cặp từ 159 ca dev có nhãn đủ điều kiện, temperature 0,8767, ngưỡng 0,5000, accuracy fit 74,54% và coverage fit 100%.

P3-Dense GNN2 và GNN-P đã hiệu chỉnh đủ 42 lượt fold–seed mỗi nhiệm vụ. Head dùng logit nguồn OOF đã lưu. Trong mỗi block OOF phần fit, nhóm hệ thống × loại lỗi được tách khi fit head tạm để tạo điểm hiệu chỉnh. Điểm val lấy từ đúng đầu ra P3-Dense Prompt B. ECE GNN2 trước/sau là 0,0960/0,1187 theo loại lỗi và 0,1634/0,1127 theo hệ thống. ECE GNN-P lần lượt là 0,0687/0,0905 và 0,1139/0,1415.

### Phần đóng băng P3-Dense còn thiếu

Các đầu ra development đã lưu cho GNN1 chỉ chứa điểm theo slot, thiếu bảng mục tiêu slot tách riêng dùng được cho hiệu chỉnh và refit theo quy định truy cập hiện tại. Với GNN2/GNN-P, các điểm nguồn có sẵn là logit theo fold. Chưa có đủ bộ sinh logit P3-Dense fit trên toàn bộ dev, gồm head nguồn lan truyền dùng trong cả hai cấu hình ghép, để xác minh suy luận cho ca mới. `FREEZE.json` ghi trạng thái đối chứng và hash kết quả hiệu chỉnh đã lưu. Chưa có checkpoint P3-Dense được xác nhận phát hành.

**Cập nhật tại Prompt D:** Trạng thái trên mô tả lúc kết thúc Prompt C. P3-Dense cho GNN2 và GNN-P sau đó đã refit đủ trên development, nạp lại và đối chiếu logit trên ba ca dev, và được ghi trong `FREEZE.json` với vai trò so sánh thăm dò. GNN1 Dense chỉ giữ AUC Prompt B 0,9588 theo loại lỗi và 0,9812 theo hệ thống. [Đo thời gian CPU](../../PERF.md)

## Giới hạn

Chưa có xác nhận trên tập độc lập. Corpus B holdout đã mở trước đây và chỉ dùng làm tham chiếu lịch sử. Accuracy GNN-P dùng cặp dịch vụ–horizon có nhãn và đủ điều kiện, nên phụ thuộc tập cặp được gán nhãn. Bảng đúng toàn ca phía trên giữ làm tham chiếu.

### Tệp cập nhật trong phụ lục

- Thuật ngữ và giao thức hiện hành: `PREREG_PROMPT_C.md`, `PREREG_PROMPT_C_AMEND.md`, `FINAL_RESULTS.md`, `PROJECT_STATE.md`, `runs/rcaeval-v2/holdout-final/STATUS.md`, `scripts/report_prompt_c.py`.
- Hiệu chỉnh và xác minh: `scripts/calibrate_prompt_c_impact_pairs.py`, `scripts/calibrate_prompt_c_dense_dev.py`, `IMPACT_PAIR_CALIBRATION.json`, `P3-DENSE-DEV-{root,impact}.json`, `FREEZE.json` và các tệp SHA-256 tương ứng.

Giao thức đã niêm phong, lịch sử kiểm toán và mã trường split trên đĩa được giữ để đối chiếu với các checksum cũ. Thuật ngữ hiện hành cho danh mục RCAEval là danh mục outer development.
