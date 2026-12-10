# Phân loại vai trò L1 bằng tên và metadata triển khai

## Giao thức

RCAEval dev gồm 89 dịch vụ thuộc ba hệ thống. Quy tắc tên v1 được đóng băng trước khi chấm external-1, gồm 85 dịch vụ thuộc sáu hệ thống. Sau khi chốt kết quả v1, external-1 trở thành tập phát triển của v2. Hai ứng viên v2 dùng RCAEval dev và external-1 để phát triển. External-2 gồm 70 dịch vụ thuộc năm hệ thống khác, với phiếu nhãn đã duyệt và đóng băng trước khi phát triển ứng viên. V1, v2-rule và v2-llm mỗi phương pháp chấm external-2 một lần sau khi khóa cả hai ứng viên. Các lát cắt bỏ ca mơ hồ hoặc trùng tên dùng lại bộ dự đoán đã lưu. Holdout RCAEval vẫn niêm phong.

V2-rule dùng bốn tầng theo thứ tự: khớp duy nhất của v1, metadata manifest, từ khóa vai trò, rồi mặc định `business` có cờ tin cậy thấp. V2-llm là Qwen2.5-3B-Instruct-Q4_K_M chạy tại chỗ, zero-shot, temperature 0, cùng tên và metadata công khai. Prompt cố định không chứa ví dụ từ tập phát triển.

| Mốc khóa | Git commit | SHA-256 |
|---|---|---|
| Quy tắc v1 | `657455f7caa8ff3ee3f14b30ff4710dc701591a3` | `907634b50abaadca34eeb36e4f0885adc6d4ae38254d98b9f6acb9e290a8752e` |
| Nhãn external-1 | `929c44e75c5ba8e71ac9c0a82ae09f88a9b62ad5` | `00c8c3ab3a2bcd17b65d93bbbbc18c6e7ebb871c20cff5f8175321a66888b561` |
| Nhãn external-2 | `b535e95a6104899ad206facbb67a194d6377c32a` | `def15234fb10e2c2b7b8ada7365ef63a93279c9fab190276c4b3f6794c8b7456` |
| Manifest khóa hai ứng viên | `8937d1f7492e0be40a7139e33b4f6a60f2b25301` | `d07a499d43c2bb210761e92d37bab5c71c0d64616d17051e14cf354c5be0b527` |

Manifest khóa ghi hash từng tệp code, ánh xạ, prompt, trọng số và runtime. [Manifest khóa v2](../../runs/rcaeval-v2/name-rule-v2-dev/FROZEN_V2.json)

## Kết quả

Accuracy và macro-F1 tính `unknown` là dự đoán hụt. Độ đúng sau gán chỉ tính trên phần được gán. Điểm dev và external-1 có thể lạc quan đối với v2.

| Tập | Phương pháp | Độ phủ | Đúng sau gán | Accuracy | Macro-F1 L1 |
|---|---|---:|---:|---:|---:|
| RCAEval dev, 89 | V1 theo logic hybrid dev¹ | 85,39% | 97,37% | 83,15% | 0,9120 |
| | V2-rule | 100,00% | 95,51% | 95,51% | 0,8803 |
| | V2-llm | 24,72% | 100,00% | 24,72% | 0,1467 |
| External-1, 85 | V1 | 35,29% | 96,67% | 34,12% | 0,5132 |
| | V2-rule | 100,00% | 92,94% | 92,94% | 0,8775 |
| | V2-llm | 15,29% | 69,23% | 10,59% | 0,0789 |
| External-2, 70 | V1 | 47,14% | 96,97% | 45,71% | 0,6087 |
| | V2-rule | 100,00% | 91,43% | 91,43% | 0,8327 |
| | V2-llm | 14,29% | 100,00% | 14,29% | 0,0952 |

¹ Trong kết quả hybrid đã lưu, nhánh RF không gán thêm ca nào nên 76 dự đoán được gán đều đến từ quy tắc tên. [Hybrid dev](../../runs/rcaeval-v2/gnn0-teacher-dev/HYBRID_L1_SUMMARY.csv) · [Hai ứng viên trên dev](../../runs/rcaeval-v2/name-rule-v2-dev/DEV_RESULTS.md) · [External-1](../../runs/rcaeval-v2/name-rule-external/RESULTS_v1.md) · [External-2](../../runs/rcaeval-v2/name-rule-external-2/RESULTS_v2.md)

## Khoảng 95% trên external-2

| Chỉ số | Phương pháp | Điểm | Bootstrap theo hệ thống |
|---|---|---:|---:|
| Accuracy | V1 | 45,71% | 35,29–61,11% |
| | V2-rule | 91,43% | 81,03–98,78% |
| Đúng sau gán | V1 | 96,97% | 91,43–100,00% |
| | V2-rule | 91,43% | 81,03–98,78% |
| Macro-F1 L1 | V1 | 0,6087 | 0,3390–0,7577 |
| | V2-rule | 0,8327 | 0,5372–0,9962 |

Khoảng chính dùng bootstrap ghép cặp theo hệ thống. Mỗi lần lấy mẫu lại 5 cụm có hoàn lại, dùng cùng các cụm cho hai quy tắc rồi tính điểm gộp. Macro-F1 được tính trên các lớp tham chiếu hiện diện trong mẫu. Chạy 10.000 lần với seed 67129. [Số liệu và thiết lập lấy mẫu](../../runs/rcaeval-v2/name-rule-external-2/POST_EVAL_STATISTICS.json)

V2-rule tăng **45,71 điểm phần trăm accuracy** so với v1, với khoảng 95% **[+26,92, +57,73]**. Macro-F1 tăng **0,2240** với khoảng **[+0,0574, +0,4136]**. Kết quả cho thấy cải thiện trên external-2, nhưng mức cải thiện macro-F1 chưa xác định chính xác với 5 hệ thống. Khi độ phủ tăng từ **47,14% lên 100%**, độ đúng trên phần đã gán giảm **5,54 điểm phần trăm**. Khoảng **[−18,97, +4,35]** chứa 0, nên mức giảm quan sát được chưa chắc chắn. Hai tỷ lệ đúng sau gán áp dụng cho hai tập dịch vụ được gán khác nhau.

## Tier và chẩn đoán

V2-rule đúng **48/49 (97,96%)** ở T1–T3 gộp và **16/21 (76,19%)** ở T4. Năm ca T4 đều được gán `business`.

| Hệ thống | Dịch vụ | L1 đã duyệt |
|---|---|---|
| Stan's Robot Shop | `user` | security |
| Stan's Robot Shop | `web` | edge-api |
| FTGO | `zookeeper` | support |
| FTGO | `cdc-service` | messaging |
| FTGO | `dynamodblocal` | data |

Bốn ca `zookeeper`, `dynamodblocal`, `cdc-service` và `web` lọt qua T2 và T3. Chúng cho thấy khoảng trống trong việc nhận diện thành phần điều phối, datastore, vận chuyển sự kiện và frontend từ metadata triển khai. Tên `user` có thể chỉ vai trò nghiệp vụ hoặc bảo mật. Một hướng cho v3 là mở rộng ánh xạ T2. Nếu triển khai, v3 cần được đánh giá trên một external-3 độc lập.

Trong 60 ca `unknown` của v2-llm, **60** là nhãn do mô hình chủ động trả về và qua kiểm tra schema, **0** ca do parse hoặc định dạng và **0** ca nguyên nhân khác. Nhật ký ghi 59 ca T4 và 1 ca T3. Model 3B chạy tại chỗ với prompt này quá thận trọng cho nhiệm vụ: nó gán đúng cả 10 ca đã nhận nhưng chỉ bao phủ 14,29% danh mục. [Nhật ký dự đoán](../../runs/rcaeval-v2/name-rule-external-2/EVALUATION_v2_JOURNAL.jsonl)

## Kết quả âm và giới hạn

Khi che tên, GNN0 chưa chứng minh được tín hiệu vai trò vượt mốc ngẫu nhiên. Ở P2, GATv2 với cạnh thật đạt macro-F1 L1 **0,262** và **0,281**, cao hơn trung bình ngẫu nhiên **0,198** nhưng vẫn nằm trong khoảng mô phỏng 95% **0,115–0,326**. Ở L2, cả hai thấp hơn trung bình ngẫu nhiên. Cạnh thật cũng chưa chứng minh được lợi ích so với bỏ cạnh và xáo cạnh. Trên các hệ thống external-2 chưa dùng để phát triển, v2-rule dùng tên và metadata manifest đạt **91,43% accuracy** tổng thể và **97,96%** ở T1–T3. [Đối chứng GNN0](../../runs/rcaeval-v2/gnn0-teacher-dev/P2_COMPARISON.csv)

Người duyệt nhãn đã từng thấy regex. Nhãn ngoài do LLM đề xuất dựa trên mã nguồn và manifest, sau đó người dùng duyệt. External-2 chỉ có 70 dịch vụ trong 5 hệ thống, và các dịch vụ cùng hệ thống có thể phụ thuộc nhau. Với 5 cụm, bootstrap cũng chỉ cho mức bất định sơ bộ. Kết quả LLM giới hạn ở một model 3B chạy tại chỗ với prompt đã khóa. Các danh mục ngoài có tên và manifest; đánh giá GNN0 trên hệ thống mới cần thêm trace và metric.

### Phụ lục: khoảng theo dịch vụ

Wilson theo dịch vụ cho accuracy là 34,57–57,30% (v1) và 82,53–96,01% (v2-rule). Với macro-F1, Wilson trên Jaccard từng lớp, hiệu chỉnh Bonferroni rồi đổi sang F1 cho khoảng 0,2490–0,8859 (v1) và 0,4637–0,9762 (v2-rule). Các khoảng này giả định dịch vụ độc lập và không dùng làm khoảng chính. [Số liệu tái lập](../../runs/rcaeval-v2/name-rule-external-2/POST_EVAL_STATISTICS.json)
