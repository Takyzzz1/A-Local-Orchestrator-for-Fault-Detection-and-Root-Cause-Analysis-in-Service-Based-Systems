# Hiệu chỉnh GNN1 và phối hợp xếp hạng GNN2

Thăm dò trên RCAEval đã dùng, theo [giao thức đăng ký trước](PREREG.md), commit `c7e92db`. Hiệu chỉnh và chọn trọng số trên val nội bộ, chấm trên phần ngoài fold theo đúng ID đã khóa. Hai trục dùng chung 735 ca và được báo riêng. Lượt này chỉ suy luận, không đọc nhãn niêm phong.

## GNN1

Các ô là **FAR / recall / precision** tính từ tổng số dự đoán ở mỗi lát. Mỗi trục có 735 cửa sổ âm và 735 cửa sổ lỗi, mỗi hệ thống 245 cặp.

| Trục giữ lại | Hệ thống | Mục tiêu 5% | Mục tiêu 1% |
|---|---|---:|---:|
| Hệ thống | Tất cả | 17,96% / 80,54% / 81,77% | 1,77% / 39,46% / 95,71% |
| Hệ thống | OB | 36,33% / 84,90% / 70,03% | 1,63% / 30,61% / 94,94% |
| Hệ thống | SS | 1,22% / 82,04% / 98,53% | 0,41% / 55,51% / 99,27% |
| Hệ thống | TT | 16,33% / 74,69% / 82,06% | 3,27% / 32,24% / 90,80% |
| Họ lỗi | Tất cả | 8,30% / 80,68% / 90,67% | 2,59% / 57,28% / 95,68% |
| Họ lỗi | OB | 11,02% / 84,08% / 88,41% | 5,31% / 61,63% / 92,07% |
| Họ lỗi | SS | 4,08% / 86,53% / 95,50% | 0,82% / 71,02% / 98,86% |
| Họ lỗi | TT | 9,80% / 71,43% / 87,94% | 1,63% / 39,18% / 96,00% |

Val nội bộ đạt cả hai giới hạn theo thiết kế. FAR ngoài fold vượt mục tiêu ở cả hai trục. CLI mặc định dùng ngưỡng mục tiêu 5% của fold, với tùy chọn `--far-target 1` hoặc `--fault-threshold`. [Ngưỡng và FAR nội bộ](GNN1_THRESHOLDS.json) · [FAR, recall và precision từng fold/hệ thống](GNN1_METRICS.csv)

## GNN2 · Chẩn đoán đã có

| Họ lỗi | Hàng xóm trực tiếp | Hai bước | Xa hơn / không nối | Tổng |
|---|---:|---:|---:|---:|
| delay | 30 | 30 | 97 | 157 |
| disk | 0 | 0 | 4 | 4 |
| f1 | 0 | 4 | 0 | 4 |
| f5 | 0 | 0 | 3 | 3 |
| loss | 38 | 32 | 67 | 137 |
| Tổng | 68 | 66 | 171 | 305 |

Đây là 305 lượt RF sai hoặc đồng hạng làm giảm Hit@1, thuộc 111 ca duy nhất của chẩn đoán Phần 0.

| Tùy chọn | Bật / tắt, Hit@1 ± SD seed | Fold bật thắng |
|---|---:|---:|
| ONSET bật | 0,7649 ± 0,0069 / 0,8043 ± 0,0072, so với bản lịch sử có nhiều thay đổi đồng thời | 2/14 |
| CẠNH_HOST tắt vì thiếu ánh xạ pod–host tại cutoff | — / 0,7649 ± 0,0069 | — |
| Pretraining bật ở bản transfer | 0,7558 ± 0,0033 / 0,7649 ± 0,0069 | 3/14 |

[Tóm tắt chẩn đoán](../SUMMARY.md)

## GNN2 · Khi gốc thật đứng hạng 2–3

Chênh z là trung vị của max robust z sớm **top-1 trừ gốc thật**, giữ z chưa cắt. Onset so theo bin 15 giây, chỉ đếm khi cả hai dịch vụ vượt ngưỡng. Vai trò lấy từ v2-rule. Hai trục không có lượt được chọn nào đồng hạng ở điểm top-1 hoặc ở điểm gốc.

| Trục giữ lại | Hệ thống | Lượt | Chênh z | Onset top-1 sớm / bằng / muộn | Trực tiếp / 2 bước / xa | Cùng vai trò |
|---|---|---:|---:|---:|---:|---:|
| Hệ thống | Tất cả | 84 | −1.816,55 | 23 / 47 / 13 | 14 / 10 / 60 | 48 |
| Hệ thống | OB | 39 | −1.231,59 | 9 / 21 / 8 | 3 / 4 / 32 | 23 |
| Hệ thống | SS | 14 | −5.927,03 | 6 / 8 / 0 | 10 / 4 / 0 | 7 |
| Hệ thống | TT | 31 | −1.968,27 | 8 / 18 / 5 | 1 / 2 / 28 | 18 |
| Họ lỗi | Tất cả | 78 | −1.406,20 | 22 / 39 / 17 | 14 / 9 / 55 | 41 |
| Họ lỗi | OB | 38 | −1.406,20 | 9 / 18 / 11 | 2 / 3 / 33 | 21 |
| Họ lỗi | SS | 16 | −5.179,70 | 6 / 9 / 1 | 10 / 4 / 2 | 10 |
| Họ lỗi | TT | 24 | −16,85 | 7 / 12 / 5 | 2 / 2 / 20 | 10 |

Gốc thật có max z cao hơn ở trung vị trên cả hai trục. Cặp vai trò thường gặp là business → business (48/84 và 41/78, theo thứ tự top-1 → gốc thật), tiếp theo là edge-api → business (25/84 và 27/78). Đa số lượt OB và TT xa hơn hai bước hoặc không nối, còn các lượt SS chủ yếu gần gốc. [Chi tiết từng lượt, chiều gọi và vai trò](GNN2_RANK_2_3.csv)

## GNN2 · Phối hợp hạng

Mỗi ô là **Hit@1 / Hit@3 / MRR**, gộp theo số ca trong từng trục.

| Phương pháp | Giữ lại hệ thống | Giữ lại họ lỗi |
|---|---:|---:|
| RF | 0,8143 / 0,9306 / 0,8783 | 0,8531 / 0,9558 / 0,9071 |
| GATv2 cạnh thật | 0,7986 / 0,9129 / 0,8646 | 0,8095 / 0,9156 / 0,8715 |
| Hybrid cạnh thật | 0,8229 / 0,9268 / 0,8842 | 0,8537 / 0,9512 / 0,9056 |
| Hybrid cạnh xáo | 0,8272 / 0,9327 / 0,8869 | 0,8551 / 0,9565 / 0,9088 |

Hybrid cạnh thật thắng RF **4/14 fold**, chênh Hit@1 trung bình **+0,0078**, SD **0,0227**. So với hybrid cạnh xáo, thắng **2/14 fold**, chênh **−0,0015**, SD **0,0049**. **Chưa có bằng chứng phần GNN đóng góp theo cổng đã đăng ký.** Trọng số GATv2 0,25 được chọn ở 9 fold với cạnh thật và 13 fold với cạnh xáo. Các fold còn lại chọn 0,50.

[Hit@1, Hit@3 và MRR từng fold/hệ thống](GNN2_METRICS.csv) · [Trọng số và điểm chọn nội bộ](GNN2_WEIGHTS.json) · [Cổng](GNN2_GATE.json)
