# Vòng 2 · Hiệu chỉnh đích, kiểm kê span và xếp lại top-3

Thăm dò trên RCAEval đã dùng, theo [đăng ký trước](PREREG.md) tại `c7175db`. Hai trục dùng chung ca và được báo riêng. Các phần hiệu chỉnh và xếp lại dùng dự đoán theo split đã khóa và nhãn benchmark dev. Nhãn niêm phong vẫn nguyên vẹn.

## GNN1 · Ngưỡng theo hệ thống đích

Hiệu chỉnh chỉ dùng cửa sổ bình thường của 30% ca, chấm trên 70% ca còn lại của từng fold × hệ thống. Ngưỡng vòng 1 được áp lên đúng cùng tập 70%. Các ô ghi **FAR / recall / precision**. Do làm tròn 30% từng ô, có 513 ca chấm ở trục hệ thống và 509 ở trục họ lỗi.

| Trục giữ lại | Hệ thống | Mục tiêu | Ngưỡng hệ thống đích | Ngưỡng nội bộ vòng 1 |
|---|---|---:|---:|---:|
| Hệ thống | Tất cả | 5% | 8,58% / 68,62% / 88,89% | 17,93% / 78,75% / 81,45% |
| Hệ thống | Tất cả | 1% | 2,92% / 44,05% / 93,78% | 1,95% / 38,60% / 95,19% |
| Hệ thống | OB | 5% | 11,11% / 63,16% / 85,04% | 35,09% / 81,87% / 70,00% |
| Hệ thống | OB | 1% | 5,26% / 46,20% / 89,77% | 2,34% / 31,58% / 93,10% |
| Hệ thống | SS | 5% | 10,53% / 97,08% / 90,22% | 1,75% / 82,46% / 97,92% |
| Hệ thống | SS | 1% | 3,51% / 83,04% / 95,95% | 0,58% / 54,39% / 98,94% |
| Hệ thống | TT | 5% | 4,09% / 45,61% / 91,76% | 16,96% / 71,93% / 80,92% |
| Hệ thống | TT | 1% | 0,00% / 2,92% / 100,00% | 2,92% / 29,82% / 91,07% |
| Họ lỗi | Tất cả | 5% | 9,43% / 74,26% / 88,73% | 8,06% / 79,57% / 90,81% |
| Họ lỗi | Tất cả | 1% | 9,43% / 74,26% / 88,73% | 2,75% / 56,58% / 95,36% |
| Họ lỗi | OB | 5% | 11,76% / 71,18% / 85,82% | 12,35% / 82,35% / 86,96% |
| Họ lỗi | OB | 1% | 11,76% / 71,18% / 85,82% | 5,88% / 60,59% / 91,15% |
| Họ lỗi | SS | 5% | 5,88% / 82,94% / 93,38% | 2,35% / 85,88% / 97,33% |
| Họ lỗi | SS | 1% | 5,88% / 82,94% / 93,38% | 0,00% / 70,00% / 100,00% |
| Họ lỗi | TT | 5% | 10,65% / 68,64% / 86,57% | 9,47% / 70,41% / 88,15% |
| Họ lỗi | TT | 1% | 10,65% / 68,64% / 86,57% | 2,37% / 39,05% / 94,29% |

Ở trục hệ thống, mục tiêu 5% làm FAR giảm từ 17,93% xuống 8,58%, cùng lúc recall giảm từ 78,75% xuống 68,62%. Ở trục họ lỗi, từng ô hiệu chỉnh có ít hơn 20 cửa sổ bình thường. Cả hai mục tiêu cùng đòi hỏi không vượt điểm âm cao nhất nên cho cùng ngưỡng. FAR ngoài phần hiệu chỉnh vẫn vượt mục tiêu khi gộp theo trục. Ở TT trục hệ thống, ngưỡng 1% có 0 báo động giả và chỉ bắt 5/171 cửa sổ lỗi.

[Phân tập ca](GNN1_PARTITIONS.csv) · [Ngưỡng và mẫu số hiệu chỉnh](GNN1_TARGET_THRESHOLDS.csv) · [Điểm từng fold/hệ thống](GNN1_METRICS.csv)

## GNN2 · Độ phủ span

Các số là **số ca**, tính trên schema Parquet đã chuyển đổi. “Cặp đủ hai cửa sổ” yêu cầu nối cha–con khác dịch vụ, có thời lượng và mã trạng thái diễn giải được ở cả neo [−180,−60) và [0,60).

| Dataset | Hệ thống | Ca | Tệp span | Span có dòng trong [0,60) | Cặp gọi có thời lượng và trạng thái trong [0,60) | Cặp đủ hai cửa sổ |
|---|---|---:|---:|---:|---:|---:|
| RE1 | OB / SS / TT | 125 mỗi hệ thống | 0 | 0 | 0 | 0 |
| RE2 | OB | 90 | 90 | 90 | 90 | 90 |
| RE2 | SS | 90 | 0 | 0 | 0 | 0 |
| RE2 | TT | 90 | 90 | 90 | 0 | 0 |
| RE3 | OB | 30 | 30 | 30 | 30 | 30 |
| RE3 | SS | 30 | 13, đều rỗng | 0 | 0 | 0 |
| RE3 | TT | 30 | 30 | 30 | 0 | 0 |

Train Ticket có 120 ca có span và thời lượng sau tiêm, 119 ca nối được cặp cha–con khác dịch vụ. Các ca này thiếu mã trạng thái dùng được. Nhánh edge_attr chỉ có nguồn dữ liệu đủ trường ở Online Boutique. [Kiểm kê theo ca](SPAN_INVENTORY.csv)

## GNN2 · Đặc trưng cạnh từ span

Cả 120 ca Online Boutique có ít nhất một cặp đủ điều kiện khớp DKG trước tiêm. Chấm được 11 fold giữ lại họ lỗi. Fold giữ lại OB thiếu ca học có span đủ trường. Hai fold hệ thống còn lại thiếu ca chấm có span đủ trường. Mỗi ô là **Hit@1 / Hit@3 / MRR**. Các phương pháp mới lấy trung bình 3 seed; GATv2 lịch sử dùng checkpoint 60 epoch đã khóa.

| Phương pháp | Toàn bộ đủ dữ liệu · 120 ca | Delay · 15 ca | Loss · 15 ca |
|---|---:|---:|---:|
| GATv2 lịch sử | 0,8250 / 0,9250 / 0,8861 | 0,4667 / 0,6667 / 0,6300 | 0,4000 / 0,8000 / 0,6229 |
| GATv2 edge_attr thật | 0,8083 / 0,9389 / 0,8781 | 0,4667 / 0,8444 / 0,6589 | 0,4000 / 0,7778 / 0,6044 |
| GATv2 edge_attr xáo | 0,8056 / 0,9333 / 0,8744 | 0,4000 / 0,8667 / 0,6070 | 0,3778 / 0,7111 / 0,5895 |
| RF với đặc trưng cạnh gộp về nút | 0,8667 / 0,9694 / 0,9198 | 0,4222 / 0,9778 / 0,6759 | 0,7111 / 0,8667 / 0,8115 |

Edge_attr cạnh thật thắng **2/11 fold có điểm** trước mỗi đối chứng, tương ứng **2/14** theo cổng đã đăng ký. Trung bình đều theo fold, chênh Hit@1 là **−0,0017** so với bản lịch sử (SD giữa seed **0,0109**) và **−0,0024** so với bản xáo (SD **0,0164**). **Chưa đạt cổng.** Tín hiệu Hit@3 tăng ở delay và không đi kèm tăng Hit@1. Kết quả giới hạn ở phần Online Boutique có span đủ trường.

[Chi tiết trước fit](PREREG_EDGE_DETAILS.md) · [Độ phủ theo fold](EDGE_FOLD_COVERAGE.csv) · [Điểm theo fold, họ lỗi và seed](EDGE_METRICS.csv) · [Cổng](EDGE_GATE.json)

## GNN2 · Xếp lại top-3 theo max z sớm

| Trục giữ lại | Hệ thống | Ca | Sửa | Hỏng | Hit@1 cũ → mới |
|---|---|---:|---:|---:|---:|
| Hệ thống | Tất cả | 735 | 54 | 61 | 0,7986 → 0,7891 |
| Hệ thống | OB | 245 | 25 | 13 | 0,7714 → 0,8204 |
| Hệ thống | SS | 245 | 9 | 13 | 0,9306 → 0,9143 |
| Hệ thống | TT | 245 | 20 | 35 | 0,6939 → 0,6327 |
| Họ lỗi | Tất cả | 735 | 45 | 51 | 0,8095 → 0,8014 |
| Họ lỗi | OB | 245 | 23 | 12 | 0,7837 → 0,8286 |
| Họ lỗi | SS | 245 | 10 | 15 | 0,9265 → 0,9061 |
| Họ lỗi | TT | 245 | 12 | 24 | 0,7184 → 0,6694 |

Chỉ 5/14 fold có số sửa lớn hơn số hỏng. Quy tắc không đạt cổng đưa vào ứng dụng. [Điểm từng fold/hệ thống](GNN2_TOP3_METRICS.csv)
