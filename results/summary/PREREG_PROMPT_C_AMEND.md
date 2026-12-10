# Phụ lục Prompt C · Kiểm tra ID và hiệu chỉnh sản phẩm

## 1. Kiểm tra ID trước khi quyết định phạm vi

Chiếu `case` và cờ thành viên `partition` từ `runs/rcaeval-v2/phase1-temporal/FOLDS.csv`. Hợp nhất ID chấm outer qua hai trục, đối chiếu danh mục outer ở `phase1-taxonomy/FOLDS.csv`. Tái dựng danh sách ID refit từ hợp `fit` và `val` của `gnn12-phaseA/SPLITS.json`, nguồn cấp ID cho cache Prompt C, và đối chiếu số lượng với `FREEZE.json`. Dùng bảng chỉ mục `TIMING_METADATA.csv` chiếu đúng ba cột `case`, `dataset`, `system` để đếm theo RE1/RE2/RE3 và hệ thống. Nếu có giao nhau, hủy bước đánh giá độc lập. Nếu danh mục thiếu hoặc không khớp, dừng để báo cáo.

## 2. P3-Dense làm đối chứng sản phẩm

Dùng đặc tả P3-Dense của Prompt B và khóa nguồn đầu vào theo từng nhiệm vụ. Chọn ngưỡng accuracy tối thiểu 0,70 trên ca được trả lời và fit temperature bằng logit OOF lồng trong tập fit. Báo accuracy, coverage và ECE trước/sau trên val theo hai trục. Refit trên toàn bộ dev, học lớp fusion từ dự đoán nguồn OOF, lưu checkpoint và SHA-256. Thêm từng mục vào `FREEZE.json` với `role = "comparison"` khi đủ toàn bộ thành phần.

## 3. Đơn vị sản phẩm GNN-P

Hiệu chỉnh lại max_z sớm theo từng cặp dịch vụ–horizon có nhãn đủ điều kiện theo đặc tả GNN-P hiện hành, dùng cùng split. Chọn ngưỡng trên fit để tối đa coverage với accuracy ≥ 0,70 bằng quy tắc hòa điểm hiện hành. Báo accuracy và coverage trên val riêng từng trục, giữ bảng đúng toàn ca để tham khảo. Áp cùng đơn vị cho P3-Dense GNN-P. Sau khi cập nhật `FINAL_RESULTS.md`, dừng trước Prompt D.

## 4. Quyết định sau đối chiếu ID

Hủy vĩnh viễn bước mở danh mục RCAEval trong Prompt C: danh mục outer trùng 735/735 ID với tập refit, nên không có tập kiểm tra độc lập. Không đọc nhãn hay telemetry từ danh mục outer. Toàn bộ RCAEval được dùng cho development, đánh giá bằng kiểm định chéo giữ riêng theo hệ thống (3 fold) và theo loại lỗi (11 fold). Dùng các đầu ra development đã lưu để tiếp tục mục 2–3. Giữ nguyên tên trường lịch sử của split trên đĩa để bảo toàn tương thích và SHA-256. Corpus B holdout đã mở trước đây chỉ là tham chiếu lịch sử. Dừng trước Prompt D.
