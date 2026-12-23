# Amendment hậu nghiệm cho đợt Hotel v4.3 đã dừng

Chỉ ghi nhận lịch sử đợt đã kết thúc; không sửa PROTOCOL_v4.3.md và không biến dữ liệu DEV thành holdout hợp lệ.

- Case 08: INVALID trước injection do runner đọc nhầm readiness path v4.2; không có fault workload, episode dữ liệu chính thức hay label.
- Reset sau lỗi: hai lần QC thất bại vì Prometheus port-forward chưa mở / helper gọi port-forward thiếu tham số. Theo log, chiến dịch dừng trước case 09.
- Case 09–25: NOT RUN.
- Ca hợp lệ mới từ đợt v4.3: 0. Theo mục tiêu N=20 gồm 7 ca cũ, còn thiếu 13 ca hợp lệ.
- Archive stop: `C:\Users\12050\LogRCA-data\hotel-v4.3\hotel-v4.3-final-stop.tar.gz`, 2,325,084 bytes, SHA-256 `b300dc25e36bc4c8ab991aef278ee04afc27a222f84bc65c94dcb8d3bd40b92c`; 91 entries, 77 regular files. Log ghi rõ archive không có label.
- Readiness archive (không phải ca holdout): `C:\Users\12050\LogRCA-data\hotel-v4.3\readiness-66903935.tar.gz`, 1,161,038 bytes, SHA-256 `1099cf902e13089a18dca0a1ba0888215fad422ac930c44efe2726be53ea0a14`; không có label.

Nguồn: `experiments/logrca-test-k8s/multi-system/NIGHT_LOG.md`, mục 327–330. Không sửa điều kiện dừng hoặc giao thức đã commit.
