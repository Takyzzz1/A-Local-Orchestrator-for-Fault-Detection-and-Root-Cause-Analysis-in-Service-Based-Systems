# Prompt I · Thí nghiệm bổ sung

FREEZE v1 giữ nguyên. Chưa có kết quả đối chứng đủ để đề xuất FREEZE v2.

## I1 · Cạnh kiến trúc

Đăng ký trước trong commit `988b4ce`. [Cạnh OB](../../data/arch_edges/ob.csv) và [cạnh TT](../../data/arch_edges/tt.csv) có nguồn theo từng dòng tại phiên bản công khai cố định. Đây là quan hệ tĩnh `documented`. Catalog sạch ghi nhận 11 nút OB và 64 nút TT, trong đó 11 và 35 nút có ít nhất một quan hệ được xác minh. Mã nguồn TT hiện tại có thể lệch bản triển khai RCAEval, nhất là backend lưu trữ. Giữ giao thức unknown nếu dòng nguồn chỉ cho biết dịch vụ đích.

| Hệ thống | Ca | Nút trung vị mỗi ca | Cạnh tĩnh canonical | Cạnh trung vị trước → sau | Ca có ít nhất một nạn nhân tới được trước → sau |
| --- | ---: | ---: | ---: | ---: | ---: |
| Online Boutique | 245 | 13 | 15 | 0 → 22 | 33/33 → 33/33 |
| Sock Shop | 245 | 21 | Giữ nguyên | 12 → 12 | 161/161 → 161/161 |
| Train Ticket | 245 | 70 | 88 | 0 → 88 | 35/35 → 35/35 |

Mẫu số chỉ gồm ca có nạn nhân ngoài gốc trong bộ nhãn development đã tạo. Phép chiếu dùng tất cả định danh của ca ánh xạ đến cùng tên canonical, nên 15 cạnh canonical OB có thể tạo 22 cạnh giữa các nút của ca. Với chính bộ nhãn cũ, kiểm tra có hướng và vô hướng cho cùng số ca tới được. K* giữ ở 2, với 567 cặp gốc–nạn nhân nối được theo chiều gọi trước và sau. Kiểm tra này không đủ để suy ra độ phủ nạn nhân mới vì nhãn cũ được tạo với điều kiện tới được trên đồ thị gốc. CPU kiểm tra topology 0,44 giây. [Số liệu](TOPOLOGY.json)

Chưa chạy lại GATv2 FULL, MLP và P1 trên cạnh bổ sung, kể cả TP. Chưa có Hit@1/AP, CI ghép cặp hay SD seed mới để so với mức giảm 0,0027 / 0,0024. Truyền tin có giá trị riêng hay không vẫn chưa xác định.

## I2 · Nhãn vai trò

Đăng ký trước trong commit `f46d2d3`. [Bảng đối chiếu](../../data/role_labels_v2.csv) gồm 89 dịch vụ canonical đã có nhãn, 2 bí danh có ánh xạ và 101 định danh giữ unknown. Trong 101 định danh, 25 khớp deployment của benchmark khác, 76 thuộc nhóm giám sát, probe, kho dữ liệu chưa có ánh xạ triển khai xác minh hoặc telemetry mơ hồ. Codex thực hiện đối chiếu từ hồ sơ cũ. Chưa có nhãn canonical mới, chưa hoàn thành hai lượt gán cách nhau và chưa chạy lại T0. Chưa đo CPU huấn luyện, accuracy, coverage, CI hay SD seed.

## I3 · Pilot độc lập

Đăng ký trước 40 episode trong commit `f46d2d3`. Kiểm tra chỉ đọc ghi nhận Docker Desktop Linux engine thiếu named pipe và Kubernetes chỉ có context `kind-logrca-capture` lưu sẵn. Máy có khoảng 6,46 GiB RAM khả dụng và 9,33 GiB ổ C lúc đo. Dừng trước thu dữ liệu: 0/40 ca, chưa chạy FREEZE v1, chưa có số đánh giá hay thời gian CPU thu pilot.

Kiểm thử mã nguồn: 94 test đạt trong 28,82 giây, có cảnh báo deprecation từ PyTorch/PyG.
