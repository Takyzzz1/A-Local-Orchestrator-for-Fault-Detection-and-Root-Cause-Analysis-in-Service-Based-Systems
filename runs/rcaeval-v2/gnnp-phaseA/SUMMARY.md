# GNN-P Giai đoạn A — kiểm toán nguồn nhãn

**Bước 0 được diễn giải lại thành bài toán dự báo.** AP 1,000 khi dùng chính cửa sổ muộn là hệ quả của định nghĩa nhãn. Đầu vào dự báo dùng cửa sổ sớm [0, +60) và neo trước tiêm; cửa sổ tạo nhãn bắt đầu ở +61 giây. Kiểm tra cutoff không phát hiện mẫu muộn trong các khung đầu vào. Vì vậy tiếp tục Bước 1–2 theo yêu cầu mới, với mục tiêu chính là các dịch vụ mới bị ảnh hưởng.

Giai đoạn A kiểm tra nguồn nhãn trước khi chạy đối chứng. Kiểm tra chỉ đọc Parquet gốc, đồ thị cấu trúc trước tiêm, metadata gốc đã dùng trong phát triển và `SPLITS.json` đã khóa. AP được tính bằng CPU. Không đọc hoặc giải mã tệp nhãn niêm phong.

**Nguồn nhãn.** Đây là nhãn proxy kết hợp đồ thị và metric. Đồ thị định nghĩa tập chấm: nút ngoài gốc thật, tới được theo chiều cạnh gọi, đủ metric trong cả bốn bin muộn. Graph không tự gán mọi nút reachable là dương. Với mỗi bin, lấy độ lệch chuẩn hóa tuyệt đối lớn nhất qua các kênh metric so với neo [−180, −60) giây. Nút là dương nếu có hai bin liên tiếp cùng đạt ≥3. Bốn bin: [61,91), [91,121), [121,151), [151,181) giây sau tiêm. Không có nhãn độc lập từ ghi chép sự cố hay quan sát người dùng. Nút không đủ dữ liệu bị loại khỏi mẫu số.

**Trùng đầu vào và nhãn.** Metric sớm và muộn có thể đến từ cùng chuỗi và dùng chung neo chuẩn hóa. Đầu vào dự kiến chỉ dùng khung [0, +60), còn cấu trúc và neo lấy trước tiêm. Các cửa sổ quan sát và tạo nhãn không giao nhau. Cần giữ gốc thật, mặt nạ reachable từ gốc thật và mặt nạ đủ metric muộn trong bộ chấm. Với gốc dự đoán, bộ dự đoán cần phát điểm trước khi thấy các mặt nạ đó.

**Phép áp ngược.** Trên cùng tập nút đủ điều kiện, tái dựng nhãn bằng điều kiện hai bin ≥3. So với hai điểm: (i) chính luật nhị phân và (ii) điểm liên tục là max qua các cặp bin liền kề của min hai z trong cặp. Điểm (ii) có đúng cùng biên quyết định tại 3. Đối chiếu thêm max z chỉ từ hai bin sớm 30 giây để phân biệt phép tái tạo nhãn muộn với tín hiệu thực sự sẵn có trước cutoff. AP theo ca lấy trung bình trên các ca có ít nhất một nút dương; AP gộp dùng mọi nút đủ điều kiện.

| Hệ thống | Ca đo được / tổng | Lượt nút dương / đủ đo | Tỷ lệ dương TB/ca đo được | AP luật muộn, gộp / theo ca | AP max z sớm, gộp / theo ca |
|---|---:|---:|---:|---:|---:|
| OB | 36/245 | 62/90 | 0,722 | 1,000 / 1,000 | 0,841 / 0,905 |
| SS | 202/245 | 287/448 | 0,646 | 1,000 / 1,000 | 0,924 / 0,974 |
| TT | 36/245 | 152/198 | 0,812 | 1,000 / 1,000 | 0,836 / 0,913 |
| Gộp | 274/735 | 501/736 | 0,678 | 1,000 / 1,000 | 0,881 / 0,955 |

Có **219 ca chứa nút dương** trong 274 ca đo được. Max z sớm cho điểm cao ngay trên tập nút được chọn bằng gốc thật và độ phủ muộn; đây là chẩn đoán proxy, chưa phải kết quả ở chế độ gốc dự đoán hay bằng chứng về đóng góp của đồ thị. Hash của `SPLITS.json` khớp bản khóa. Kết quả kiểm toán trên các val nội bộ của 14 fold được lưu ở bảng chi tiết.

[Số liệu kiểm toán](LABEL_RULE_AUDIT.json) · [Đặc tả temporal](../phase1-taxonomy/SPEC.json) · [Mã tạo nhãn](../../../scripts/prepare_rcaeval_temporal.py)

## Bước 1–2 — đối chứng dự báo trên CPU

Giữ fit/val theo SPLITS đã khóa. Cùng một mô hình được fit ở chế độ oracle rồi chấm với gốc oracle và gốc RF top-1 ngoài fit của đúng split. Mỗi ca chấm trên cùng tập nút đủ điều kiện, tách khỏi đầu vào; BFS xét hướng gọi xuôi và ngược. GATv2 flat L2, 3 seed và dừng sớm theo nhóm trong tập fit, không quét lưới. Với subset mới, chỉ xếp hạng nút chưa vượt ngưỡng sớm: max z < 3 ở [0, +60).

| Hệ thống | Ca có nút mới | Nút dương mới | Nút chưa bất thường sớm đủ đo |
|---|---:|---:|---:|
| OB | 12 | 14 | 31 |
| SS | 41 | 63 | 209 |
| TT | 13 | 19 | 36 |
| all | 66 | 96 | 276 |

Kiểm tra không tìm thấy nút hạ lưu thiếu toàn bộ metric sớm. Nhóm mới chiếm **96/501 (19.16%)** số dương. **Không đủ dữ liệu để kiểm tra đóng góp của đồ thị theo cổng đã đăng ký** (cần đồng thời ≥100 lượt nút dương mới và ≥5%). Các điểm của nhóm mới chỉ có tính mô tả.

Mỗi ô là trung bình qua fold của AP theo ca / AP gộp trong fold. AP theo ca lấy trên ca có nút dương và bỏ fold không có ca dương. Hai trục có overlap ca, báo riêng. Tỷ lệ dương trung bình theo ca, số lượt nút, cùng kết quả từng fold/hệ thống/seed nằm ở [BASELINES.csv](BASELINES.csv) và bảng tổng hợp [AGGREGATE.csv](AGGREGATE.csv).

| Phương pháp | Toàn bộ: oracle, họ lỗi | Toàn bộ: RF, họ lỗi | Toàn bộ: oracle, hệ thống | Toàn bộ: RF, hệ thống | Mới: oracle, họ lỗi | Mới: RF, họ lỗi | Mới: oracle, hệ thống | Mới: RF, hệ thống |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BFS xuôi | 0.920 / 0.751 | 0.899 / 0.725 | 0.914 / 0.791 | 0.914 / 0.783 | 0.940 / 0.412 | 0.898 / 0.362 | 0.891 / 0.496 | 0.891 / 0.496 |
| BFS ngược | 0.847 / 0.662 | 0.853 / 0.680 | 0.851 / 0.709 | 0.851 / 0.712 | 0.798 / 0.373 | 0.798 / 0.383 | 0.764 / 0.440 | 0.764 / 0.440 |
| Max z sớm | 0.965 / 0.883 | 0.965 / 0.883 | 0.971 / 0.931 | 0.971 / 0.931 | 0.970 / 0.811 | 0.970 / 0.811 | 0.962 / 0.831 | 0.962 / 0.831 |
| RF không cạnh | 0.973 / 0.942 | 0.972 / 0.935 | 0.972 / 0.926 | 0.972 / 0.933 | 0.964 / 0.848 | 0.964 / 0.831 | 0.931 / 0.790 | 0.931 / 0.790 |
| MLP không cạnh | 0.972 / 0.932 | 0.971 / 0.926 | 0.960 / 0.871 | 0.960 / 0.890 | 0.961 / 0.774 | 0.961 / 0.764 | 0.894 / 0.697 | 0.894 / 0.697 |
| GATv2 cạnh thật | 0.962 / 0.868 | 0.962 / 0.868 | 0.958 / 0.880 | 0.958 / 0.880 | 0.959 / 0.611 | 0.959 / 0.592 | 0.919 / 0.691 | 0.919 / 0.691 |
| GATv2 bỏ cạnh | 0.963 / 0.907 | 0.964 / 0.907 | 0.947 / 0.904 | 0.947 / 0.904 | 0.948 / 0.660 | 0.950 / 0.637 | 0.887 / 0.706 | 0.887 / 0.706 |
| GATv2 xáo giữ bậc | 0.946 / 0.836 | 0.948 / 0.842 | 0.933 / 0.858 | 0.933 / 0.857 | 0.933 / 0.592 | 0.934 / 0.583 | 0.888 / 0.678 | 0.888 / 0.678 |

Hiệu chỉnh bộ đếm dương ở 28 dòng bị tràn int8 bằng đối chiếu lại nhãn từ Parquet. AP, tỷ lệ dương trung bình theo ca và dự đoán giữ nguyên. MLP chạm giới hạn 200 vòng ở các fold có cảnh báo hội tụ.

**Cổng đồ thị không đạt.** Ngoài việc thiếu số lượt dương mới, GATv2 cạnh thật chỉ thắng max z sớm ở **1/14 fold** với cả hai chế độ gốc, chênh AP theo ca trung bình **−0,0179** (SD chênh theo seed **0,0184**). So với cạnh xáo, bản cạnh thật thắng **9/14 fold** ở cả hai chế độ, chênh **+0,0268** với gốc oracle và **+0,0254** với gốc RF. Tín hiệu so với xáo cạnh chưa đủ để khẳng định lợi ích của đồ thị. Hoàn tất **126 fit GATv2** trên CPU; mỗi fit được chấm với hai nguồn gốc.

[Chi tiết cổng, thắng theo fold và SD chênh lệch giữa seed](GRAPH_GATE.json) · [Độ phủ](NEW_IMPACT_COVERAGE.json) · [Đặc tả đã hash](PHASE_A_SPEC.json). Không giải mã nhãn niêm phong.
