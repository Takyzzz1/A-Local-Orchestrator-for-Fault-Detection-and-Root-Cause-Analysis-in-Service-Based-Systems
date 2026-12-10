# LogRCA · Đánh giá ứng dụng GATv2

Kết quả thăm dò trên RCAEval đã dùng để chọn mô hình. Dùng phép chia khóa của từng nhiệm vụ và ghi dự đoán trước khi ghép nhãn. GNN1/GNN2/GNN-P chấm trên val nội bộ của 14 fold, sau khi bỏ hệ thống hoặc họ lỗi theo split. Hai trục dùng chung ca. Bảng mô tả bên dưới lấy trung bình các lượt fold.

| Nhiệm vụ | Cấu hình | Cạnh thật | Bỏ cạnh | Xáo giữ bậc | Thật − xáo | Mốc tham khảo |
|---|---|---:|---:|---:|---:|---|
| GNN0 · macro-F1 L1 | scratch | 0.2620 | 0.2626 | 0.2583 | +0.0038 | RF STRICT lịch sử 0,3462 · RF + node2vec 0,2751 |
| GNN1 · AUC | scratch | 0.9535 | 0.9540 | 0.9561 | -0.0026 | RF cùng đặc trưng 0.9451 |
| GNN2 · Hit@1 | scratch | 0.7649 | 0.7715 | 0.7554 | +0.0095 | RF đầy đủ lịch sử 0,8392 · PPR 0,5540 / 0,5890 |
| GNN-P · AP ca nhóm mới | transfer | 0.9533 | 0.9426 | 0.9468 | +0.0065 | max z sớm 0.9616 · PPR gốc RF 0,9057 / 0,8968 |
| GNN3 · chức năng | GATv2 chưa fit | 105 ca mô phỏng | Đã kiểm tra | — | — | Chưa có outcome thực |

Bảng mô tả hậu nghiệm cấu hình thuần có trung bình cao hơn. Hai giá trị PPR của GNN2 lần lượt là trục hệ thống và họ lỗi. Xem từng bảng fold, hệ thống và SD bên dưới.

## Cấu trúc, onset và pretraining

| Mô hình | Tùy chọn và quyết định | Bật / tắt, trung bình ± SD seed | Fold bật thắng | SD chênh lệch |
|---|---|---:|---:|---:|
| GNN2 | ONSET bật. Gốc thường cùng nhóm sớm nhất, hiếm khi sớm nhất duy nhất. | 0,7649 ± 0,0069 / 0,8043 ± 0,0072, đối chiếu lịch sử đa thay đổi | 2/14 | 0,0140 |
| GNN2 | CẠNH_HOST tắt. Thiếu ánh xạ pod–host tại cutoff. | — / 0,7649 ± 0,0069 scratch | — | — |
| GNN2 | Pretraining bật ở biến thể transfer. Đủ 7.350 cửa sổ, tối thiểu 3.880 ở mỗi fit. | 0,7558 ± 0,0033 / 0,7649 ± 0,0069 | 3/14 | 0,0042 |
| GNN-P | ONSET bật để giữ tín hiệu sớm trong bài toán dự báo. | 0,9452 ± 0,0059 scratch / — | — | — |
| GNN-P | CẠNH_HOST tắt vì thiếu cùng ánh xạ. | — / 0,9452 ± 0,0059 scratch | — | — |
| GNN-P | Pretraining bật ở biến thể transfer, dùng encoder theo fold. | 0,9533 ± 0,0044 / 0,9452 ± 0,0059 | 9/14 | 0,0039 |

So sánh dùng cạnh thật và SD mẫu trên 3 seed. Fold thắng khi trung bình theo seed của chênh lệch ghép cặp dương. GNN2 đo Hit@1. GNN-P đo AP theo ca trên nhóm mới với gốc dự đoán, trung bình các horizon có điểm trong từng fold. Dấu — chỉ ô chưa có phép đo tương ứng. Chưa có cặp chỉ bật/tắt ONSET cho cả hai nhiệm vụ. GNN-P v2 cũ đồng thời dùng gốc RF, cách mã hóa cạnh và cấu hình fit khác. Loss tái tạo P2 là 0,3280 trên cạnh thật và 0,3278 trên cạnh xáo.

**GNN2 scratch 0,7649 so với lịch sử 0,8043.** Giữ cùng 14 fit/val, ba seed, cạnh thật, hai tầng GATv2 residual, hidden 16, dropout 0,1, AdamW và batch 64. Bản cũ ghép hai khung robust z cắt ở 30, chia cho 30, cùng mask và mask neo, bỏ mức neo. Bản mới đưa thêm mức neo, max theo kênh, biến đổi log1p và onset 15 giây, rồi chiếu 59 đặc trưng qua adapter 14 chiều. Bản cũ tách 15% nhóm trong fit để chọn checkpoint bằng dừng sớm, tối đa 60 epoch, patience 10. Bản mới fit trên toàn bộ fit trong 20 epoch cố định. Cả hai tối ưu xếp hạng softmax theo ca. Giảm 0,0394 Hit@1 là chênh lệch của các thay đổi đồng thời, chưa quy được phần riêng cho ONSET, adapter hay lịch huấn luyện. GNN-hybrid đạt 0,7686 và được báo riêng.

**RF 0,8392 xuống 0,8095.** Cùng 14 fit/val, cây 48, depth 5 và cách chấm đồng hạng. RF lịch sử dùng hai khung z, mức neo, coverage và đặc trưng tĩnh gồm bậc, khoảng cách từ nút vào và giao thức, seed 1305. RF mới dùng vector telemetry 59 chiều như GATv2, gồm mức neo và mask, max theo kênh, log1p khung và ONSET, bỏ nhóm cấu trúc tĩnh. Điểm mới lấy trung bình seed 1305–1307. Ở cùng seed 1305, RF mới đạt 0,8103, giảm 0,0288. Phép chia và siêu tham số RF giữ nguyên. Phần lớn mức giảm vẫn xuất hiện khi giữ nguyên seed.
v2-rule là nguồn vai trò chính. GNN0 abstain 13/13 dịch vụ T4/unknown trong khảo sát. GNN1 scratch có AUC placebo 0,5051 và FAR placebo 11,72%. GNN-P đọc đặc trưng sớm để dự báo ba horizon muộn, áp cổng chính trên nhóm mới bị ảnh hưởng. Kiểm tra GNN3 xác nhận kích thước, mặt nạ và gradient. Prior theo họ lỗi đoán được 20/20 trong val mô phỏng cũ.

## Chẩn đoán Phần 0

| Họ lỗi | Hàng xóm trực tiếp | Hai bước | Xa hơn / không nối | Tổng |
|---|---:|---:|---:|---:|
| delay | 30 | 30 | 97 | 157 |
| disk | 0 | 0 | 4 | 4 |
| f1 | 0 | 4 | 0 | 4 |
| f5 | 0 | 0 | 3 | 3 |
| loss | 38 | 32 | 67 | 137 |
| **Tổng** | **68** | **66** | **171** | **305** |

305 lượt sai hoặc đồng hạng làm giảm Hit@1 thuộc 111 ca duy nhất. Có metric cấp node ở 610/735 ca. Log nguồn của 90 ca RE3 có tên pod và node, nhưng Parquet đã khóa thiếu hai cột đó. Chưa xác định được trạng thái cùng host của 171 lượt lỗi xa. Với bin 15 giây và ngưỡng z ≥ 3 trong [0,60), gốc thật nằm trong nhóm sớm nhất ở **490/735 ca (66,7%)**, sớm nhất duy nhất ở **4/735 (0,5%)**. Theo hệ thống, tính cả đồng hạng, OB 139/245, SS 184/245 và TT 167/245. [Chẩn đoán và số liệu](DIAGNOSIS.md)

## Hiệu năng của checkpoint ứng dụng

**GNN2 GATv2 cạnh thật, 60 epoch** — hiệu năng của checkpoint ứng dụng = kiểm định chéo ngoài, chọn mô hình trên cùng dữ liệu. Cả 14 tệp CLI nạp đều khớp SHA-256 trong `FROZEN_PIPELINE_v2.json`. Các khoảng CI 95% dưới đây dùng bootstrap theo nhóm ca. Hai trục được báo riêng vì dùng chung ca RCAEval.

| Trục giữ lại | Hit@1 [CI 95%] | Hit@3 [CI 95%] | MRR [CI 95%] |
|---|---:|---:|---:|
| Hệ thống | 0,7986 [0,7358; 0,8586] | 0,9129 [0,8714; 0,9497] | 0,8646 [0,8190; 0,9073] |
| Họ lỗi | 0,8095 [0,7438; 0,8713] | 0,9156 [0,8718; 0,9550] | 0,8715 [0,8236; 0,9159] |

Hit@1 **0,8043** là kết quả dev Phase B của cấu hình dừng sớm, dùng làm mốc tham khảo.

**GNN1 GATv2** — các số sau thuộc đúng 14 checkpoint của ứng dụng, lấy hàng cạnh thật theo cấu hình và seed đã lưu cho mỗi fold rồi tính trung bình đều trên val nội bộ. FAR dùng ngưỡng 0,5. Các điểm GNN1 trong `CV_RESULTS.md` thuộc RF.

| Trục | Fold | AUC thật | FAR thật | AUC placebo | FAR placebo |
|---|---:|---:|---:|---:|---:|
| Hệ thống | 3 | 0,9785 | 14,09% | 0,5160 | 11,86% |
| Họ lỗi | 11 | 0,9606 | 8,81% | 0,5035 | 11,04% |

**GNN-P trong ứng dụng** dùng top-1 từ GNN2 lịch sử 60 epoch và checkpoint GNN-P đúng fold. Chỉ suy luận trên val nội bộ của 14 split đã khóa. GNN2 60 epoch từng fit trên toàn bộ dev của từng fold, gồm các ca val nội bộ này. AP dưới đây mô tả tổ hợp ứng dụng trên dữ liệu đã dùng. Dự đoán được ghi trước khi ghép nhãn A1.

Mỗi ô là AP theo ca / AP gộp, lấy trung bình đều các fold có điểm. H1, H2 và H3 lần lượt là [61,121), [121,241) và [241,361) giây. Nhóm mới dùng nhãn dương muộn và max robust z sớm dưới 3 trong tập nút có nhãn theo GNN-P v2.

| Trục | Nhóm | Horizon | GNN-P ứng dụng | Max z sớm |
|---|---|---|---:|---:|
| Hệ thống | Toàn bộ | H1 | 0,8993 / 0,7434 | 0,9175 / 0,8498 |
| Hệ thống | Toàn bộ | H2 | 0,9511 / 0,8727 | 0,9729 / 0,9293 |
| Hệ thống | Toàn bộ | H3 | 0,9094 / 0,8618 | 0,9585 / 0,9053 |
| Hệ thống | Mới | H1 | 0,8148 / 0,4083 | 0,8903 / 0,6191 |
| Hệ thống | Mới | H2 | 0,9529 / 0,5920 | 0,9687 / 0,8609 |
| Hệ thống | Mới | H3 | 0,9743 / 0,7366 | 0,9840 / 0,8492 |
| Họ lỗi | Toàn bộ | H1 | 0,9528 / 0,8173 | 0,9520 / 0,8324 |
| Họ lỗi | Toàn bộ | H2 | 0,9720 / 0,9249 | 0,9727 / 0,9055 |
| Họ lỗi | Toàn bộ | H3 | 0,9667 / 0,9040 | 0,9633 / 0,8715 |
| Họ lỗi | Mới | H1 | 0,9450 / 0,5130 | 0,9451 / 0,6445 |
| Họ lỗi | Mới | H2 | 0,9856 / 0,8055 | 0,9766 / 0,8262 |
| Họ lỗi | Mới | H3 | 0,9645 / 0,7971 | 0,9745 / 0,7944 |

Trên nhóm mới, AP theo ca của tổ hợp thấp hơn max z ở cả ba horizon khi giữ lại hệ thống. Khi giữ lại họ lỗi, tổ hợp hơn max z ở H2. [Bảng đầy đủ theo fold và hệ thống](gnnp/APPLICATION_AP.csv).

[GNN2 CV_RESULTS.md tại `8cb2d17`](../holdout-final/CV_RESULTS.md) · [GNN1, kết quả từng fold](gnn1/RESULTS.csv) · [GNN-P, kết quả từng fold](gnnp/RESULTS.csv)

## Demo và giới hạn

Pipeline dùng checkpoint lịch sử GATv2 cạnh thật đã khóa, fit 60 epoch trên toàn bộ dev của từng fold. Lượt 0,8043 dùng dừng sớm trên tập fit nội bộ và chỉ lưu thứ hạng, không có checkpoint tương ứng để triển khai. Năm ca demo giữ nguyên ID minh họa và có thể thuộc dữ liệu fit của checkpoint 60 epoch. Bảng tổng hợp thí nghiệm ở đầu báo cáo vẫn dùng gốc GATv2 của lượt dev trước. Bảng hiệu năng checkpoint bên trên dùng đúng tổ hợp demo.

Demo hiển thị top-5 gốc với tối đa ba kênh metric có robust z cao nhất và đồ thị con đến hai bước quanh top-1. Đồ thị con mang tính mô tả, không phải đường lan truyền đã kiểm chứng. Thời gian từ lúc nhận gói đầu vào đến lúc xuất kết quả trung bình 0,055 giây/ca, gồm nạp trọng số.
Ba hệ thống và dữ liệu đã dùng để chọn mô hình giới hạn khả năng tổng quát. GNN3 cần tập hành động–kết quả thực và chiến dịch thí điểm theo cổng 40 nhóm trên máy chủ. Nhãn niêm phong RCAEval được giữ nguyên.

[Chẩn đoán](DIAGNOSIS.md) · [Pretraining](PRETRAIN_SUMMARY.md) · [GNN0](gnn0/SUMMARY.md) · [GNN1](gnn1/SUMMARY.md) · [GNN2](gnn2/SUMMARY.md) · [GNN-P](gnnp/SUMMARY.md) · [GNN3](gnn3/SUMMARY.md) · [Cách chạy](pipeline/USAGE.md) · [Demo](demo/index.html)
