# LogRCA: kiểm toán khả năng tổng quát hóa của mô hình đồ thị cho phân tích nguyên nhân gốc trên Kubernetes

**Tác giả** __________________________________

## Tóm tắt

[D] LogRCA nghiên cứu ba tác vụ phục vụ phân tích nguyên nhân gốc trên Kubernetes: phân loại thực thể, phát hiện trạng thái lỗi và xếp hạng ứng viên nguyên nhân. Chúng tôi đánh giá trên đồ thị bằng chứng theo thời điểm bằng kiểm định chéo lồng, giữ riêng key chuẩn hóa hoặc toàn bộ họ kịch bản ở vòng ngoài. Khi tách theo họ, GNN0 sau tinh chỉnh đạt macro-F1 0,206. GNN1 đầy đủ context đạt AUC 0,861 trong lượt độc lập, trong khi biến thể chỉ telemetry đạt 0,540. GNN2 độc lập đạt Hit@1 0,300, thấp hơn prior điều kiện 0,403 trên cùng incident. Kiểm toán xáo cạnh giữ bậc và bỏ context giúp giới hạn cách diễn giải các kết quả. Hybrid đạt 0,808 [0,753, 0,861] và phần lớn kết quả đến từ resolver đọc bằng chứng nguồn. Nhãn là proxy của pha tiêm lỗi, có 0 nhãn được người duyệt độc lập và pilot mô hình đồng ý 41,4% [34,3–48,7], vì vậy các điểm số chỉ phản ánh môi trường phát triển. @@SRC:FINAL@@

## Abstract

[D] LogRCA studies three tasks that support root cause analysis in Kubernetes: entity type classification, fault-state detection, and candidate root ranking. We construct cutoff-scoped evidence graphs and use nested cross-validation with normalized keys or entire scenario families held out. Under family holdout, tuned GNN0 reaches a macro-F1 of 0.206. In the independent checkpoint study, full-context GNN1 reaches an AUC of 0.861, while telemetry-only GNN1 reaches 0.540. Independent GNN2 reaches 0.300 Hit@1 against 0.403 for a conditional prior on matched incidents. Degree-preserving edge shuffling and context removal narrow the interpretation of the graph and anomaly scores. The hybrid reaches 0.808 [0.753, 0.861], with source-evidence rules accounting for most correct decisions. The evaluation distinguishes these development estimates from a locked endpoint and reports each task separately. Matching comparison units helps identify benefits that persist when related scenarios are held out. Labels are injection-phase proxies, with zero independently human-reviewed labels and model-pilot agreement of 41.4% [34.3–48.7], so the results characterize the development sandbox. @@SRC:FINAL@@

**Từ khóa** Kubernetes, RCA, đồ thị tri thức động, đánh giá theo họ kịch bản.

<!-- PAGE -->

## Mục lục

1. Giới thiệu
2. Công trình liên quan
3. Bài toán và kiến trúc
4. Dữ liệu
5. Phương pháp
6. Huấn luyện và tinh chỉnh
7. Thực nghiệm và kết quả
8. Khó khăn và bài học
9. Hạn chế
10. Kết luận

Tài liệu tham khảo và Phụ lục A–D theo sau nội dung chính.

**Viết tắt.** RCA, phân tích nguyên nhân gốc. DKG, đồ thị tri thức động. GAT, mạng attention trên đồ thị. GRU, đơn vị hồi tiếp có cổng. LOFO, bỏ riêng một họ kịch bản. OOF, dự đoán ngoài fold. RF, rừng ngẫu nhiên. MLP, perceptron nhiều lớp. CI, khoảng tin cậy. FAR, tỷ lệ báo động giả. ECE, sai số hiệu chỉnh kỳ vọng. AP, average precision. AUC, diện tích dưới đường ROC. MRR, trung bình nghịch đảo thứ hạng.

## 1. Giới thiệu

Trong một cụm Kubernetes, trạng thái lỗi của dịch vụ có thể xuất hiện ở một thực thể khác với nguyên nhân. Cấu hình, chính sách truy cập và đường đi lưu lượng đều có thể tạo triệu chứng gần giống nhau. RCA vì vậy cần kết hợp telemetry với bằng chứng về quan hệ và thời điểm. Mỗi tác vụ trong chuỗi đòi hỏi một đơn vị đánh giá riêng. Phân loại một lịch sử thực thể khác với phát hiện lỗi đúng ngưỡng. Xếp hạng nguyên nhân lại cần so ứng viên trên cùng một incident.

Nhãn trong sandbox dễ thu hơn nhãn vận hành thật. Việc tiêm lỗi cũng tạo ra các dấu vết lặp lại, chẳng hạn mẫu thiếu telemetry hoặc probe được bật theo fixture. Khi cùng họ xuất hiện ở phần fit và phần giữ lại, mô hình có thể học các dấu vết đó. Kết quả theo key và theo họ trả lời hai câu hỏi tổng quát hóa khác nhau.

- **RQ1.** Phân loại thực thể có giữ hiệu quả trên họ mới, và đóng góp nào đến từ cạnh hoặc láng giềng?
- **RQ2.** GNN1 dựa vào telemetry đích, context hay dấu vết của quy trình dựng kịch bản?
- **RQ3.** GNN2 có cải thiện thứ hạng khi so với prior trên đúng các incident?
- **RQ4.** Tổ chức chia tập, chấm điểm và hiệu chỉnh thế nào để phát hiện rò rỉ và báo cáo trung thực?

Đóng góp của bài là cohort có lineage kiểm chứng được, giao thức CV lồng theo key và theo họ, cùng chuỗi đối chứng phân rã metadata, availability, context và topology. [D] Các kết quả âm xác định phần nào của hệ thống còn phụ thuộc kịch bản, và phần nào có tín hiệu kiểm chứng được trên development. @@SRC:FINAL@@

<!-- PAGE -->

## 2. Công trình liên quan

MicroRCA dùng quan hệ giữa các thành phần để định vị suy giảm hiệu năng trong dịch vụ vi mô. RCAEval cung cấp benchmark RCA với dữ liệu telemetry. Các công trình này đặt điểm xuất phát cho lựa chọn đơn vị incident và đối chiếu theo ứng viên. Sự khác biệt về cách sinh nhãn, hệ thống, topology và giao thức chia khiến các số giữa benchmark cần được đọc riêng. [MicroRCA](https://ieeexplore.ieee.org/document/9110353/) · [RCAEval](https://arxiv.org/abs/2412.17015)

GAT dùng attention để tổng hợp láng giềng, còn GATv2 điều chỉnh thứ tự phép biến đổi để tăng tính linh hoạt của attention. GRU mô hình hóa chuỗi quan sát bằng các cổng trạng thái. DropEdge làm thưa cạnh trong lúc fit. Những cơ chế này tạo khả năng biểu diễn nhưng đối chứng vẫn cần thiết để đo phần tín hiệu đến từ cấu trúc. [GAT](https://arxiv.org/abs/1710.10903) · [GATv2](https://arxiv.org/abs/2105.14491) · [GRU](https://arxiv.org/abs/1406.1078) · [DropEdge](https://arxiv.org/abs/1907.10903)

Know-Evolve là tham chiếu cho nguyên tắc đưa thời gian vào biểu diễn sự kiện trên đồ thị. Trong LogRCA, DKG chỉ replay đồ thị bằng chứng theo thời điểm và truy nguồn cho từng cạnh. Kuvshinova và Jin cũng tách kiểm toán evidence graph Kubernetes khỏi đánh giá tổng quát hóa và lưu ý tác động của dấu vết kịch bản. [Know-Evolve](https://proceedings.mlr.press/v70/trivedi17a.html) · [Kuvshinova và Jin, bản thảo](https://arxiv.org/abs/2606.08590)

Temperature scaling thay đổi độ sắc xác suất bằng một hệ số học trên dữ liệu hiệu chỉnh. Dự đoán conformal dùng điểm hiệu chỉnh để đặt quy tắc theo hạng. Bảo đảm của conformal phụ thuộc điều kiện trao đổi được. Khi họ hoặc cụm thay đổi, FAR quan sát và CI theo key cần được đọc cùng ngưỡng danh định. [Guo và cộng sự](https://proceedings.mlr.press/v70/guo17a.html) · [Angelopoulos và Bates](https://arxiv.org/abs/2107.07511)

Shortcut learning mô tả việc mô hình khai thác tín hiệu dễ trong phân phối huấn luyện. Chia theo nhóm và bootstrap theo cụm xử lý các phụ thuộc mà việc chia ngẫu nhiên theo dòng dễ bỏ sót. Hyperband và ASHA cung cấp nền tảng phân bổ ngân sách qua các vòng sàng lọc. Triển khai trong nghiên cứu dùng successive halving đồng bộ. [Geirhos và cộng sự](https://arxiv.org/abs/2004.07780) · [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) · [Bootstrap theo cụm](https://doi.org/10.1111/j.1467-9868.2007.00593.x) · [Hyperband](https://www.jmlr.org/papers/v18/16-558.html) · [ASHA](https://arxiv.org/abs/1810.05934)

<!-- PAGE -->

## 3. Bài toán và kiến trúc

@@PIPE@@

**GNN0** nhận lịch sử telemetry của một thực thể đích và đồ thị cửa sổ của nó. Đầu ra là phân phối trên 26 lớp thực thể, với Host bị loại khỏi cohort chính. Resolver ánh xạ trường kind nguồn hoặc API path hợp lệ. Đường dẫn mơ hồ và xung đột dẫn đến abstain. Hybrid dùng quyết định resolver nếu có, sau đó mới xét fallback có ngưỡng. [D] Model-only, resolver-only và hybrid là ba đầu ra có phạm vi khác nhau. @@SRC:FINAL@@

**GNN1** nhận lịch sử telemetry trước cutoff. Bản full thêm context. Bản no_context giữ phần đặc trưng tiền xử lý còn lại. Bản telemetry_only giữ telemetry đích và biến thiên tương ứng. Đầu ra là điểm nhị phân bình thường/lỗi. Ngưỡng vận hành được đặt trên dữ liệu hiệu chỉnh và áp dụng nguyên trạng lên phần giữ lại. @@SRC:independent-v1/TRAINING_PARAMS.md@@

**GNN2** nhận đồ thị ứng viên của incident và cho mỗi ứng viên một điểm. Đánh giá xếp hạng trên đúng danh sách ứng viên của từng incident. P0 độc lập dùng đặc trưng thô, độ lệch, bậc và khoảng cách đã cho phép. Ghép tầng xuất hiện ở những thiết kế đối chứng riêng. GNN3 bị chặn vì thiếu dữ liệu đánh giá phù hợp. Hiệu quả end-to-end chưa ước lượng được. @@SRC:FINAL@@

<!-- PAGE -->

## 4. Dữ liệu và đơn vị chia tập

@@DIST@@

[D] Cohort chính có 2.065 lịch sử, bắt đầu từ 36 bundle nguồn. Vùng phát triển gồm 1.018 Train-v2, 255 Validation-v2 và 235 Validation-mới, tổng cộng 1.508 dòng. Test-carved có 127 dòng và Test-fresh có 430 dòng. Test-fresh-2 gồm 505 dòng riêng, nằm ngoài tổng 2.065. Các bundle Test-fresh-2 chưa xuất hiện ở đợt trước nhưng đến từ cùng bộ sinh sandbox. @@SRC:FINAL@@ @@SRC:independent-test-fresh-2-v1/report.json@@

[D] Nhãn fault ánh xạ từ pha normal → fault → recovery. Có 0 nhãn được người duyệt độc lập. Pilot theo rubric do mô hình thực hiện cho agreement 41,4% [34,3–48,7]. Sáu lớp Certificate, Application, Task, Job, Container và CronJob có nhóm lịch sử với telemetry đích dùng chung, do đó có những trường hợp telemetry đích không đủ để phân biệt lớp. Có 1.860/2.065 dòng với ít nhất một cạnh hợp lệ chạm đích. @@SRC:FINAL@@ @@SRC:independent-audit-v1/../independent-v1/package/dkg-all-partitions.json@@

Key chuẩn hóa gom các lịch sử liên quan qua biến thể tên split. LOFO giữ nguyên một họ bên ngoài và loại khỏi phần fit các key chạm họ đó. Hai Test lịch sử từng được xem trước nghiên cứu audit này, nên điểm của chúng chỉ để tham khảo. Test-fresh-2 được chấm một lần sau khóa. Các kết luận chọn cấu hình dựa vào vùng development. @@SRC:FINAL@@

<!-- PAGE -->

## 5. Phương pháp

### Đồ thị và ba mô hình

Replay DKG giữ cạnh quan sát được trước cutoff. API cung cấp UID, quan hệ sở hữu, tham chiếu cấu hình, namespace, volume và trạng thái endpoint. Trace runtime cung cấp liên kết ứng dụng, chứng thư và chuỗi workload khi định danh đã được đối chiếu. Để có mặt trong tensor, hai đầu phải được quan sát ở cửa sổ phù hợp và thời điểm available_at phải đứng trước cutoff. Kiểu cạnh và lớp nút được lưu ở snapshot. Tensor chuẩn truyền numeric telemetry, availability, cặp đầu mút và vị trí đích. @@SRC:relation-type-v1/provenance.md@@

GNN0 dùng GATv2, DropEdge và cross-entropy có label smoothing. GNN1 độc lập dùng GRU trên ba cửa sổ đích. Kiến trúc trước đó dùng GATv2+GRU, nên phần di sản và bản độc lập được ghi riêng. GNN2 dùng GATv2 và loss listwise trên các ứng viên hợp lệ. Mask loại phần đệm khỏi loss và xếp hạng. Chuẩn hóa fit trong từng phần Train. @@SRC:independent-v1/TRAINING_PARAMS.md@@ @@SRC:ROOT:scripts/independent_v1_train.py@@ @@SRC:ROOT:src/logrca/training/gnn1_dynamic_entity.py@@

### Baseline, abstain và chuẩn xếp hạng

RF và MLP được so sánh trên chính các fold đã dùng cho mô hình. RF phi ngữ nghĩa của GNN1 sử dụng tóm tắt phi context theo adapter. Availability-only sử dụng chỉ báo có hay thiếu phép đo. Hoán vị nhãn trong key giữ lại cấu trúc cụm và có thể giữ nguyên nhãn của key thuần lớp. Prior của GNN2 dùng tần suất lớp root từ phần fit. Prior điều kiện bổ sung lớp ứng viên có biến thiên quan sát lớn nhất khi khả dụng và bucket số ứng viên, với backoff về prior lớp. Random dùng thứ hạng kỳ vọng. LightGBM thuộc phạm vi baseline xem xét. So sánh cùng ngân sách trong audit có nhật ký cho RF và MLP. @@SRC:FINAL@@ @@SRC:independent-audit-v1/gnn2-priors/leave-family-out.json@@

Resolver đặt quyết định trước fallback. Độ tin cậy mô hình được hiệu chỉnh bằng OOF. Khi nghiệm thu fallback, cận dưới Clopper–Pearson dùng đơn vị key; trong phép chấm toàn tập, dòng abstain tính sai. GNN1 chọn hai ngưỡng từ điểm âm Train OOF. FAR thực được báo theo phần đánh giá. [Clopper–Pearson](https://doi.org/10.1093/biomet/26.4.404) @@SRC:independent-v1/calibration.json@@

<!-- PAGE -->

## 6. Huấn luyện và tinh chỉnh siêu tham số

Vòng ngoài giữ key hoặc họ. Vòng trong chia theo key của phần fit. Giai đoạn độc lập ban đầu chỉ sàng lọc 3 cấu hình, với shortlist 1 và 5 seed refit. Quy tắc 1-SE chọn cấu hình đơn giản trong phạm vi sai số của cấu hình dẫn đầu, song shortlist một ứng viên giới hạn ý nghĩa phép so sánh. GNN0 và GNN1 có cùng bộ siêu tham số cuối ở đợt đầu theo bảng lưu. Audit sau đó tách không gian theo tác vụ, ghi 36 cấu hình mỗi thuật toán và outer fold. @@SRC:independent-v1/TRAINING_PARAMS.md@@ @@SRC:independent-audit-v1/publication/revision-08/audit.json@@

**Bảng 1. Không gian audit trong vòng trong.** Đây là thông số thiết kế, không có CI. Nguồn triển khai lưu trong chỉ mục. @@SRC:ROOT:scripts/run_independent_audit_experiments.py@@

| Tham số | GNN0 | GNN1 | GNN2 |
|---|---|---|---|
| Learning rate, log-uniform | 0,0003–0,003 | Cùng miền | Cùng miền |
| Weight decay, log-uniform | 0,0001–0,1 | Cùng miền | Cùng miền |
| Width, rời rạc đều | 32, 48, 64 | 24, 32, 48, 64 | 32, 48, 64 |
| Depth, rời rạc đều | 1, 2 | 1, 2, 3 | 1, 2, 3 |
| Head, rời rạc đều | 2, 4 | Không dùng với GRU | 2, 4 |
| Dropout, đều | 0,1–0,5 | Cùng miền | Cùng miền |
| DropEdge, đều | 0–0,3 | Tắt | 0–0,3 |
| Smoothing, đều | 0–0,1 | Cùng miền | Cùng miền |

**Bảng 2. Cấu hình P0-audit khóa.** Thông số mỗi seed, số tham số từ checkpoint. AdamW, batch 192, 12 epoch ở lượt fit cuối, seed 1305–1309. @@SRC:independent-v1/TRAINING_PARAMS.md@@

@@CFG@@

Neural halving chạy các rung 1/3/8 epoch và RF chạy 12/32/80 cây. Có 36/9/3 ứng viên trước mỗi rung. Hai rung đầu dùng một inner fold, rung cuối dùng ba. GNN0 chọn theo macro-F1, GNN1 theo AP và GNN2 theo MRR. MLP và RF có lượt tìm riêng trong các so sánh phù hợp. Phép so sánh dùng CI ghép cặp theo key. @@SRC:ROOT:scripts/run_independent_audit_experiments.py@@

@@SENS@@

<!-- PAGE -->

## 7. Thực nghiệm và kết quả

### 7.1 Kết quả chính và 7.2 So sánh baseline

**Bảng 3. [D] CV lồng audit, điểm và CI 95% bootstrap theo key.** Các dòng GNN0/GNN1 đếm lịch sử, GNN2 đếm incident. RF và MLP được tinh chỉnh riêng khi có. 

@@MAIN@@

@@CVFIG@@

[D] GNN0 audit có LOFO macro-F1 0,206. So với RF, CI ghép cặp là [0,073, 0,096]. So với MLP, CI là [0,111, 0,134]. Mức điểm theo họ vẫn thấp hơn các lượt key. GNN1 full giữ AUC cao trong LOFO, song phép đo ở mục ablation phân biệt rõ vai trò của context. GNN2 audit có LOFO Hit@1 thấp hơn RF, với CI ghép cặp [−0,164, −0,004]. @@SRC:FINAL@@

<!-- PAGE -->

### 7.2 Priors trên incident và 7.3 Ablation DKG

**Bảng 4. [D] Đối chiếu GNN2-I v1 trên 227 incident LOFO.** CI 95% theo key. Prior chỉ fit ở phần huấn luyện từng fold.

@@PRIOR@@

[D] GNN2-I v1 Hit@1 0,300 so với 0,403 của prior điều kiện. CI ghép cặp chênh lệch [−0,172, −0,032]. Đối chiếu với random là kiểm tra tối thiểu. Prior lớp và prior điều kiện là đối chứng mạnh hơn cho giả thuyết mô hình khai thác thông tin cấu trúc hữu ích. @@SRC:FINAL@@

@@DKGFIG@@

[D] Full, bỏ cạnh, topology-only, xáo giữ bậc, hoán vị nhãn, availability kèm topology và các phép bỏ biến được đối chiếu trên cùng fold. Bản bỏ kiểu cạnh và bản bỏ lớp láng giềng hiển thị điểm full vì biểu diễn chuẩn đã thiếu hai đầu vào đó. Cạnh gốc và xáo giữ bậc đạt 0,176 và 0,175 macro-F1 LOFO. Bỏ cạnh còn 0,081, topology-only đạt 0,010. Xáo thay đổi endpoint ở 556/1.508 dòng. CI ghép cặp của xáo so với full là [−0,003, 0,002]. [G] Mẫu bậc và availability là lời giải thích phù hợp. Phép thử chưa cô lập được đóng góp riêng của số cạnh và bậc. @@SRC:FINAL@@

<!-- PAGE -->

### 7.4 Ablation context của GNN1

@@CTXFIG@@

[D] Trong ablation LOFO, full đạt AUC 0,841. Bỏ joint probe còn 0,750, trong khi giữ riêng joint probe cùng telemetry đạt 0,665. Đó là phép đo độ nhạy của nhánh context. Trong mô hình độc lập v1, AUC LOFO full/no_context/telemetry_only là 0,861/0,549/0,540, còn RF phi ngữ nghĩa là 0,647. Δ telemetry-only so với RF có CI [−0,154, −0,056]. @@SRC:FINAL@@ @@SRC:independent-v1/gnn1/leave-family-out-summary.json@@

**Bảng 5. Kiểm toán context.** Đây là phân loại nguồn dựa trên replay, không có CI lấy mẫu. @@SRC:FINAL@@

| Nguồn | Cách sinh | Điều kiện có tại cutoff | Đồng sinh với injection |
|---|---|---|---|
| Authorization | Probe quyền theo UID | Audit hoặc probe được triển khai | Chịu tác động từ fixture RBAC |
| Config consumer | Trạng thái đọc và khởi động | Telemetry consumer ánh xạ UID | Cùng consumer bị đổi cấu hình |
| Route/controller | HTTP status hoặc ready count | Monitor tuyến hoặc watch | Cùng tuyến/controller với witness |
| RBAC structure | Subjects hoặc rule count | Snapshot API trước cutoff | Gần trường bị can thiệp |
| Dependency | TLS hoặc kiểm tra HPA target | Probe TLS hoặc snapshot HPA | Cùng dependency bị thay đổi |
| Joint probe | Probe sớm ở Gateway, Ingress, NetworkPolicy, Namespace | Probe chuyên dụng có kiểm soát | Cùng loại phép thử xác nhận pha |

[G] AUC full cao có thể phản ánh cả trạng thái hệ thống thật và cách fixture kích hoạt probe. Kiểm định ngoài sandbox cần giữ giao thức thu thập probe ổn định qua họ và kiểm tra dấu vết có/thiếu độc lập với giá trị phép đo.

<!-- PAGE -->

### 7.5 Kiểu quan hệ và lớp láng giềng

**Bảng 6. [D] V0–V6, 1.508 lịch sử qua từng giao thức, CI 95% theo key.** Đây là lượt replay cùng ngân sách riêng của thí nghiệm quan hệ. 

@@REL@@

Nhóm A đòi hỏi quan hệ tổng quát, có trường quan sát được và đa lớp ở cả hai đầu trong tensor. Chỉ OWNS_RESOURCE đạt điều kiện. Nhóm B chứa kiểu định danh lớp hoặc mỗi vai trò có hỗ trợ giới hạn. V1 thêm nhóm A. V2 thêm A+B vào cùng tập cạnh. relation-V3 nạp phân phối lớp láng giềng dự đoán từ V0 crossfit lồng, không dùng nhãn vàng láng giềng. V4 và V5 xáo đầu vào tương ứng. V6 chỉ có lịch sử lần quan sát và khoảng từ quan sát đầu tiên. @@SRC:relation-type-v1/provenance.md@@ @@SRC:relation-type-v1/preregistered.json@@

[D] relation-V3 tăng macro-F1 LOFO 0,055 [0,034, 0,072]; xáo làm mất 87% mức tăng. V1 trượt vì điểm xáo cao hơn. V2 được giữ làm chẩn đoán tautology. V6 thiếu đối chứng xáo. Tiêu chí đăng ký trước đòi hỏi CI ghép cặp dương, mất ít nhất 50% mức tăng khi xáo và không phụ thuộc vào nhóm B. relation-V3 chưa có điểm cuối sạch. @@SRC:FINAL@@ @@SRC:relation-type-v1/publication-final/audit.json@@

<!-- PAGE -->

### 7.6 Resolver, fallback và hybrid

**Bảng 7. [D] Resolver phủ hay abstain × fallback chấp nhận hay từ chối.** Hai giao thức đều có 1.508 lịch sử; mỗi ô ghi số dòng và accuracy. Đây là mô tả ô, không có CI riêng tích hợp trong bảng.

@@HYB@@

[D] Model-only trên phần abstain của bảng chẩn đoán key OOF đạt 89,7%. Trong kiểm tra LOFO hiệu chỉnh riêng từng fold, model-only trên abstain đạt 55,1%, so với availability-only 40,8% và hoán vị 40,0%. Hai số key/LOFO đến từ hai hồ sơ hiệu chỉnh khác nhau, nên chênh lệch có giá trị mô tả. Tỷ trọng lớp, họ kịch bản lặp và dấu vết phép đo là những nguồn giải thích cần xem cùng nhau. @@SRC:FINAL@@

[D] Hybrid LOFO 0,808 [0,753, 0,861] chủ yếu do resolver đọc bằng chứng nguồn, phủ 1.023/1.508 dòng. Khi đổi fallback sang relation-V3, accuracy toàn tập còn 0,714 [0,649, 0,779]. Δ ghép cặp là −0,094 [−0,131, −0,061]. Model-only trên abstain giữ 0,551 và coverage hybrid giảm từ 85,4% xuống 74,2%. Quyết định vận hành giữ hybrid cũ. @@SRC:relation-type-v1/hybrid-lofo/report.json@@ @@SRC:FINAL@@

### 7.7 P0–P3 và Sequential

P0 đánh giá tác vụ độc lập. P1 không áp dụng vì các tầng có không gian đích khác nhau. P2 giữ backbone P0, cập nhật head và adapter chia sẻ. P3 ghép logits qua anchor; CNN và Dense là hai đối chứng. Sequential chuyển thông tin qua một anchor. [D] Trên artifact lịch sử, GNN2 P3 và Sequential có cùng Hit@1/3 và MRR với P0, và được đánh dấu NOT INFORMATIVE. Anchor chung cho mọi ứng viên cùng incident thiếu thông tin phân biệt từng ứng viên. P3 GNN0-CNN giảm macro-F1 khoảng 0,10 trên phép so sánh lưu. AUC GNN1-CNN cũng giảm, còn Dense thay đổi theo tập. @@SRC:FINAL@@

<!-- PAGE -->

### 7.8 Điểm cuối đã khóa Test-fresh-2

**Bảng 8. [D] Test-fresh-2, cùng bộ sinh sandbox, bundle chưa thấy.** CI 95% theo key. GNN0 macro-F1 dùng tập lớp cố định. GNN2 tính trên incident có danh sách ứng viên hợp lệ.

@@FRESH@@

Các checkpoint và RF được khóa trước khi chấm một lượt. Checkpoint v1 xuất hiện như một đối chiếu đã khóa trước. Chênh lệch Hit@1 GNN2-audit so với RF có CI chứa 0. Điểm v1 cao hơn về mặt điểm ước lượng trên tập này. Thứ tự đánh giá và quy tắc khóa loại trừ việc dùng quan sát đó để chọn cấu hình. @@SRC:independent-audit-v1/test-fresh-2-once/report.json@@ @@SRC:FINAL@@

### 7.9 Hiệu chỉnh và ngưỡng

@@CALFIG@@

[D] Nhiệt độ GNN0-I là 0,903. ECE Train OOF tăng từ 0,051 lên 0,058 sau tối ưu NLL. Vì hai hàm mục tiêu khác nhau, kết quả này không cho thấy ECE được cải thiện. Nhiệt độ cũ 20,085 đi cùng logit quá sắc trong đường cơ sở. Các nguyên nhân như độ lớn đặc trưng, độ dài fit hay decay chưa được cô lập. @@SRC:FINAL@@

**Bảng 9. [D] GNN1 full.** FAR và recall, CI 95% theo key. Mục tiêu FAR ghi dưới dạng tỷ lệ. Ngưỡng được chọn trên Train OOF.

@@FAR@@

<!-- PAGE -->

## 8. Khó khăn gặp phải và bài học

| Hiện tượng theo trình tự | Nguyên nhân và cách xử lý | Bài học |
|---|---|---|
| Test-carved được xem sớm | Kế thừa kết quả kiểm toán; tạo Validation-mới và các điểm cuối bundle mới | Ghi sổ lần xem và khóa cấu hình trước khi chấm |
| Fallback cũ ít hoặc không nhận | Nhiệt độ cao và ngưỡng cũ thu hẹp vùng chấp nhận; fit OOF và vẽ risk–coverage | Theo dõi cả coverage và accuracy |
| Key và family cho kết quả cách xa | Họ được gặp trong fit của key CV; thêm LOFO và loại key chạm held family | Báo song song hai tổng thể suy luận |
| Context và availability mạnh | Cách dựng probe đồng sinh với can thiệp; bỏ từng nguồn và chỉ giữ từng nguồn | Kiểm toán quá trình tạo feature |
| Các lớp khó dùng chung telemetry | Phép đo đích giống nhau ở một số pha; thêm đối chứng topology và láng giềng OOF | Đo tính nhận dạng trước khi tăng kiến trúc |
| Tìm kiếm ban đầu mỏng | CPU và cấu hình chung làm hạn chế thăm dò; audit tách ngân sách từng thuật toán | So baseline với mức tinh chỉnh tương xứng |
| CI Test lịch sử bị lệch | Bootstrap macro-F1 thưa lớp; rút khoảng vi phạm và lưu prediction ở đợt mới | Xác minh điểm nằm trong khoảng trước công bố |
| Kỳ vọng cao về GNN2 và hybrid | Prior và luật nguồn mạnh; ghép cặp trên incident và tách ba đầu ra | Gắn kết luận với baseline phù hợp |
| Nhãn proxy thiếu đối chứng người | Pilot rubric dùng mô hình; giữ trạng thái đánh giá development | Không đồng nhất nhãn pha với ground truth |
| Sandbox, CPU và ổ đĩa hạn chế | Canh dung lượng, khóa checkpoint và bảo toàn lineage | Lưu trạng thái để tái lập thay vì bỏ qua thất bại |
| GNN3 bị chặn | Thiếu outcome có thể kiểm chứng; giữ ngoài phân tích hiệu quả | Tuyên bố đúng phần đo được |

**Bảng 10. [D] Thay đổi nào làm số đổi bao nhiêu.** Các phép đối chiếu giữ thước đo theo tầng. CI là ghép cặp theo key khi được ghi.

| So sánh | Điểm đã lưu | Diễn giải |
|---|---|---|
| GNN0 audit chuyển key lượt đầu → LOFO | Macro-F1 0,403 → 0,206 | Thay đổi giao thức, không phải hiệu ứng can thiệp |
| GNN0 xáo giữ bậc LOFO | 0,176 → 0,175 | Δ CI [−0,003, 0,002] |
| GNN1 full → bỏ joint probe LOFO | AUC 0,841 → 0,750 | Ablation cùng cohort |
| GNN2-I v1 và prior điều kiện | Hit@1 0,300 so với 0,403 | Δ CI [−0,172, −0,032] |
| Hybrid LOFO cũ → relation-V3 | Accuracy 0,808 → 0,714 | Δ CI [−0,131, −0,061] |
| CI lịch sử | 9 ô macro-F1 bị rút | Thiếu dự đoán theo dòng để khôi phục |

@@SRC:FINAL@@

<!-- PAGE -->

## 9. Hạn chế và mối đe dọa tính hợp lệ

**Nội tại.** [D] Dữ liệu có 0 nhãn do người duyệt độc lập. Nhãn proxy theo pha tiêm lỗi và pilot mô hình đồng ý 41,4% [34,3–48,7]. Họ và key giảm khả năng lặp chéo nhưng không loại hết dấu vết harness. Việc xem Test lịch sử làm giảm giá trị của chúng như điểm cuối độc lập. Test-fresh-2 có vai trò điểm cuối đã khóa, với cùng bộ sinh. @@SRC:FINAL@@

**Ngoại tại.** [G] Quan sát trên Kubernetes thật có thể khác sandbox về chính sách thu telemetry, loại sự cố và biến động cấu hình. Trường có thể đọc qua API ở cutoff nếu quyền, watch và lưu trữ đã được triển khai. Probe có tác động yêu cầu cơ chế kiểm soát phù hợp. Không suy rộng từ số đo sandbox sang sản xuất.

**Cấu trúc.** Resolver dùng nghĩa của bằng chứng nguồn. Accuracy hybrid phụ thuộc khả năng resolver đọc được metadata. Các biến thể quan hệ có thể mã hóa lớp qua vai trò endpoint. Baseline lịch sử và audit có feature, nhãn và checkpoint riêng, nên được ghi theo từng protocol. @@SRC:relation-type-v1/provenance.md@@

**Thống kê.** CI theo key phản ánh phụ thuộc trong key. Số incident và họ cho ranking nhỏ hơn rõ rệt số lịch sử thực thể. Tập cố định 26 lớp giúp định nghĩa macro-F1 nhất quán trong bootstrap. Các CI sparse có thể rộng. Chúng tôi rút khoảng lịch sử không thể tính lại từ dự đoán đã lưu. @@SRC:FINAL@@

## 10. Kết luận và hướng phát triển

[D] GNN0 tổng quát sang họ mới có giới hạn. GNN1 đạt điểm cao khi dùng context và giảm mạnh với telemetry-only. GNN2 chưa vượt prior điều kiện trên các incident LOFO đã đối chiếu. Hybrid chủ yếu dựa vào resolver. relation-V3 có tín hiệu phát triển qua đối chứng xáo nhưng không được đưa vào hybrid sau khi phép thử LOFO cho kết quả thấp hơn. Đóng góp chính là giao thức chia và khóa, tái lập nguồn, cùng đối chứng giúp giới hạn từng kết luận. @@SRC:FINAL@@

[G] Việc tiếp theo là lấy nhãn người trên hệ thống thật, kiểm toán khả năng có probe tại cutoff và đánh giá các kiểu quan hệ qua đối chứng thiếu availability. relation-V3 cần một điểm cuối sạch nếu quay lại cân nhắc. GNN3 cần outcome có thể kiểm chứng trước khi đánh giá.

<!-- PAGE -->

## Tài liệu tham khảo đã kiểm chứng

- Veličković và cộng sự. *Graph Attention Networks*. [arXiv](https://arxiv.org/abs/1710.10903)
- Brody, Alon và Yahav. *How Attentive are Graph Attention Networks?* [arXiv](https://arxiv.org/abs/2105.14491)
- Cho và cộng sự. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. [arXiv](https://arxiv.org/abs/1406.1078)
- Rong và cộng sự. *DropEdge: Towards Deep Graph Convolutional Networks on Node Classification*. [arXiv](https://arxiv.org/abs/1907.10903)
- Guo và cộng sự. *On Calibration of Modern Neural Networks*. [PMLR](https://proceedings.mlr.press/v70/guo17a.html)
- Angelopoulos và Bates. *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. [arXiv](https://arxiv.org/abs/2107.07511)
- Li và cộng sự. *Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization*. [JMLR](https://www.jmlr.org/papers/v18/16-558.html)
- Li và cộng sự. *A System for Massively Parallel Hyperparameter Tuning*. [arXiv](https://arxiv.org/abs/1810.05934)
- Geirhos và cộng sự. *Shortcut Learning in Deep Neural Networks*. [arXiv](https://arxiv.org/abs/2004.07780)
- Scikit-learn. *GroupKFold*. [Tài liệu chính thức](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)
- Clopper và Pearson. *The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial*. [DOI](https://doi.org/10.1093/biomet/26.4.404)
- Field và Welsh. *Bootstrapping Clustered Data*. [DOI](https://doi.org/10.1111/j.1467-9868.2007.00593.x)
- Wu và cộng sự. *MicroRCA: Root Cause Localization of Performance Issues in Microservices*. [IEEE](https://ieeexplore.ieee.org/document/9110353/)
- Pham và cộng sự. *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with Telemetry Data*. [arXiv](https://arxiv.org/abs/2412.17015)
- Trivedi và cộng sự. *Know-Evolve: Deep Temporal Reasoning for Dynamic Knowledge Graphs*. [PMLR](https://proceedings.mlr.press/v70/trivedi17a.html)
- Kuvshinova và Jin. *Auditable Graph-Guided Root Cause Analysis for Kubernetes Incidents*. [Bản thảo arXiv](https://arxiv.org/abs/2606.08590)

<!-- PAGE -->

## Phụ lục A. Tái lập và phạm vi kiểm tra

Môi trường tái lập dùng Python, PyTorch, NumPy và scikit-learn. Sổ nguồn khóa checkpoint, report và trace. Lệnh xuất bài **python scripts/build_logrca_paper.py** chỉ đọc artifact đã sinh. Script huấn luyện được lưu để kiểm toán chứ không chạy lại trong quá trình viết bài. Các lệnh tái lập development bao gồm **python scripts/run_independent_audit_experiments.py gnn0 tune** và **python scripts/run_relation_type_v1.py leave-family-out**. Các lệnh này ghi artifact mới và không cần mở Test. @@SRC:ROOT:scripts/run_independent_audit_experiments.py@@ @@SRC:ROOT:scripts/run_relation_type_v1.py@@

[D] Seed refit và thông số đầy đủ ở bảng inventory. Tệp audit quan hệ xác minh 374 SHA-256 nguồn được bảo vệ. Pytest trước đợt viết có 208 đạt và 5 lỗi thu thập lịch sử. Log của đợt xuất bài được liên kết từ gói kiểm tra. @@SRC:independent-v1/TRAINING_PARAMS.md@@ @@SRC:relation-type-v1/publication-final/audit.json@@

## Phụ lục B. Siêu tham số và cấu hình

Các tệp selection.json chứa cấu hình nguyên độ chính xác, toàn bộ ứng viên và rung. Bảng 2 hiển thị các giá trị đã làm tròn để đọc. Dải cũ dùng log-uniform cho LR và weight decay, dropout đều, width rời rạc 32/64/128, độ sâu 1–3, head 2/4 và patience 15 với cap 20 epoch. Audit dùng lịch halving trong mục 6. Nhiệt độ và ngưỡng đã chọn của từng nhánh lưu trong calibration.json. @@SRC:ROOT:scripts/independent_v1_train.py@@ @@SRC:independent-v1/calibration.json@@ @@SRC:independent-audit-v1/gnn0-tune/selection.json@@ @@SRC:independent-audit-v1/gnn1-tune/selection.json@@ @@SRC:independent-audit-v1/gnn2-tune/selection.json@@

## Phụ lục C. Bảng lớp và ablation

Bảng FP/TP theo lớp dùng tập lớp đầy đủ để tính F1. Sáu lớp khó có bảng F1 và ma trận riêng cho cả key và LOFO. Cột “Ngoài sáu lớp” giữ số dự đoán ra ngoài khối ma trận. CI ghép cặp F1 theo lớp nằm trong artifact quan hệ. [CSV lớp Key](tables/hard_f1_Key.csv) · [CSV lớp LOFO](tables/hard_f1_LOFO.csv) · [Ma trận Key](tables/confusion_Key.csv) · [Ma trận LOFO](tables/confusion_LOFO.csv). @@SRC:relation-type-v1/publication-final/hard-class-ci.json@@

<!-- PAGE -->

### Bảng C1. Ablation DKG đầy đủ

[D] Macro-F1, CI 95% bootstrap theo key. Mỗi biến thể có cùng các lịch sử trong giao thức tương ứng.

@@DKG@@

<!-- PAGE -->

### Bảng C2. Ablation context đầy đủ

[D] AUC, CI 95% bootstrap theo key. “Only” giữ nguồn được ghi tên cùng telemetry nền.

@@CTX@@
