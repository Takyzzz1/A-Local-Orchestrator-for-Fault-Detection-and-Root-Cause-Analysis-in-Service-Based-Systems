# LogRCA: kiểm toán khả năng tổng quát hóa của mô hình đồ thị cho phân tích nguyên nhân gốc trên Kubernetes

**Tác giả** __________________________________

**Khóa COHORT-26 · 21:00 ngày 04/12/2026.** Một bộ sinh sandbox, 26 lớp, nhãn proxy và 0 nhãn do người duyệt. Bộ gốc 1.400 dòng gồm Train 1.018, Validation-v2 255 và Test-carved 127 theo split v2. Validation-new 235 và Test-fresh 430 nâng tổng lên 2.065. Test-fresh-2 có 505 dòng, nâng tổng lên 2.570. Vùng phát triển có 1.508 dòng. Test-carved, Test-fresh và Test-fresh-2 là ba tập tham chiếu đã mở. Manifest gốc ghi cách chia vật lý 864 Train và 536 Validation của cùng 1.400 dòng. E2E-V3 là luồng đã dừng, unified-v3 là dữ liệu lịch sử, relation-V3 là biến thể thí nghiệm quan hệ.

Ba tập Test đã mở chỉ dùng làm tham chiếu và giữ ngoài mọi bước chọn cấu hình. Dòng xử lý gồm JSON, tiền xử lý, GNN0 + resolver, DKG, GNN1, GNN2, GNN-P, GNN3 và Advisor. GNN3 hành động vẫn BLOCKED. Advisor dùng luật và truy xuất, cần người xác nhận.

## Tóm tắt

LogRCA đánh giá phân loại thực thể, phát hiện lỗi, xếp hạng nguyên nhân và lan truyền trên COHORT-26. Dữ liệu đến từ một bộ sinh sandbox, dùng nhãn proxy và chưa có nhãn do người duyệt. Trên vùng phát triển, B2 là cấu hình GNN0 duy nhất qua cổng, tăng macro-F1 LOFO từ 0,147 lên 0,278 nhờ đặc trưng topology sandbox. Mức điểm chưa được kiểm chứng trên JSON thật. Có 12/26 lớp F1 bằng 0 và worst-family bằng 0. B8 chưa qua cổng vì xáo cấu trúc chỉ làm mất 29,1% mức tăng và phân bố dự đoán dịch chuyển. Chỉnh logit hậu kỳ tăng macro-F1 của B2 thêm 0,042. GNN-P chưa chứng minh lợi ích đồ thị qua đối chứng xáo và bỏ cạnh. Phiên bản v2 ghi nhận 25 incident dương và thứ tự khởi phát là NOT ESTIMABLE. Giữ hybrid lịch sử và chế độ resolver-only/abstain cho sáu lớp. [S59] [S61] [S62] [S63] [S64] [S68]

## Abstract

LogRCA evaluates entity typing, fault detection, root-candidate ranking, and propagation in Kubernetes using COHORT-26, a cohort from one sandbox generator with proxy labels and no independent human review. The development evaluation uses family-held outer folds and paired cluster intervals. B2 was the only GNN0 variant to pass the preregistered gate. Its degree and neighbor-count features raised leave-family-out macro-F1 from 0.147 to 0.278 in the sandbox topology. Transfer to real JSON remains untested, 12 of 26 classes still have zero F1, and the worst-family score is zero. B8 shifted the prediction distribution and failed the gate because the structural shuffle removed only 29.1% of its gain. Post-hoc logit adjustment added 0.042 macro-F1 to B2. Propagation experiments did not establish a benefit from graph message passing. Version 2 identified 25 positive incidents under the selected proxy rule, and onset order was not estimable. The historical hybrid is retained, with resolver-only classification or abstention for six classes. [S59] [S61] [S62] [S63] [S64] [S68]

**Từ khóa** Kubernetes, RCA, đồ thị tri thức động, đánh giá theo họ kịch bản.

## Mục lục

## Danh mục hình

## Danh mục bảng

## 1. Giới thiệu

Khi một dịch vụ Kubernetes mất khả năng phục vụ, nơi quan sát triệu chứng, nơi nhận thay đổi cấu hình và nơi có bằng chứng về nguyên nhân có thể khác nhau. Một cảnh báo trên Pod không cho biết ngay lỗi thuộc Pod, chính sách truy cập hay tuyến gọi dịch vụ. LogRCA nghiên cứu bốn bài toán với các đơn vị chấm riêng: phân loại thực thể, nhận diện lỗi, xếp hạng ứng viên nguyên nhân và xếp hạng nút suy giảm. Việc tách các bài toán cho phép xác định khi một tầng tạo thêm thông tin và khi tầng đó chỉ lặp lại tín hiệu đã có.

Khoảng trống thực nghiệm nằm ở việc phân biệt năng lực tổng quát hóa của mô hình với khả năng nhận diện mẫu đã lặp lại trong bộ sinh. Một phép chia theo dòng có thể đặt các lần chạy tương tự ở hai phía. Chia theo key loại giao key trực tiếp, nhưng các key độc lập vẫn có thể chia sẻ cơ chế tiêm lỗi, mẫu đồ thị và probe. Chia theo họ đặt phép thử khắt khe hơn đối với dạng tình huống chưa gặp trong cùng sandbox. Phép xáo và bỏ cạnh tiếp tục kiểm tra phần tăng nào phụ thuộc chính cấu trúc đã sử dụng.

### 1.1 Câu hỏi nghiên cứu

1. **RQ1.** GNN0 tổng quát sang họ mới đến đâu, và cạnh hoặc đặc trưng cấu trúc đóng góp gì?
2. **RQ2.** GNN1 cần telemetry đích, availability hay context để phát hiện lỗi?
3. **RQ3.** GNN2 xếp hạng nguyên nhân thế nào so với prior tính trên cùng danh sách ứng viên?
4. **RQ4.** Resolver và fallback đóng góp gì cho hybrid khi tính cả các dòng abstain?
5. **RQ5.** GNN-P có chứng minh lợi ích của đồ thị hoặc tái hiện thứ tự suy giảm được không?
6. **RQ6.** Các phương pháp kết hợp P0–P3 và Sequential có thể so sánh ở phạm vi nào?

### 1.2 Đóng góp và phạm vi

Đóng góp thực nghiệm gồm cohort có lineage kiểm được, đánh giá lồng theo key và họ, đối chứng cùng ngân sách, và hiệu chỉnh dùng dự đoán ngoài fold. Đóng góp về kiểm toán là tách quan sát, cảnh báo và ứng viên, công khai mẫu số và khoảng tin cậy, và đối chiếu từng ước lượng với kết quả đã lưu. Các kết quả âm về xếp hạng, lan truyền và fallback giúp xác định điều kiện cần có trước khi dùng pipeline trong vận hành. Phạm vi là COHORT-26, một bộ sinh và nhãn proxy. Các kết luận về dữ liệu thật được trình bày dưới dạng giả thuyết [G].

## 2. Công trình liên quan

| Công trình | Dữ liệu và tín hiệu | Mô hình hoặc hệ thống | Nhãn và giao thức | Khác biệt với LogRCA |
|---|---|---|---|---|
| RCAEval [1] | Benchmark dịch vụ vi mô, telemetry đa nguồn theo tập | So sánh các phương pháp RCA | Sự cố có nguyên nhân gốc để chấm thứ hạng | LogRCA thêm phân loại thực thể, giữ họ ngoài fit và kiểm toán cổng abstain |
| LEMMA-RCA [2] | Nhiều bộ dữ liệu, trong đó có dữ liệu hệ thống có nhiều phương thức | Benchmark RCA và phương pháp đa phương thức | Sự cố có nhãn để đánh giá định vị theo thiết kế của từng bộ | LogRCA truy vết availability và quan hệ DKG trong cùng một bộ sinh |
| TrainTicket [3] | Ứng dụng dịch vụ vi mô có thể triển khai, quan sát theo thiết lập | Hệ thống chuẩn và nghiên cứu thực nghiệm lỗi | Tình huống lỗi được tạo và phân tích trong nghiên cứu đi kèm | Đơn vị hệ thống dịch vụ khác với lịch sử thực thể Kubernetes |
| MicroRCA [4] | Metrics hiệu năng và topology tương tác dịch vụ hoặc tài nguyên | Đồ thị quy kết bất thường giữa các thành phần | Sự cố tiêm trong hệ thống thử nghiệm, xếp hạng thành phần | LogRCA tách DKG tạo theo cutoff, prior nguyên nhân và thử nghiệm lan truyền |

Bảng 1. Định vị các benchmark và phương pháp RCA theo nguồn gốc dữ liệu, tín hiệu, nhãn và giao thức.

RCAEval và LEMMA-RCA cung cấp các thiết kế so sánh trong cùng benchmark. TrainTicket làm rõ vai trò của một hệ thống tái lập khi tạo và quan sát lỗi. MicroRCA là tham chiếu cho cách liên hệ topology với triệu chứng hiệu năng. COHORT-26 tập trung vào chuyển họ trong cùng bộ sinh và khả năng xác minh thông tin sẵn có tại cutoff. Vì nhãn, tập ứng viên và quy tắc chia khác nhau, các điểm số của các công trình này không tạo thành một phép so sánh định lượng với LogRCA.

GAT dùng attention để tổng hợp láng giềng, còn GATv2 điều chỉnh thứ tự phép biến đổi để tăng tính linh hoạt của attention. GRU mô hình hóa chuỗi quan sát bằng các cổng trạng thái. DropEdge làm thưa cạnh trong lúc fit. Những cơ chế này tạo khả năng biểu diễn nhưng đối chứng vẫn cần thiết để đo phần tín hiệu đến từ cấu trúc. [GAT](https://arxiv.org/abs/1710.10903) · [GATv2](https://arxiv.org/abs/2105.14491) · [GRU](https://arxiv.org/abs/1406.1078) · [DropEdge](https://arxiv.org/abs/1907.10903)

Know-Evolve là tham chiếu cho nguyên tắc đưa thời gian vào biểu diễn sự kiện trên đồ thị. Trong LogRCA, DKG chỉ replay đồ thị bằng chứng theo thời điểm và truy nguồn cho từng cạnh. Kuvshinova và Jin cũng tách kiểm toán evidence graph Kubernetes khỏi đánh giá tổng quát hóa và lưu ý tác động của dấu vết kịch bản. [Know-Evolve](https://proceedings.mlr.press/v70/trivedi17a.html) · [Kuvshinova và Jin, bản thảo](https://arxiv.org/abs/2606.08590)

Temperature scaling thay đổi độ sắc xác suất bằng một hệ số học trên dữ liệu hiệu chỉnh. Dự đoán conformal dùng điểm hiệu chỉnh để đặt quy tắc theo hạng. Bảo đảm của conformal phụ thuộc điều kiện trao đổi được. Khi họ hoặc cụm thay đổi, FAR quan sát và CI theo key cần được đọc cùng ngưỡng danh định. [Guo và cộng sự](https://proceedings.mlr.press/v70/guo17a.html) · [Angelopoulos và Bates](https://arxiv.org/abs/2107.07511)

Shortcut learning mô tả việc mô hình khai thác tín hiệu dễ trong phân phối huấn luyện. Chia theo nhóm và bootstrap theo cụm xử lý các phụ thuộc mà việc chia ngẫu nhiên theo dòng dễ bỏ sót. Hyperband và ASHA cung cấp nền tảng phân bổ ngân sách qua các vòng sàng lọc. Triển khai trong nghiên cứu dùng successive halving đồng bộ. [Geirhos và cộng sự](https://arxiv.org/abs/2004.07780) · [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) · [Bootstrap theo cụm](https://doi.org/10.1111/j.1467-9868.2007.00593.x) · [Hyperband](https://www.jmlr.org/papers/v18/16-558.html) · [ASHA](https://arxiv.org/abs/1810.05934)

## 3. Bài toán và kiến trúc

![](figures/pipeline-gnnp.png){width=6.05in}

Hình 1. Sơ đồ pipeline và luồng bằng chứng theo cutoff.

### 3.1 Đơn vị dự đoán và sơ đồ luồng

Một lịch sử đưa vào bài toán phân loại có thực thể đích, quan sát theo thời gian và context có bằng chứng. Một incident đưa vào bài toán xếp hạng có tập ứng viên hữu hạn và gốc proxy quy định trong protocol. DKG được dựng từ các quan sát trước cutoff của từng ví dụ. Đồ thị tạo được có thể còn rời rạc do thiếu liên kết quan sát được. Điều này làm mức bao phủ topology trở thành một phần của hợp đồng, vì các cạnh về sau không thể thay cho thông tin tại thời điểm quyết định.

| Tầng và đầu vào | Nhiệm vụ, mô hình, loss | Đầu ra, đối chứng, chỉ số | Trạng thái |
|---|---|---|---|
| Tiền xử lý, JSON | Cửa sổ, định danh và availability tất định | Tensor hoặc lý do từ chối, kiểm tra tương thích | CÓ |
| GNN0 + resolver, nút đích và tensor | GATv2, CE làm trơn, luật định danh | Kiểu hoặc abstain, RF/MLP, macro-F1 và coverage | CÓ [D] |
| DKG, quan hệ quan sát | Dựng quan hệ theo cutoff, không huấn luyện | Đồ thị có nguồn, kiểm tra thời gian và đối chứng cạnh | CÓ |
| GNN1, chuỗi cửa sổ | GRU, BCE | Điểm alert, RF và ablation context, AUC/AP/FAR | CÓ [D] |
| GNN2, ứng viên hợp lệ | GATv2, listwise có mask | Hạng, prior, Hit@k/MRR | CÓ [D] |
| GNN-P, đồ thị và gốc proxy | PR0–PR4, L1/L2 nghiên cứu | Điểm suy giảm, AP và kiểm tra thứ tự | CÓ [D], thứ tự NOT ESTIMABLE |
| GNN3, đầu vào kết hợp dự kiến | Hành động tự động | Thiếu nhãn và protocol đánh giá | BLOCKED |
| Advisor, bằng chứng theo tầng | Luật và truy xuất | Khuyến nghị cần xác nhận thủ công | CÓ trong replay |

Bảng 2. Hợp đồng nhiệm vụ và trạng thái các tầng.

Các dòng trong bảng phân biệt thiết kế thí nghiệm và khả năng chạy qua cổng tương thích. Một request có thể tạo DKG mà vẫn thiếu tín hiệu để mô hình học chạy. GNN2 xếp hạng ứng viên có mặt, còn GNN-P cần gốc đã chỉ định cho protocol nghiên cứu. Advisor giúp đọc bằng chứng và không mở khóa GNN3. Các trạng thái và trường tối thiểu của JSON được ghi ở Phụ lục F.

**GNN0** nhận lịch sử telemetry của một thực thể đích và đồ thị cửa sổ của nó. Đầu ra là phân phối trên 26 lớp thực thể, với Host bị loại khỏi cohort chính. Resolver ánh xạ trường kind nguồn hoặc API path hợp lệ. Đường dẫn mơ hồ và xung đột dẫn đến abstain. Hybrid dùng quyết định resolver nếu có, sau đó mới xét fallback có ngưỡng. Model-only, resolver-only và hybrid là ba đầu ra có phạm vi khác nhau. [S01]

**GNN1** nhận lịch sử telemetry trước cutoff. Bản full thêm context. Bản no_context giữ phần đặc trưng tiền xử lý còn lại. Bản telemetry_only giữ telemetry đích và biến thiên tương ứng. Đầu ra là điểm nhị phân bình thường/lỗi. Ngưỡng vận hành được đặt trên dữ liệu hiệu chỉnh và áp dụng nguyên trạng lên phần giữ lại. [S25]

**GNN2** nhận đồ thị ứng viên của incident và cho mỗi ứng viên một điểm. Đánh giá xếp hạng trên đúng danh sách ứng viên của từng incident. P0 độc lập dùng đặc trưng thô, độ lệch, bậc và khoảng cách đã cho phép. Ghép tầng xuất hiện ở những thiết kế đối chứng riêng. GNN3 bị chặn vì thiếu dữ liệu đánh giá phù hợp. Hiệu quả end-to-end chưa ước lượng được. [S01]

**GNN-P** nằm giữa GNN2 và GNN3. Đồ thị trước cutoff và gốc ứng viên xác định điểm xuất phát. Nhãn nghiên cứu dựa vào suy giảm đo được ở từng nút. GNN-P đánh giá riêng bằng gold-root proxy. Chế độ predicted-root chưa ước lượng được trong hợp đồng cutoff hiện hành. GNN3 hành động: BLOCKED. Advisor chỉ hỗ trợ rà soát và yêu cầu người xác nhận. [S47]

**Ứng dụng minh họa.** Runtime JSON có cổng tương thích theo ngữ nghĩa đặc trưng sandbox. Trên hai fixture hiện có, phần phân loại dùng resolver, DKG dựng tất định, GNN-P có baseline reachability và Advisor dùng luật. Checkpoint học của đợt cải thiện hiện chưa nối. API có thể trả abstain hoặc degraded khi dữ liệu thiếu. Ảnh replay minh họa chuyển trạng thái và bằng chứng, xem Phụ lục E.

### 3.2 Hợp đồng tích hợp

Đầu vào có định danh ổn định, giới hạn thời gian và dữ liệu cho từng cửa sổ. Tiền xử lý ghi nhận trường thiếu trước bước dựng tensor. Các mô hình học phụ thuộc ngữ nghĩa đặc trưng sandbox. Ứng dụng minh họa pipeline và cổng tương thích. Mô hình học chỉ chạy khi đầu vào đủ đặc trưng sandbox. Đầu ra giữ bốn trạng thái `ok`, `abstain`, `degraded` và `missing_telemetry` để phân biệt hoàn tất, từ chối tự tin, suy giảm khả năng và thiếu quan sát.

## 4. Dữ liệu và giao thức đánh giá

![](figures/distribution.png){width=6.05in}

Hình 2. Phân bố lớp và họ, toàn vùng 1.508 lịch sử development [D]. Số đếm cohort.

**COHORT-26** dùng một bộ sinh sandbox. Manifest gốc ghi Train 864 và Validation 536, chưa vật hóa Test. Manifest split v2 chia cùng 1.400 dòng thành Train 1.018, Validation-v2 255 và Test-carved 127. Mở rộng thêm 665 dòng gồm Validation-new 235 và Test-fresh 430, tổng 2.065. Test-fresh-2 thêm 505 dòng, tổng toàn bộ 2.570. Vùng phát triển chỉ gồm Train và hai Validation, tổng 1.508 dòng. Ba Test đã mở chỉ dùng làm tham chiếu, không tham gia chọn cấu hình. Giữ nguyên 36 bundle nguồn. [S46] [S57]

Nhãn fault ánh xạ từ pha normal → fault → recovery. Có 0 nhãn được người duyệt độc lập. Pilot theo rubric do mô hình thực hiện cho agreement 41,4% [34,3–48,7]. Sáu lớp Certificate, Application, Task, Job, Container và CronJob có nhóm lịch sử với telemetry đích dùng chung, do đó có những trường hợp telemetry đích không đủ để phân biệt lớp. Có 1.860/2.065 dòng với ít nhất một cạnh hợp lệ chạm đích. [S01] [S34]

Key chuẩn hóa gom các lịch sử liên quan qua biến thể tên split. LOFO giữ nguyên một họ bên ngoài và loại khỏi phần fit các key chạm họ đó. Ba tập Test đã mở. Lượt chấm Test-fresh-2 dùng checkpoint khóa trước và chỉ là đối chiếu tham chiếu. Các kết luận chọn cấu hình dựa vào vùng development. [S01]

![](figures/academic-split.png){width=6.05in}

Hình 3. Phân tách theo key, họ và các Test tham chiếu.

### 4.1 Ba giao thức và ý nghĩa suy luận

| Giao thức | Đơn vị giữ riêng | Thông tin có thể còn trùng | Mục đích |
|---|---|---|---|
| Outer theo key | Key chuẩn hóa, inner theo nhóm trong fit | Cơ chế và topology trong cùng họ | Định lượng khả năng chuyển sang lần chạy khác |
| LOFO | Một họ và các key chạm họ | Bộ sinh, nền tảng và tập lớp | Kiểm tra chuyển họ và shortcut |
| Điểm cuối khóa | Các Test đã mở | Phân phối của bộ sinh, kết quả đã công bố | Đối chiếu checkpoint đã khóa, ngoài mọi bước chọn |

Bảng 3. Đơn vị tách, dạng phụ thuộc còn lại và vai trò của từng giao thức.

Trong nested CV, mọi chuẩn hóa và chọn cấu hình nằm bên trong phần fit của outer fold. Tập giữ riêng chỉ tạo dự đoán OOF. CI theo key phản ánh mức phụ thuộc giữa các lịch sử chung key, trong khi bootstrap theo họ làm lộ độ nhạy với họ lớn hoặc hiếm. Không gộp hai CI thành một khoảng. Các Test tham chiếu cho phép so lại báo cáo đã khóa và không được sử dụng để chọn thêm tham số.

### 4.2 Nhãn và khả năng đo

Nhãn fault proxy dựa trên pha kịch bản và cách thu thập dữ liệu gắn với injection. Kiểu thực thể lấy từ nguồn mô tả và quy tắc chuẩn hóa. Gốc proxy lấy theo kịch bản có tập ứng viên hợp lệ. Với lan truyền, một nút chỉ có thể được chấm khi quan sát tiếp diễn đủ cho quy tắc suy giảm. Vì thế mẫu số nút đo được và số incident dương cần đi cùng AP. Độ tương đồng telemetry của sáu lớp là bằng chứng cho cổng resolver-only/abstain, kể cả khi có một số điểm F1 rất cao trong sandbox.


## 5. Phương pháp

Chương này phân biệt mô hình học, luật đọc bằng chứng và phép đối chứng. Ký hiệu được dùng thống nhất ở phần thực nghiệm. Đầu ra runtime chịu thêm cổng tương thích JSON và có thể abstain trước cả bước chọn ngưỡng thống kê. Không thay quyết định đã khóa khi diễn giải lại công thức.

Bảng 4. Ký hiệu chính.

| Ký hiệu | Nghĩa |
|---|---|
| \(i,v,e,t\) | Incident hoặc lịch sử, nút, cạnh và cửa sổ |
| \(c_t,\tau_e\) | Cutoff và thời điểm có thể sử dụng cạnh |
| \(x_v,m_v,h_v\) | Đặc trưng, chỉ báo quan sát và trạng thái ẩn của nút |
| \(\mathcal C_i,r_i\) | Tập ứng viên và hạng của ứng viên gốc proxy |
| \(F,H,U\) | Phần fit, phần giữ ngoài và phần hiệu chỉnh bên trong fit |
| \(\pi_c,T,\lambda\) | Tần suất lớp, nhiệt độ và hệ số chỉnh logit |
| \(g,k,d_r(v)\) | Họ, key chuẩn hóa và số hop có hướng từ gốc |
| \(\bot\) | Quyết định abstain hoặc kết quả không xác định |

### 5.1 Đồ thị bằng chứng tại cutoff

DKG là phép replay đồ thị bằng chứng. Với một cửa sổ, chỉ giữ cạnh có đủ hai đầu quan sát và có bằng chứng sẵn trước cutoff. Khóa thời điểm khả dụng loại trường hợp dữ liệu có timestamp sớm nhưng đến trễ. Kiểu cạnh lưu trong snapshot mô tả nguồn chứng cứ, chẳng hạn sở hữu, tham chiếu cấu hình hoặc chọn thông qua selector.

$$
G_t=(V_t,E_t,\tau),\qquad
E_t=\{(u,v,r):u,v\in V_t,\ \operatorname{available\_at}(u,v,r)<c_t,\ \operatorname{eligible}_t(u,v,r)=1\}.
$$

Phương trình (1). Snapshot và điều kiện nhận cạnh.

Hàm \(\operatorname{eligible}_t\) đại diện cho các điều kiện riêng của loại chứng cứ trong adapter. Ví dụ, một endpoint cần khớp định danh đích trong đúng cửa sổ; quan hệ sở hữu cần UID hợp lệ. Snapshot giữ cả kiểu cạnh, nhưng biểu diễn GNN0 chuẩn dùng cặp đầu mút đã chọn. Do đó, thấy một kiểu cạnh trong snapshot chưa chứng minh mô hình nhận nó dưới dạng embedding riêng. Phân biệt này quyết định cách đọc đối chứng bỏ kiểu quan hệ. [S35]

$$
x_{v,t}=[\,\widetilde{x}_{v,t}\Vert m_{v,t}\,],\qquad
m_{v,t,j}=\mathbf 1\{\text{kênh }j\text{ có quan sát hợp lệ}\}.
$$

Phương trình (2). Đặc trưng và mặt nạ quan sát.

Các cột giá trị và chỉ báo quan sát được giữ cùng nhau. Một giá trị bằng không có thể đi với mặt nạ có quan sát, nên không tương đương một mục thiếu. Padding được che khỏi phép tổng hợp hoặc tập ứng viên. Với GNN-P, nút thiếu đo lường thích hợp bị loại khỏi mẫu số chấm nhãn; mã trạng thái ở mức nút là missing_telemetry. Đây là điều kiện quan sát, không phải một nhãn âm.

### 5.2 GNN0 và phép tổng hợp láng giềng

Ở một attention head, mã dùng hai phép chiếu cho nút nguồn và nút đích. Khi viết dưới dạng ma trận khối, phép cộng hai chiếu tương đương phép nhân trên vector ghép. Softmax nhóm theo nút nhận. Mã có dropout lên attention trong lúc fit, chiếu đích dư, LayerNorm và ELU trước đầu ra lớp.

$$
\begin{aligned}
q_{ji}&=a^\top\operatorname{LeakyReLU}(W_L h_j+W_R h_i),\quad
\alpha_{ji}=\frac{\exp q_{ji}}{\sum_{u:(u,i)\in E_t}\exp q_{ui}},\\
o_i&=\operatorname{ELU}\operatorname{LN}\!\left(W_Rh_i+\sum_{j:(j,i)\in E_t}\alpha_{ji}W_Lh_j\right).
\end{aligned}
$$

Phương trình (3). Attention GATv2 theo cạnh hướng vào.

Các attention head được ghép theo chiều đặc trưng. Đầu GNN0 độc lập còn có kết nối dư bên ngoài module, lấy trung bình trạng thái của vị trí đích qua các cửa sổ rồi chiếu sang logits lớp. DropEdge lấy mặt nạ ngẫu nhiên khi huấn luyện và tắt khi chấm. Đối chứng bỏ cạnh chạy trên một đồ thị rỗng nhưng vẫn có nhánh chiếu đích, nên không đồng nhất với việc để attention nhận giá trị mất kết nối sau khi fit. [S25] [S36]

$$
z_i=W_o\,\operatorname{mean}_{v\in T_i} h_v+b_o,\qquad
L_{\mathrm{type}}=-\frac1{|F|}\sum_{i\in F}\sum_{j=1}^{C}
 \left[(1-\epsilon)\mathbf1(y_i=j)+\epsilon/C\right]\log\operatorname{softmax}(z_i)_j.
$$

Phương trình (4). Readout thực thể và cross-entropy làm trơn nhãn.

\(T_i\) là các vị trí đích qua cửa sổ. Làm trơn nhãn chia một phần khối lượng xác suất trên toàn bộ ontology cố định, còn đánh giá vẫn dùng nhãn proxy rời rạc. Một lớp vắng khỏi phần fit không bị bỏ khỏi mẫu số macro-F1. Nhờ đó, điểm phản ánh cả giới hạn nhận diện lớp khi chuyển họ.

### 5.3 Biến thể cấu trúc và cân bằng của GNN0

B1 tính trung bình và độ lệch chuẩn từ các vị trí có giá trị trong cùng lịch sử đến cửa sổ đang xét, giữ mặt nạ và chặn độ lệch chuẩn nhỏ. B2 nối ba số đếm không định kiểu. Với cạnh có hướng, bậc vào và bậc ra khác số láng giềng duy nhất nếu hai chiều cùng xuất hiện. Tensor đã kiểm tra không có cạnh giữa hai cửa sổ.

$$
b_{v,t}=\bigl[\log(1+d_t^-(v)),\,\log(1+d_t^+(v)),\,
 \log(1+|N_t^-(v)\cup N_t^+(v)\setminus\{v\}|)\bigr].
$$

Phương trình (5). Ba cột bậc và láng giềng của B2.

Phép xáo chung hoán vị toàn bộ bộ ba giữa nút trong từng cửa sổ. Nó giữ phân bố và liên kết giữa ba cột, nhưng phá một phần căn chỉnh giữa nút và bộ ba. Đối chứng xáo riêng chỉ thay một cột. Vì các cột có tương quan và kiến trúc được fit lại, các chênh lệch xáo riêng không cộng được thành phần đóng góp độc lập. [S59] [S60]

$$
a_i^{\rm GIN}=(1+\eta)h_i+\sum_{j\to i}h_j,\qquad
a_i^{\rm SAGE}=[h_i\Vert\operatorname{mean}_{j\to i}h_j],\qquad
a_i^{\rm PNA}=[h_i\Vert u_i\Vert u_i l_i/l_0\Vert u_i l_0/l_i].
$$

Phương trình (6). Tổng hợp trong các biến thể B5.

Trong PNA, \(u_i\) nối trung bình, cực đại và độ lệch chuẩn của các láng giềng đi vào; \(l_i\) là log bậc có chặn sàn, còn \(l_0\) là tham chiếu cố định. Cả ba phép tổng hợp đi qua chiếu tuyến tính, chuẩn hóa và GELU. Thí nghiệm thay toán tử tổng hợp cùng ngân sách; nó kiểm tra khả năng biểu diễn, chưa cô lập cấu trúc hữu ích khi thiếu đối chứng xáo riêng cho kiến trúc.

### 5.4 DRO, DANN và logit adjustment

Group DRO đặt mục tiêu lý tưởng là giảm loss của họ khó nhất. Trong B3, mã xấp xỉ bằng trọng số nhóm nhân theo loss minibatch và chuẩn hóa lại. Tinh chỉnh tối ưu điểm phối hợp macro-F1 chung và macro-F1 worst-family trên vòng trong. Xáo nhãn họ kiểm tra xem nhóm thật có giá trị vượt quá cơ chế tái trọng số.

$$
\min_\theta\max_g L_g(\theta),\qquad
w_g\leftarrow\frac{w_g\exp(\rho\,\widehat L_g)}{\operatorname{mean}_{g'} w_{g'}\exp(\rho\,\widehat L_{g'})},
\qquad
\nabla_h L_{\rm domain}\longmapsto -\gamma\nabla_h L_{\rm domain}.
$$

Phương trình (7). Mục tiêu DRO, cập nhật trọng số và đảo gradient.

Gradient đảo dùng ở B4 cho đầu dự đoán họ, hướng encoder giảm tín hiệu phân biệt họ trong khi đầu miền vẫn học dự đoán họ. Không đồng nhất hóa hai thủ tục: DRO thay trọng số loss theo sai số; DANN truyền gradient từ nhiệm vụ phụ. B6 bổ sung xác suất lớp láng giềng từ teacher cross-fit, tạo đặc trưng theo phần fit và giữ ngoài của từng fold. Mô hình không lấy lớp láng giềng từ nhãn vàng.

$$
\begin{aligned}
w_i&=\pi_{y_i}^{-1/2}\,n_{g_i}^{-1/2},&
L_{\rm B8}&=\frac{\sum_{i\in F}w_i\,\mathrm{CE}_\epsilon(z_i+\lambda\log\pi,y_i)}{\sum_{i\in F}w_i},\\
z_{i,c}^{\rm hậu\ kỳ}&=z_{i,c}^{\rm B2}-\lambda\log\widetilde\pi_c .
\end{aligned}
$$

Phương trình (8). Cân bằng B8 khi fit và chỉnh logit B2 hậu kỳ.

B8 dùng cộng log tần suất trong loss, rồi dùng logits thô khi dự đoán. Chỉnh hậu kỳ B2 là phép trừ riêng trên đầu ra đã lưu với tần suất Laplace của fold fit. Hệ số hậu kỳ được chọn từ tập hiệu chỉnh bên trong phần fit. Hai thủ tục có cùng tên gọi điều chỉnh logit nhưng tác động ở hai thời điểm khác nhau. [S59] [S67]

### 5.5 GNN1 và ngưỡng điểm lỗi

GNN1 độc lập chạy GRU trên dãy đặc trưng đích, dùng trạng thái cuối cho logit lỗi. Di sản GATv2+GRU là cấu hình riêng. Full gồm telemetry và context; no_context giữ phần đặc trưng tiền xử lý ngoài context; telemetry_only chỉ giữ telemetry đích và biến thiên tương ứng. So sánh ba chế độ dựa vào cùng đơn vị lịch sử.

$$
\begin{aligned}
z_t&=\sigma(W_zx_t+U_zh_{t-1}+b_z),&
r_t&=\sigma(W_rx_t+U_rh_{t-1}+b_r),\\
\widehat h_t&=\tanh(W_hx_t+b_h+r_t\odot(U_hh_{t-1}+b'_h)),&
h_t&=(1-z_t)\odot\widehat h_t+z_t\odot h_{t-1},\quad p=\sigma(w^\top h_K+b).
\end{aligned}
$$

Phương trình (9). Cổng cập nhật, cổng đặt lại và điểm lỗi.

Cách viết cổng đặt lại phía sau chiếu hồi quy phù hợp GRU của PyTorch. Loss là binary cross-entropy trên logit, có làm trơn nhãn nhị phân trong lượt audit. AUC mô tả khả năng sắp thứ tự dương và âm; AP nhạy với tỷ lệ dương. Các thước đo xếp hạng không thay thế phép đo tại ngưỡng.

$$
j=\lceil(n_-+1)(1-\alpha)\rceil,\qquad
s_\alpha=\operatorname{nextafter}(s^-_{(j)},+\infty),\qquad
\operatorname{FAR}=\frac{\sum_{i:y_i=0}\mathbf1(p_i\ge s_\alpha)}{\#\{i:y_i=0\}}.
$$

Phương trình (10). Ngưỡng theo hạng điểm âm OOF và FAR thực.

Chỉ số ngoài miền dùng giá trị lớn hơn một. Ngưỡng hiệu chỉnh dùng điểm âm Train OOF và được giữ nguyên trên tập chấm. Khả năng chuyển ngưỡng qua họ là câu hỏi thực nghiệm, vì điều kiện trao đổi được có thể suy yếu. Báo FAR cùng recall để người đọc thấy chi phí giảm báo động. [S27] [S40]

### 5.6 GNN2, ứng viên và prior

\(s_{ic}\) là điểm của ứng viên \(c\) trong incident \(i\). Mask loại phần đệm. Loss chuẩn so sánh ứng viên gốc với các ứng viên hợp lệ cùng incident; mã audit còn làm trơn trên chính tập hợp đó. GNN2 độc lập không dùng điểm GNN1 làm đầu vào. Sequential và late fusion có hợp đồng riêng.

$$
\begin{aligned}
p_{ic}&=\frac{\exp(s_{ic})}{\sum_{a\in\mathcal C_i}\exp(s_{ia})},&
L_i&=-(1-\epsilon)\log p_{ic_i^*}-\frac{\epsilon}{|\mathcal C_i|}\sum_{a\in\mathcal C_i}\log p_{ia},\\
\operatorname{Hit@k}&=\frac1N\sum_i\mathbf1(r_i\le k),&
\operatorname{MRR}&=\frac1N\sum_i r_i^{-1}.
\end{aligned}
$$

Phương trình (11). Loss listwise và thước đo theo incident.

Candidate count tác động mạnh tới mức random. Vì vậy prior và mạng được so trên danh sách ứng viên trùng nhau. Với tie, phép chấm dùng thứ hạng theo quy tắc khóa trong bộ chấm, thay vì xem tổng số ứng viên như số dòng độc lập. Priors chỉ đọc phần fit của fold.

$$
s_{\rm class}(c)=\widehat P_F(\operatorname{kind}(c)\mid\text{root}),\qquad
s_{\rm cond}(c)=
\begin{cases}
\widehat P_F(\operatorname{kind}(c)\mid m_i,b_i,\text{root}),&(m_i,b_i)\text{ đã thấy},\\
s_{\rm class}(c),&\text{khi cần backoff}.
\end{cases}
$$

Phương trình (12). Prior lớp và prior có điều kiện.

\(m_i\) mô tả lớp ứng viên có biến thiên quan sát lớn nhất khi khả dụng, còn \(b_i\) là bucket kích thước danh sách. Thực thi dùng số đếm đã làm trơn và backoff theo mức hỗ trợ; ký hiệu \(\widehat P_F\) bao hàm quy tắc đó. Prior thắng mạng trên giao thức đã khóa là một kết quả chính, vì prior giúp đánh giá xem topology và feature thêm có vượt tín hiệu phân bố sẵn có hay không. [S26]

### 5.7 Hiệu chỉnh và hybrid chọn lọc

Temperature scaling tối ưu NLL trên logits hiệu chỉnh. Nhiệt độ dương không đổi argmax trong một phân phối. Các score max probability, margin và negative entropy được đối chiếu theo AURC vòng trong; chọn score trước khi đánh giá held-out. Chính sách hybrid đánh giá resolver trước fallback, và sáu lớp đã khóa dùng resolver hoặc abstain.

$$
T^*=\arg\min_{T>0}-\sum_{i\in U}\log \operatorname{softmax}(z_i/T)_{y_i},\qquad
\ell_{\rm CP}(k,n)=
\begin{cases}0,&k=0,\\ \operatorname{Beta}^{-1}(\alpha/2;k,n-k+1),&k>0.\end{cases}
$$

Phương trình (13). Nhiệt độ và cận dưới Clopper–Pearson.

Mỗi key có nhận dự đoán được tính thành công nếu toàn bộ dòng được nhận trong key đều đúng. Chọn ngưỡng có độ phủ lớn nhất thỏa \(\ell_{\rm CP}\) tối thiểu đã khóa. Nếu không có ngưỡng đạt yêu cầu, fallback từ chối hết ở fold đó. AURC trong mã là trung bình rủi ro trên các prefix sắp theo điểm; khi chọn ứng viên ngưỡng, các điểm bằng nhau đi thành nhóm. [S27] [S62]

$$
R(x)=
\begin{cases}
r(x),&r(x)\ne\bot,\\
\arg\max_c z_c,&r(x)=\bot,\ s(x)\ge\gamma,\ \text{lớp được phép fallback},\\
\bot,&\text{trường hợp còn lại},
\end{cases}
\quad
\operatorname{Acc}_{all}=\frac{\sum_i\mathbf1\{R(x_i)=y_i\}}{N}.
$$

Phương trình (14). Quy tắc hybrid và accuracy toàn tập.

Bảng hai nhân hai tách theo resolver có quyết định hay không và fallback nhận hay từ chối. Accuracy toàn tập tính abstain vào mẫu số. Model-only trên nhóm resolver bỏ qua chấm argmax trên toàn bộ nhóm và không phụ thuộc ngưỡng. Đường risk–coverage là một chẩn đoán riêng: nó thay đổi phần được giữ khi quét score, không thay đổi quy tắc vận hành đã khóa. [S62] [S68]

### 5.8 Tổ hợp tác vụ theo phương pháp của thầy

P0 dùng các mô hình độc lập. P1 không áp dụng do ontology của GNN0, nhãn nhị phân của GNN1 và tập ứng viên biến đổi của GNN2 khác nhau; phép cộng hoặc trung bình trực tiếp logits không có ánh xạ đích chung. P2 chia sẻ kiến trúc theo cấu hình đã khóa và chỉ mở head, adapter phù hợp sau backbone. Không có nhánh outcome đủ điều kiện cho GNN3.

$$
L_{\rm P2}=\sum_{k\in\mathcal K_{\rm eligible}}\lambda_k L_k,\qquad
z_i^{\rm P3}=[\ell_0(i)\Vert\ell_1(i)]
\quad\text{hoặc}\quad
z_{ic}^{\rm P3}=[\ell_0(i)\Vert\ell_1(i)\Vert a_{ic}].
$$

Phương trình (15). Joint fine-tuning và đầu vào late fusion theo đích.

\(\ell_0,\ell_1\) là logits thô từ dự đoán ngoài fold hoặc từ mô hình Train áp lên held fold; \(a_{ic}\) là phần đặc trưng riêng ứng viên theo adapter. P3 phân loại thực thể và lỗi qua head CNN hoặc Dense tùy đích. Nhánh xếp hạng dùng feature ghép theo anchor; triển khai áp asinh trước CNN/Dense. Công thức khái niệm ghép đủ các logits không hàm ý nhét chung ba tensor có ontology khác nhau. Sequential là đối chứng chuyển thông tin qua một anchor. Mục tiêu 88% có trạng thái NOT ESTIMABLE vì endpoint chung và nhánh hành động chưa đủ bằng chứng. [S01]

### 5.9 GNN-P, suy giảm và đồ thị đối chứng

Mục tiêu GNN-P là suy giảm đo được ở nút ngoài gốc trên đồ thị trước lỗi. Chuỗi đo dùng log1p; với lịch sử bình thường \(B\), tâm là median và thang đo dùng MAD có sàn. Nhãn v1 yêu cầu hai cửa sổ liên tiếp vượt cả giới hạn theo thang và độ lệch cực đại đã thấy ở nền. Đây là nhãn thay đổi của quan sát, chưa xác định trực tiếp hậu quả do một cạnh gây ra.

$$
\begin{aligned}
m&=\operatorname{median}(B),\quad s=\max(0.05,1.4826\,\operatorname{MAD}(B)),\\
I_t&=\mathbf1\{|\log(1+x_t)-m|>\max(ks,\max_{b\in B}|b-m|)\}.
\end{aligned}
$$

Phương trình (16). Suy giảm đo được trong v1.

Ở v2, ngưỡng từng kênh được đặt theo điểm bất thường từ đối chứng bình thường của các họ khác; mục tiêu FPR được khảo sát ở 1%, 2% và 5%. Với cỡ mẫu hiệu chỉnh \(n\) và mức \(\alpha\), mã chọn điểm thứ \(\lceil(n+1)(1-\alpha)\rceil\) trong dãy đã sắp, hoặc vô cực khi hạng vượt số điểm. Quy tắc ba cửa sổ lấy onset tại cửa sổ đầu nếu cả ba điểm của một kênh vượt ngưỡng. Quy tắc hai nhóm lấy thời điểm sớm nhất mà hai nhóm chỉ số trở lên cùng vượt ngưỡng. Null rate tính riêng từ cửa sổ bình thường. Phép đo còn phụ thuộc vào telemetry và cách sinh sandbox. [S51] [S63]

$$
s_{\rm PR0}(v)=\exp[-0.7d_r(v)],\qquad
s_{\rm PR2}(v)=(1+d_r(v))^{-1},\qquad
p^{(t+1)}=(1-\alpha)A^\top p^{(t)}+\alpha e_r.
$$

Phương trình (17). Hop decay, nghịch đảo hop và khuếch tán cá nhân hóa PR1.

Ma trận \(A\) chuẩn hóa theo hàng, phân phối sang láng giềng đi ra; nút không có cạnh đi ra gửi lại khối lượng cho chính nó. PR3 dùng prior theo kind khi tin cậy. Cấu hình đã đo dùng tỷ lệ chung từ phần fit. PR4 xếp hạng theo hoán vị điểm PR0 trong từng nhóm bậc của cùng incident. Đối chứng giữ bậc của L2 hoán đổi đầu mút cạnh, giữ bậc hướng vào và ra. L1 là logistic trên đặc trưng nút. L2 cập nhật bằng mean láng giềng hai tầng và chấm ba mốc thời gian tích lũy. L2 bỏ cạnh và L2 chỉ khoảng cách kiểm tra tín hiệu sống sót khi bỏ truyền thông điệp hoặc bỏ phần đặc trưng khác. [S47] [S54]

### 5.10 Giao thức, thước đo và cổng kết luận

Vòng ngoài tách theo key hoặc theo họ. LOFO loại khỏi fit mọi key chạm vào họ giữ ngoài. Vòng trong chỉ truy cập phần fit. Các phép xáo hoặc bỏ tín hiệu giữ cùng roster và ngân sách so với đối chứng được ghép. Thử nghiệm dùng successive halving đồng bộ, dựa trên nguyên tắc phân bổ ngân sách từ ASHA; điểm các rung quyết định số ứng viên được nâng lên.

$$
\operatorname{MacroF1}=\frac1C\sum_{c=1}^C\frac{2TP_c}{2TP_c+FP_c+FN_c},\qquad
\operatorname{AP}=\sum_j(R_j-R_{j-1})P_j .
$$

Phương trình (18). Macro-F1 và Average Precision.

Term F1 có mẫu số bằng không nhận giá trị bằng không. \(P_j,R_j\) được tính ở các điểm thay đổi ngưỡng trong thứ hạng, với nhóm tie được xử lý cùng nhau. Vì thế AP khác một phép nội suy hình thang đơn giản. GNN2 thêm Hit@k và MRR theo incident, còn GNN1 báo AUC và AP theo lịch sử đủ điều kiện.

$$
\operatorname{ECE}=\sum_b\frac{|B_b|}{N}|\operatorname{acc}(B_b)-\operatorname{conf}(B_b)|,\qquad
\operatorname{cov}(\gamma)=\frac{|\{i:s_i\ge\gamma\}|}{N},\qquad
\operatorname{risk}(\gamma)=1-\operatorname{acc}(\{i:s_i\ge\gamma\}).
$$

Phương trình (19). Sai số hiệu chỉnh và đường risk–coverage.

ECE dùng các bin đồng chiều rộng như mã, và bỏ bin rỗng. Rủi ro được xác định khi có ít nhất một dự đoán nhận. ECE mô tả chất lượng xác suất, không bảo đảm một quy tắc abstain còn đúng khi dữ liệu chuyển họ. Nhóm resolver bỏ qua cần xem đường riêng vì nhóm dễ đã được giải bằng nguồn.

$$
\begin{aligned}
\Delta&=M_{\rm model}-M_{\rm base},\quad
\Delta_b^*=M_{\rm model}(S_b)-M_{\rm base}(S_b),\\
\operatorname{Pass}&=\mathbf1\{\ell_{\rm key}(\Delta)>0\land
 \Delta_{\rm shuffle}\le\tfrac12\Delta\land W_{\rm model}\ge W_{\rm base}\}.
\end{aligned}
$$

Phương trình (20). Bootstrap ghép cặp và cổng cải thiện.

\(S_b\) là phép lấy mẫu lại theo cụm: cùng key, họ hoặc incident được lấy cho cả hai cấu hình trong một lượt. \(W\) lấy F1 thấp nhất qua các họ theo lớp có mặt tại họ đó. CI cơ bản và bản kiểm tra bao điểm được ghi trong artifact; mốc từ các protocol khác nhau không được ghép cặp. Tăng ở split key mà thiếu bằng chứng ở LOFO được đọc như dấu hiệu ghi nhớ họ. Khi worst-family cùng bằng không, điều kiện không giảm chỉ có ý nghĩa hình thức. [S48] [S49] [S59]


## 6. Thiết lập thực nghiệm

Vòng ngoài giữ key hoặc họ. Vòng trong chia theo key của phần fit. Giai đoạn độc lập ban đầu chỉ sàng lọc 3 cấu hình, với shortlist 1 và 5 seed refit. Quy tắc 1-SE chọn cấu hình đơn giản trong phạm vi sai số của cấu hình dẫn đầu, song shortlist một ứng viên giới hạn ý nghĩa phép so sánh. GNN0 và GNN1 có cùng bộ siêu tham số cuối ở đợt đầu theo bảng lưu. Audit sau đó tách không gian theo tác vụ, ghi 36 cấu hình mỗi thuật toán và outer fold. [S25] [S38]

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

**Bảng 5. Không gian audit trong vòng trong.** Đây là thông số thiết kế, không có CI. Nguồn triển khai lưu trong chỉ mục. [S39]

| Audit | LR | WD | Width/depth/heads | Dropout/Edge/smooth | Tham số |
| --- | --- | --- | --- | --- | --- |
| gnn0/audit | 0.002963 | 0.000155 | 64/2/2 | 0.223/0.049/0.014 | 19802 |
| gnn1/audit | 0.001896 | 0.008428 | 64/2/4 | 0.267/0.000/0.026 | 54849 |
| gnn2/audit | 0.000897 | 0.019526 | 32/2/2 | 0.322/0.249/0.029 | 7297 |

**Bảng 6. Cấu hình P0-audit khóa.** Thông số mỗi seed, số tham số từ checkpoint. AdamW, batch 192, 12 epoch ở lượt fit cuối, seed 1305–1309. [S25]

Neural halving chạy các rung 1/3/8 epoch và RF chạy 12/32/80 cây. Có 36/9/3 ứng viên trước mỗi rung. Hai rung đầu dùng một inner fold, rung cuối dùng ba. GNN0 chọn theo macro-F1, GNN1 theo AP và GNN2 theo MRR. MLP và RF có lượt tìm riêng trong các so sánh phù hợp. Phép so sánh dùng CI ghép cặp theo key. [S39]

![](figures/sensitivity.png){width=5.7in}

Hình 4. Learning rate và điểm inner screen của 36 cấu hình mỗi tầng. Mô tả đồng biến, không có CI và không tách tác động riêng của learning rate.

Đợt B1–B8 dùng CPU và successive halving đồng bộ, với 30 ứng viên cho mỗi outer fold và biến thể. Lịch neural giữ 8, 3 rồi 1 ứng viên qua các rung 1/3/8 epoch. Lượt refit dùng 12 epoch hoặc 120 cây tùy mô hình, với 5 seed 1305–1309. Kiểm toán checkpoint ghi 23 fold tiếp tục trùng hash. Cấu hình CPU cụ thể không được ghi trong sổ nguồn khóa. [S48] [S49] [S65]

## 7. Kết quả và phân tích theo câu hỏi nghiên cứu

Các kết quả [D] dùng development COHORT-26 và nhãn proxy. [R] đánh dấu đại lượng đo được trong phạm vi dữ liệu và hợp đồng đã nêu. [G] đánh dấu giả thuyết giải thích. Mỗi so sánh dưới đây giữ cùng đơn vị chấm và ghi rõ khi đối chiếu hồ sơ lịch sử khác ngân sách.

### 7.1 RQ1 · Phân loại thực thể và giá trị của topology

RQ1 kiểm tra mô hình trên key chưa gặp và trên họ chưa gặp. Bảng so sánh dùng cùng tập dòng và ngân sách của đợt B1–B8. Cột CI ghi chênh lệch LOFO ghép cặp với GNN0-I, để tránh đọc chênh lệch hai CI biên như một CI của hiệu. Các số vắng ở từng thiết kế được để trống có giải nghĩa. Bảng ablation DKG đầy đủ thuộc Phụ lục C.

| Cấu hình | Key | LOFO | Worst-family | F1 = 0 | Δ CI key |
| --- | --- | --- | --- | --- | --- |
| GNN0-I cùng ngân sách | 0.403 | 0.147 | 0.000 | 18 | [0.000, 0.000] |
| RF | 0.306 | 0.117 | 0.000 | 14 | [-0.059, -0.003] |
| LightGBM | 0.318 | 0.119 | 0.000 | 15 | [-0.052, -0.003] |
| MLP | 0.160 | 0.079 | 0.000 | 21 | [-0.091, -0.043] |
| B1 | 0.412 | 0.148 | 0.000 | 19 | [-0.010, 0.008] |
| B1 xáo | 0.410 | 0.135 | 0.000 | 20 | [-0.036, 0.006] |
| B1 LightGBM | 0.320 | 0.137 | 0.000 | 12 | [-0.037, 0.015] |
| B2 | 0.637 | 0.278 | 0.000 | 12 | [0.111, 0.154] |
| B2 xáo | 0.487 | 0.205 | 0.000 | 13 | [0.035, 0.076] |
| B3 | 0.609 | 0.332 | 0.000 | 13 | [0.152, 0.219] |
| B3 xáo | 0.600 | 0.247 | 0.000 | 13 | [0.083, 0.121] |
| B4 | 0.632 | 0.260 | 0.000 | 13 | [0.093, 0.135] |
| B4 xáo | 0.636 | 0.277 | 0.000 | 12 | [0.112, 0.152] |
| B5 PNA | 0.651 | 0.254 | 0.000 | 13 | [0.087, 0.128] |
| B5 GIN | 0.597 | 0.248 | 0.000 | 12 | [0.079, 0.123] |
| B5 GraphSAGE | 0.638 | 0.221 | 0.000 | 13 | [0.060, 0.091] |
| B6 | 0.718 | 0.292 | 0.000 | 14 | [0.124, 0.167] |
| B6 xáo | 0.638 | 0.295 | 0.000 | 13 | [0.116, 0.180] |
| B7 | 0.710 | 0.290 | 0.000 | 13 | [0.124, 0.164] |
| B8 | 0.694 | 0.412 | 0.000 | 10 | [0.231, 0.298] |
| B8 trên GNN0-I | — | 0.254 | 0.000 | 13 | [0.074, 0.136] |
| B8 xáo cấu trúc | — | 0.335 | 0.000 | 12 | [0.157, 0.218] |
| B8 xáo nhãn | — | 0.047 | 0.000 | 21 | [-0.134, -0.075] |
| B2 chỉnh logit | — | 0.320 | 0.000 | 12 | [0.152, 0.193] |

Bảng 7. RQ1, macro-F1 và đối chứng cùng ngân sách [D]. Dấu — là thiếu thiết lập so sánh. [S59] [S61]

![](figures/academic-key-lofo.png){width=6.05in}

Hình 5. Khoảng cách key–LOFO, 1.508 lịch sử [D]. Thanh CI 95% theo key. [S59] [S61]

Điểm key thường cao hơn LOFO, phù hợp với giả thuyết rằng bộ sinh tạo dấu vết ổn định trong họ [G]. Baseline RF, LightGBM và MLP giúp kiểm tra xem mô hình phi đồ thị khai thác được bao nhiêu từ vector của nút. Các đối chứng xáo nhãn, thay đổi nhóm và bỏ cạnh trả lời các câu hỏi khác nhau. Xáo nhãn phá quan hệ giữa đầu vào và đích, còn bỏ cạnh vẫn giữ một phần thông tin nút. Worst-family bằng 0 giới hạn cả kết quả qua cổng B2.

![](figures/academic-b2-contrast.png){width=6.05in}

Hình 6. Đối chứng đặc trưng B2, LOFO, n=1.508 [D]. Hiệu xáo chung lấy chiều B2 trừ đối chứng, các hiệu còn lại theo mốc đã đăng ký. Thanh CI 95% theo key. [S60]

Xáo riêng bậc vào tăng 0,035, trong khi bậc ra và số láng giềng có hiệu ứng giảm điểm. Khi xáo chung, mất 56,2% mức tăng, còn bỏ cạnh gây suy giảm lớn hơn. Hiệu ứng của các can thiệp chồng nhau, nên phần tăng còn lại không thể phân bổ bằng cách cộng các thanh. Cách dựng topology ở sandbox giải thích hợp lý vì sao cấu trúc edge chứa tín hiệu [G]. Cần xác nhận độc lập ngoài bộ sinh trước khi dùng đặc trưng như bằng chứng phân loại. [S60]

![](figures/academic-b2-classes.png){width=4.95in}

Hình 7. F1 theo lớp của B2 LOFO, n=1.508 [D]. Màu nâu chỉ sáu lớp resolver-only/abstain. Điểm ngoài fold, không có CI từng lớp. [S60] [S66]

Trong 20 lớp ngoài nhóm resolver-only, B2 vẫn có 9 lớp F1 bằng 0: Deployment, HPA, PV, PVC, Pod, Role, RoleBinding, StorageClass và Volume. Sáu lớp resolver-only được tô riêng để đọc các lỗi và độ lệch phân bố trong sandbox. Điểm cực cao trên một số lớp có thể đi cùng ít dạng topology ở nút đích [G]. Không dùng các điểm đó làm kết quả của sáu lớp trong chức năng vận hành. Các cặp nhầm lớn và họ có điểm bằng 0 được mô tả tại Phụ lục G. [S59] [S60] [S66]

Đợt mới dùng 1.508 dòng COHORT-26, 259 key và 19 họ. Fit và hiệu chỉnh giữ riêng họ và khử giao key. Cổng kết luận yêu cầu CI theo key dương, xáo làm mất ít nhất một nửa mức tăng và họ yếu nhất không giảm. [S48] [S49]

Trên vùng phát triển COHORT-26, bậc vào, bậc ra và số láng giềng nâng macro-F1 LOFO của B2 từ 0,147 lên 0,278. Xáo chung ba cột làm mất 56,2% mức tăng. Tác động phụ thuộc vào cấu trúc cạnh của bộ sinh sandbox. Chưa kiểm chứng trên JSON thật. Điểm tuyệt đối còn thấp, worst-family bằng 0 và chín trong 20 lớp còn lại có F1 bằng 0. Xáo riêng bậc vào làm điểm tăng, còn xáo bậc ra và số láng giềng làm điểm giảm. Các kết quả này chưa tách được đóng góp độc lập của từng cột. [S59] [S60]

Phần mức tăng B8 mất đi theo tỷ lệ lần lượt là 0.291 khi xáo cấu trúc và 1.381 khi xáo nhãn fit. B8 chưa qua toàn bộ cổng đã ghi trước. B8 trên đầu vào gốc kiểm tra phần thay đổi do loss và cân bằng lớp, nhóm. B2 chỉnh logit dùng đầu ra đã lưu, chọn hệ số trong fold trong. Số dự đoán và F1 từng lớp có trong audit. [S59] [S66]

B8 hơn B2 chỉnh logit hậu kỳ 0.092 macro-F1 LOFO. CI ghép cặp theo key là [0.064, 0.118] và theo họ là [0.048, 0.192]. [S67]

Bảy lớp có support nhỏ nhất có 182 mẫu. B8 gọi nhóm này 178 lần, với 26 dự đoán đúng lớp. B8 trên đầu vào GNN0-I gọi nhóm này 494 lần. Đây là dấu hiệu dịch phân bố dự đoán. [S59]

Giữ resolver-only/abstain cho Certificate, Application, Task, Job, Container và CronJob. Số liệu F1 trần của sáu lớp được giữ trong audit. Ba lớp đầu mỗi lớp có 57 lịch sử tập trung trong hai họ. Ba lớp cuối mỗi lớp có 26 lịch sử trong một họ. [S60] [S66]

B2 tăng 0,131 macro-F1 LOFO, với CI ghép cặp theo key [0,111; 0,154] và theo họ [0,088; 0,215]. Họ yếu nhất giữ 0,000. B1 cho hiệu gần 0 với CI chứa 0. B3 là thăm dò: xáo họ chỉ làm mất 45,9% mức tăng, và CI theo họ của B3 so với B2 chứa 0 [−0,0038; +0,1277]. Trên lượt key được đối chiếu, B3 thấp hơn B2 0,0273. Các kết quả này không hỗ trợ chọn B3. [S60] [S61]

![](figures/gnn0.png)

Hình 8. Ablation DKG, key và LOFO trên 1.508 dòng. CI 95% theo key.

Full, bỏ cạnh, topology-only, xáo giữ bậc, hoán vị nhãn, availability kèm topology và các phép bỏ biến được đối chiếu trên cùng fold. Bản bỏ kiểu cạnh và bản bỏ lớp láng giềng hiển thị điểm full vì biểu diễn chuẩn đã thiếu hai đầu vào đó. Cạnh gốc và xáo giữ bậc đạt 0,176 và 0,175 macro-F1 LOFO. Bỏ cạnh còn 0,081, topology-only đạt 0,010. Xáo thay đổi endpoint ở 556/1.508 dòng. CI ghép cặp của xáo so với full là [−0,003, 0,002]. Mẫu bậc và availability là lời giải thích phù hợp. Phép thử chưa cô lập được đóng góp riêng của số cạnh và bậc. [S01]

### 7.2 RQ2 · Nguồn tín hiệu phát hiện lỗi

Mục tiêu là kiểm tra xem hiệu quả có còn cao khi tước context, giữ telemetry nút đích hoặc chỉ giữ chỉ báo có dữ liệu. So sánh lượng hóa giá trị dự báo trong sandbox. Bản ablation context và bản độc lập v1 có thiết lập khác, vì vậy bảng chỉ gộp các hàng với nhãn hồ sơ rõ.

| Hồ sơ LOFO | Biến thể | AUC |
| --- | --- | --- |
| Ablation | full_replay | 0.841 [0.806, 0.873] |
| Ablation | Bỏ joint probe | 0.750 [0.711, 0.785] |
| Ablation | Chỉ joint probe + telemetry | 0.665 [0.631, 0.704] |
| v1 độc lập | full | 0.861 [0.830, 0.887] |
| v1 độc lập | no_context | 0.549 [0.513, 0.583] |
| v1 độc lập | telemetry_only | 0.540 [0.512, 0.568] |
| v1 độc lập | RF phi ngữ nghĩa | 0.647 [0.607, 0.685] |
| Hồ sơ availability | GNN1 availability-only | — |

Bảng 8. RQ2, n=1.508 lịch sử [D]. Dấu — biểu thị chưa đối chiếu được một ablation GNN1 cùng hồ sơ. [S01] [S40]

![](figures/gnn1.png){width=6.05in}

Hình 9. Ablation context, key và LOFO, n=1.508 [D]. AUC và CI 95% theo key. [S40]

Joint probe dễ cải thiện AUC vì nó có thể ghi trạng thái của cùng thành phần chịu injection. Availability là đối chứng cần thiết vì một trường bị thiếu có thể phụ thuộc loại kịch bản. Full duy trì điểm cao hơn khi loại một nhóm, nhưng mức giảm lớn của joint probe cho biết không nên quy hiệu quả cho cả chuỗi GRU. Kết quả telemetry-only gần mức thấp hơn RF phi ngữ nghĩa củng cố cách đọc này. Ngưỡng FAR bên dưới trả lời việc vận hành ở một điểm chứ để AUC đo khả năng xếp hạng trên tất cả ngưỡng. [S01] [S40]

| Nguồn OOF | n | FAR mục tiêu | FAR thực [CI] | Recall [CI] |
| --- | --- | --- | --- | --- |
| train-v2 | 1018 | 0.01 | 0.006 [0.000, 0.019] | 0.491 [0.415, 0.567] |
| train-v2 | 1018 | 0.025 | 0.021 [0.001, 0.050] | 0.526 [0.447, 0.604] |
| validation-v2 | 255 | 0.01 | 0.018 [0.000, 0.059] | 0.352 [0.201, 0.522] |
| validation-v2 | 255 | 0.025 | 0.018 [0.000, 0.059] | 0.418 [0.267, 0.594] |
| validation-new | 235 | 0.01 | 0.000 [0.000, 0.000] | 0.500 [0.368, 0.689] |
| validation-new | 235 | 0.025 | 0.048 [0.000, 0.121] | 0.500 [0.368, 0.689] |

Bảng 9. Đối chiếu FAR và recall ở ngưỡng khóa. [S01]

Các điểm vận hành giữ nguyên ngưỡng đã fit từ Train OOF. Khoảng tin cậy rộng ở tập nhỏ cần được đọc cùng số lịch sử. [S01]

### 7.3 RQ3 · Xếp hạng nguyên nhân so với prior

Ba dòng prior và dòng mô hình dùng cùng danh sách ứng viên hợp lệ. Hit@1 và Hit@3 đo vị trí quyết định đầu, MRR vẫn phản ánh khi gốc nằm sau hạng đầu. Dòng random cho biết độ khó nền phụ thuộc kích thước tập ứng viên. So sánh chính cần prior học từ fit vì một số kiểu thực thể xuất hiện như gốc thường xuyên hơn.

| Phương pháp | Hit@1 | Hit@3 | MRR |
| --- | --- | --- | --- |
| random | 0.194 [0.176, 0.212] | 0.540 [0.502, 0.578] | 0.425 [0.403, 0.445] |
| class_prior | 0.396 [0.326, 0.459] | 0.767 [0.704, 0.821] | 0.614 [0.562, 0.651] |
| conditional_prior | 0.403 [0.339, 0.471] | 0.775 [0.719, 0.829] | 0.626 [0.583, 0.668] |
| GNN2-I v1 | 0.300 [0.240, 0.358] | 0.696 [0.638, 0.763] | 0.533 [0.487, 0.574] |

Bảng 10. RQ3, prior và GNN2-I v1 trên cùng danh sách ứng viên LOFO, n=227 incident [D]. CI 95% theo key. [S01]

![](figures/academic-root.png){width=6.05in}

Hình 10. Hit@1 và CI 95% theo key, LOFO, n=227 incident [D]. [S01]

Class prior và prior có điều kiện đạt điểm quan sát cao hơn GNN2-I v1 trong bảng. Dịch chuyển phân phối kiểu ứng viên giữa các họ là một cách giải thích hợp lý cho độ khó của mô hình [G]. Prior có điều kiện còn khai thác thông tin loại ứng viên, vì vậy đối chiếu với random đơn thuần có thể phóng đại tín hiệu học được. Kết luận giới hạn ở danh sách ứng viên proxy. Pipeline không kiểm chứng nguyên nhân mà DKG hoặc tiêu chí dựng set đã bỏ khỏi danh sách. [S01]

#### Đối chiếu điểm cuối đã khóa [R]

| Thước đo | n | Audit khóa | RF khóa | v1 khóa |
| --- | --- | --- | --- | --- |
| gnn0 macro_f1 | 505 | 0.377 [0.366, 0.413] | 0.260 [0.242, 0.332] | 0.378 [0.367, 0.415] |
| gnn1 auc | 505 | 0.947 [0.908, 0.976] | 0.748 [0.682, 0.808] | 0.946 [0.904, 0.976] |
| gnn2 hit_at_1 | 50 | 0.240 [0.120, 0.377] | 0.400 [0.250, 0.540] | 0.480 [0.327, 0.623] |

Bảng 11. Test-fresh-2 đã mở, cùng sandbox. CI 95% theo key. [S24]

Các checkpoint và RF được khóa trước khi chấm một lượt. Checkpoint v1 xuất hiện như một đối chiếu đã khóa trước. Chênh lệch Hit@1 GNN2-audit so với RF có CI chứa 0. Điểm v1 cao hơn về mặt điểm ước lượng trên tập này. Thứ tự đánh giá và quy tắc khóa loại trừ việc dùng quan sát đó để chọn cấu hình. [S24] [S01]

### 7.4 RQ4 · Resolver, fallback và độ phủ

Đầu ra fallback phải được đọc riêng trên những dòng resolver không có quyết định. Accuracy toàn tập tính các trường hợp abstain trong mẫu số. Hai bản hybrid có cùng định nghĩa đúng toàn tập, nhưng checkpoint lịch sử và các cổng hiệu chỉnh thuộc các lượt được ghi riêng. Các ô resolver đã phủ kiểm tra độ chồng lấp, không thể cộng thêm như lợi ích của mô hình.

| Outer | Resolver / fallback | n | Accuracy |
| --- | --- | --- | --- |
| Key | covers/accepts | 34 | 1.000 |
| Key | covers/rejects | 989 | 1.000 |
| Key | abstains/accepts | 366 | 0.959 |
| Key | abstains/rejects | 119 | 0.000 |
| LOFO | covers/accepts | 71 | 1.000 |
| LOFO | covers/rejects | 952 | 1.000 |
| LOFO | abstains/accepts | 265 | 0.740 |
| LOFO | abstains/rejects | 220 | 0.000 |

Bảng 12. RQ4, bảng hai nhân hai của hybrid lịch sử theo outer. [S01]

| Resolver / fallback | Số dòng | Accuracy | CI theo key |
|---|---|---|---|
| Có / nhận | 49 | 1.000 | [1.000, 1.000] |
| Có / từ chối | 974 | 1.000 | [1.000, 1.000] |
| Thiếu / nhận | 0 | — | — |
| Thiếu / từ chối | 485 | 0.000 | [0.000, 0.000] |

Bảng 13. Hai nhân hai của hybrid B2 LOFO, n=1.508 [D]. [S62]

Hybrid LOFO 0,808 [0,753, 0,861] chủ yếu do resolver đọc bằng chứng nguồn, phủ 1.023/1.508 dòng. Khi đổi fallback sang relation-V3, accuracy toàn tập còn 0,714 [0,649, 0,779]. Δ ghép cặp là −0,094 [−0,131, −0,061]. Model-only trên abstain giữ 0,551 và coverage hybrid giảm từ 85,4% xuống 74,2%. Quyết định vận hành giữ hybrid cũ. [S43] [S01]

![](figures/b2-fallback-risk-coverage.png){width=6.05in}

Hình 11. Risk–coverage B2 model-only, 485 dòng resolver bỏ qua, LOFO [D]. Đường mô tả từ logits đã lưu, không có CI từng điểm. [S68]

Đường risk–coverage dùng mọi điểm model-only trên 485 dòng và là mô tả thứ hạng. Ngưỡng vận hành đặt riêng theo fold để kiểm tra cận độ tin cậy từ fit. B2 đúng 267/485 (0,551) khi buộc mô hình dự đoán tất cả, trong khi cổng thực tế nhận 0/485 dòng fallback. Vì thế accuracy toàn tập bằng độ phủ resolver 0,678. Hiệu quả dưới mốc hybrid lịch sử 0,808 [0,753–0,861] và quyết định giữ hybrid lịch sử vẫn áp dụng. [S62] [S68]

![](figures/calibration.png){width=6.05in}

Hình 12. Reliability GNN0 trên Train-v2 OOF, n=1.018 [D]. Các bin quan sát không có CI riêng. [S28]

![](figures/academic-hybrid.png){width=6.05in}

Hình 13. So sánh hybrid trên 1.508 lịch sử LOFO [D]. CI 95% theo key. [S62]

CI theo key của hybrid B2 là [0,608; 0,751]. So sánh ghép cặp với hybrid lịch sử cho chênh lệch −0,130 [−0,175; −0,088] trên cùng 1.508 dòng. Đầu trên vẫn âm, phù hợp với quyết định giữ hybrid lịch sử. Trên phần resolver bỏ qua, xếp hạng theo độ tin cậy có thể hữu ích khi xem lại lỗi, nhưng đổi ngưỡng sau khi nhìn các dòng này sẽ cần một phép kiểm độc lập. [S62] [S68]

### 7.5 RQ5 · Lan truyền, topology và thứ tự khởi phát

Phép thử v1 cố định gốc proxy và đo suy giảm trên nút đo được. Bảng so sánh PR0–PR4, L1, L2 và các đối chứng. CI theo incident và theo họ được đặt song song vì các nút cùng incident và các incident cùng họ có phụ thuộc khác nhau. Hai phép thử v2 ở cuối mục đặt câu hỏi khác: proxy dương có vượt null hay không, và liệu có đủ cặp onset để chấm thứ tự hay không.

| Công thức | AP | Chênh AP so với PR1 | CI 95% theo incident | CI 95% theo họ |
|---|---:|---:|---:|---:|
| PR0 | 0.080 | -0.002 | [-0.004, 0.004] | [-0.004, 0.002] |
| PR1 | 0.081 | 0.000 | [0.000, 0.000] | [0.000, 0.000] |
| PR2 | 0.080 | -0.002 | [-0.004, 0.004] | [-0.004, 0.002] |
| PR3 | 0.077 | -0.005 | [-0.023, 0.007] | [-0.017, 0.000] |
| PR4 | 0.080 | -0.002 | [-0.004, 0.004] | [-0.004, 0.002] |
| L1 | 0.254 | 0.173 | [0.033, 0.258] | [-0.157, 0.199] |
| L2 | 0.339 | 0.258 | [0.114, 0.369] | [-0.021, 0.329] |
| L2 shuffle | 0.340 | 0.259 | [0.120, 0.368] | [0.025, 0.327] |
| L2 no edge | 0.357 | 0.276 | [0.136, 0.399] | [0.013, 0.350] |
| L2 distance | 0.114 | 0.033 | [-0.013, 0.063] | [0.025, 0.064] |

Bảng 14. RQ5, AP và CI ghép cặp so với PR1, gốc proxy [D]. [S47] [S54]

![](figures/academic-prop.png){width=6.05in}

Hình 14. Chênh AP lan truyền, n=229 incident [D]. CI 95% theo incident. [S47] [S54]

L2 có AP 0,339, trong khi xáo cạnh đạt 0,340 và bỏ cạnh đạt 0,357. Đối chứng đã loại thông tin topology mà điểm vẫn duy trì, vì vậy dữ liệu chưa chứng minh lợi ích của truyền thông điệp. Khoảng tin cậy theo họ của L2 so với PR1 chứa 0, cho thấy cách lấy mẫu có ảnh hưởng khi họ khác nhau. Ưu thế trên PR1 của hai đối chứng có thể đến từ tín hiệu nút và khoảng cách ban đầu [G]. Không suy rộng xếp hạng suy giảm từ gốc proxy thành năng lực tiên đoán lan truyền từ gốc do GNN2 dự đoán. [S47] [S54]

A1 hiệu chỉnh ngưỡng mỗi kênh trên các họ khác. Đối chứng bình thường trong cùng incident dùng các cửa sổ trước lỗi, theo chế độ giữ lại từng cửa sổ. Các phép đo từ hai nhóm tín hiệu có thể còn phụ thuộc; đối chứng ghép cặp không đại diện cho một cohort bình thường độc lập. [S63]

| Quy tắc | Incident đo được | Incident dương | Nút dương | Tỷ lệ dương | Tỷ lệ null | Phần vượt null | Chênh AP |
|---|---|---|---|---|---|---|---|
| 1% · hai nhóm tín hiệu | 229 | 0 | 0 | 0.000 | 0.000 | — | — |
| 1% · ba cửa sổ liên tiếp | 229 | 1 | 1 | 0.001 | 0.000 | 1.000 | — |
| 1% · một trong hai | 229 | 1 | 1 | 0.001 | 0.000 | 1.000 | — |
| 2% · hai nhóm tín hiệu | 229 | 0 | 0 | 0.000 | 0.000 | — | — |
| 2% · ba cửa sổ liên tiếp | 229 | 4 | 5 | 0.003 | 0.000 | 1.000 | — |
| 2% · một trong hai | 229 | 4 | 5 | 0.003 | 0.000 | 1.000 | — |
| 5% · hai nhóm tín hiệu | 229 | 0 | 0 | 0.000 | 0.000 | — | — |
| 5% · ba cửa sổ liên tiếp | 229 | 25 | 51 | 0.029 | 0.006 | 0.804 | 0.007 |
| 5% · một trong hai | 229 | 25 | 51 | 0.029 | 0.006 | 0.804 | 0.007 |

Bảng 15. Các quy tắc nhãn A1. AP dùng điểm khoảng cách gốc cố định trên cùng tập nút được đo. [S63]

Quy tắc được chọn trước kiểm định thứ tự là 5% · ba cửa sổ liên tiếp. Có 51 nút dương và 10 nút dương giả trên 1762 nút đo được, với 25 incident có nút dương. Tỷ lệ kích hoạt kênh trên đối chứng bình thường giữ lại là 0.059. Nhãn mô tả suy giảm đo được, chưa xác định nguyên nhân. [S63]

A2 đặt 1000 lượt xáo cạnh có hướng giữ bậc mỗi incident đủ điều kiện. Có 16 incident với ít nhất hai nút có dấu khởi phát. Trong đồ thị quan sát, 10 cặp có cùng cửa sổ khởi phát và 0 cặp có thứ tự phân biệt. [S64]

| Thước đo | Incident ghép | Quan sát | Null | CI chênh theo incident | CI chênh theo họ |
|---|---|---|---|---|---|
| Cặp cạnh đúng thứ tự | 0 | NOT ESTIMABLE | — | — | — |
| Kendall tau-b giữa hop và onset | 0 | NOT ESTIMABLE | — | — | — |

Bảng 16. Đối chiếu thứ tự khởi phát với null giữ bậc. [S64]

Phần v2 này kiểm tra nhãn và thứ tự. Kết luận về tác dụng đồ thị học vẫn dựa vào đối chứng v1. UI tiếp tục dùng baseline BFS/khuếch tán.

### 7.6 RQ6 · Kết hợp các tầng theo phương pháp của thầy

| Cấu hình | Đơn vị ghép | Kết quả và trạng thái |
|---|---|---|
| P0 | Từng tác vụ | Mốc độc lập, [D] theo từng chỉ số |
| P1 | Trộn phân phối đích | NOT APPLICABLE vì khác không gian đầu ra |
| P2 | Fine-tune head và adapter dùng chung | RAN cho ba tác vụ ở v1. Bài toán joint bốn tầng là NOT RUN |
| P3 | CNN hoặc Dense qua anchor | GNN0-CNN giảm khoảng 0,10 macro-F1, GNN1 phụ thuộc nhánh |
| Sequential | Chuyển một anchor | GNN2 trùng P0 trong artifact lịch sử, NOT INFORMATIVE |
| GNN3 và cổng 88% | Hành động end-to-end | BLOCKED, 88% NOT ESTIMABLE |

Bảng 17. Trạng thái phương pháp kết hợp P0–P3 và Sequential trên các đối chiếu đã lưu. [S01]

P0 đánh giá tác vụ độc lập. P1 không áp dụng vì các tầng có không gian đích khác nhau. P2 giữ backbone P0, cập nhật head và adapter chia sẻ. P3 ghép logits qua anchor; CNN và Dense là hai đối chứng. Sequential chuyển thông tin qua một anchor. Trên artifact lịch sử, GNN2 P3 và Sequential có cùng Hit@1/3 và MRR với P0, và được đánh dấu NOT INFORMATIVE. Anchor chung cho mọi ứng viên cùng incident thiếu thông tin phân biệt từng ứng viên. P3 GNN0-CNN giảm macro-F1 khoảng 0,10 trên phép so sánh lưu. AUC GNN1-CNN cũng giảm, còn Dense thay đổi theo tập. [S01]

Trên Test-fresh đã mở, P2 và P0 cho macro-F1 GNN0 lần lượt 0,430 và 0,428, AUC GNN1 là 0,950 và 0,951, MRR GNN2 là 0,658 và 0,673. Các giá trị là đối chiếu checkpoint lịch sử. Chiều thay đổi khác nhau giữa ba tác vụ và không tạo bằng chứng cho một mức tăng chung. Một phân tích chuyển tiếp cần giữ riêng hiệu theo tác vụ, rồi xác minh chất lượng anchor trên cùng tập incident. [S01]

Việc logit chung cho mọi ứng viên của incident làm giảm khả năng phân biệt thứ hạng. Ghép bốn kết quả tác vụ thành một tỷ lệ end-to-end sẽ đổi mẫu số và trộn các nhãn đang khác hợp đồng. Vì thế đồ thị so sánh RQ6 giữ các chỉ số độc lập của P0 theo giao thức; các trạng thái còn lại dùng bảng và văn bản. Cần đầu ra theo ứng viên và nhãn hành động ở cùng incident để kiểm tra kết hợp end-to-end. [S01]

![](figures/cv.png){width=6.05in}

Hình 15. Đối chiếu P0 theo key và LOFO [D]. n=1.508 lịch sử GNN0/GNN1 và 227 incident GNN2. CI 95% theo key. [S01]


## 8. Thảo luận

### 8.1 Tổng quát hóa trong cùng bộ sinh

Kết quả theo key và theo họ định lượng hai mức thay đổi khác nhau. Khi key đổi nhưng họ được thấy trong fit, dạng lỗi, tỷ lệ thiếu quan sát và kiểu phụ thuộc có thể vẫn lặp. LOFO xóa phần tương đồng này khi giữ riêng cả họ và loại key bị giao. Tuy vậy cả hai giao thức vẫn dùng chung một bộ sinh. Mức giảm khi chuyển sang LOFO xác định độ nhạy trong sandbox, còn mức thay đổi khi chuyển sang một cụm vận hành khác đang để ngỏ.

B2 tăng nhờ cấu trúc cạnh trong sandbox. Độ nhạy với xáo chung và bỏ cạnh cho biết topology chứa tín hiệu, trong khi hiệu ứng theo từng cột trái chiều. Nếu bộ sinh chọn số workload hoặc số con theo kiểu thực thể, bậc vào và ra có thể là dấu vân tay của cách sinh. Một cụm thực có controller, rollout và workload phát triển qua thời gian. Do đó giả thuyết [G] về dấu vân tay cần được kiểm tra với dữ liệu thu theo cùng hợp đồng, gồm cả những trường hợp bậc thay đổi trong cùng lớp.

### 8.2 Mất cân bằng, xác suất và độ phủ

B8 thay cả điều kiện lấy mẫu lẫn mục tiêu thực nghiệm. Phần tăng khi áp dụng cân bằng lên GNN0-I cho biết mô hình có thể đổi phân bố dự đoán dù giữ đầu vào gốc. Ở B8 đầy đủ, nhiều lớp hiếm được dự đoán hơn. Số lớp F1 bằng 0 và worst-family trả lời khác nhau: một lớp có thể được nhận ra trong vài họ, còn một họ giữ riêng vẫn chưa có lớp nào nhận đúng đủ để tạo F1 dương. Chỉnh logit B2 hậu kỳ là đối chiếu nhẹ cho tác động của prior dự đoán, với độ cải thiện trên cùng đầu ra đã lưu.

Hybrid đòi hỏi thêm điều kiện về độ tin cậy ở mức quyết định. Macro-F1 của mô hình phân loại có thể tăng trong khi cổng fallback không nhận dòng nào. Với mục tiêu vận hành, các xác suất và tính đủ mẫu cho cận dưới đáng chú ý như điểm phân loại. Báo cáo tách rõ accuracy khi buộc dự đoán hết, risk theo coverage giả định và accuracy của chính sách khóa. Ba đại lượng dùng cho ba quyết định khác nhau.

### 8.3 Giá trị của context và đối chứng đồ thị

Probe đồng sinh có thể ghi một biến trung gian chịu tác động của injection. Điều đó tạo tín hiệu có ích trong sandbox và đặt câu hỏi về khả dụng khi cấu hình giám sát đổi. Tương tự, một prior đơn giản có thể dự đoán tốt kiểu gốc khi tập ứng viên mang cấu trúc lặp. Công trình liên quan sử dụng topology để liên hệ thực thể hoặc áp dụng telemetry đa nguồn. Kết quả LogRCA bổ sung điều kiện kiểm toán: muốn quy lợi ích cho đồ thị, thiết kế cần tách tín hiệu nút, kiểu cạnh, bậc và khả năng đo được. PR0–PR4, L2 xáo và L2 bỏ cạnh kiểm tra từng phần trong điều kiện dữ liệu hiện có.

### 8.4 Điều bài báo không chứng minh

Khả năng tổng quát sang JSON thật chưa được kiểm chứng. Đồ thị học chưa chứng minh cải thiện quan hệ và lan truyền. GNN2 chưa vượt prior trên cùng tập ứng viên. GNN3 hành động vẫn BLOCKED và cổng 88% là NOT ESTIMABLE. Kết quả dựa trên một bộ sinh, các nhãn proxy và mô hình chạy đúng cổng đặc trưng. Vì vậy thiết kế vận hành ưu tiên biên nhận bằng chứng, lý do abstain và người xác nhận khuyến nghị.

## 9. Hạn chế và mối đe dọa tính hợp lệ

### 9.1 Nội tại

Protocol loại giao key và đặt cutoff trước khi trích đặc trưng. Các họ khác vẫn có thể chia sẻ thiết kế sinh biến hoặc cùng một nguồn probe. Trong GNN1, dấu vết availability và phép đo cùng quan hệ với bộ sinh có thể đóng vai trò biến gây nhiễu. Các can thiệp cấu trúc B2 làm thay nhiều yếu tố liên quan nhau, vì vậy hiệu ứng riêng không có diễn giải cộng tính.

### 9.2 Ngoại tại

Một bộ sinh và tập lớp cố định giới hạn khả năng chuyển qua phiên bản Kubernetes, cách đặt tên, công cụ telemetry và hạ tầng khác. Ba Test đã mở là tham chiếu của lineage này. Thiết lập thật cần đóng băng giao thức thu thập và xác minh đặc trưng trước khi chấm mô hình. Sáu lớp có telemetry đích khó phân biệt tiếp tục resolver-only/abstain khi ngữ cảnh có cấu trúc chưa được khai báo.

### 9.3 Cấu trúc và thống kê

Nhãn pha, gốc proxy và suy giảm proxy đo ba khái niệm khác nhau. Nhãn v2 yêu cầu quan sát ổn định liên tiếp, nên việc có một điểm suy giảm khác với việc có đủ cặp để ước lượng thứ tự. Điểm LOFO có thể bị chi phối bởi họ lớn hoặc hiếm. Khoảng tin cậy theo key, họ hoặc incident dùng đúng đơn vị khi có thể. Worst-family bằng 0 cho thấy điểm toàn tập vẫn chưa bảo đảm độ tin cậy ở từng họ.

### Thử nghiệm mở rộng sang dữ liệu thật (đã dừng)

E2E-V3 là hướng pilot riêng. Hạ tầng đã chạy năm incident KIND trên bốn ứng dụng. Lượt trích manifest đạt 50.715 tài nguyên. Kiểm tra tương thích RCAEval cho thấy 0/48 ca đủ kênh đầu vào để áp checkpoint sandbox. Hướng này dừng sau các lần chạm ngưỡng đĩa và thiếu hợp đồng đặc trưng chung. Những số này mô tả pilot thu dữ liệu và kiểm tra tương thích. COHORT-26 vẫn là nguồn duy nhất của kết quả chính. Xem phụ lục lưu trữ và ZIP, không chạy lại dữ liệu đã gỡ. [S50] [S58]


## 10. Ứng dụng

Ứng dụng minh họa pipeline và cổng tương thích. Mô hình học chỉ chạy khi đầu vào đủ đặc trưng sandbox.

Ba nhóm kiểm tra thuộc Trung tâm điều hành. E2E-V3 có ba mục trùng tên. Trung tâm điều hành được mở ở chế độ tĩnh và báo thiếu API. E2E-V3 được mở với FastAPI cục bộ.

Tên tầng dùng trong báo cáo và dải trạng thái E2E-V3 gồm **GNN-P (lan truyền, baseline BFS/khuếch tán)** và **GNN3 hành động: BLOCKED**. Hợp đồng trạng thái sử dụng `ok` | `abstain` | `degraded` | `missing_telemetry`. `ok` cho biết tầng hoàn tất trong phạm vi hợp đồng. Các trạng thái còn lại được giải nghĩa ở Phụ lục E.



### GIÁM SÁT

#### Tổng quan hệ thống

Khung chỉ số và trạng thái hệ thống. Trạng thái MỘT PHẦN. Xem ảnh 01.

#### Sơ đồ hệ thống

Khung topology ở Trung tâm điều hành. Đồ thị cutoff dựng được trong Điều tra nguyên nhân của E2E-V3. Trạng thái MỘT PHẦN. Xem ảnh 02.

#### Hạ tầng

Khung danh sách hạ tầng, thiếu dữ liệu API. Trạng thái MỘT PHẦN. Xem ảnh 03.

#### Ứng dụng

Khung danh sách ứng dụng, thiếu dữ liệu API. Trạng thái MỘT PHẦN. Xem ảnh 04.

#### Khám phá telemetry

Điều hướng Metrics và Traces. Nguồn telemetry động chưa khả dụng. Trạng thái MỘT PHẦN. Xem ảnh 05.

![](figures/app/menu-02-topology.png){width=5.8in}

Hình 16. Ảnh 02. Màn hình: Sơ đồ hệ thống. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

### PHÂN TÍCH

#### Sự cố

Khung danh sách sự cố. Cửa sổ sự cố trong E2E-V3 chưa được nạp vào danh sách. Trạng thái MỘT PHẦN. Xem ảnh 06.

#### Điều tra nguyên nhân

E2E-V3 nhận JSON, trả trạng thái từng tầng, đồ thị DKG và kiểm tra tương thích. Xếp hạng và Advisor phụ thuộc đầu vào. Trạng thái MỘT PHẦN. Xem ảnh 07.

#### Phân tích ảnh hưởng

Khung ảnh hưởng. E2E-V3 có kết quả baseline trong hợp đồng API và trạng thái tầng. Panel chi tiết chưa hiển thị kết quả. Trạng thái MỘT PHẦN. Xem ảnh 08.

#### Phát lại hệ thống

Khung replay ở Trung tâm điều hành. E2E-V3 có danh sách fixture trong Điều tra nguyên nhân. Trạng thái MỘT PHẦN. Xem ảnh 09.

#### Báo cáo sự cố

Mục menu mở vùng báo cáo/pilot. Chưa xác minh báo cáo sự cố có nội dung qua API. Trạng thái NOT AVAILABLE. Xem ảnh 10.

![](figures/app/menu-07-workspace.png){width=5.8in}

Hình 17. Ảnh 07. Màn hình: Điều tra nguyên nhân. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-08-impact.png){width=5.8in}

Hình 18. Ảnh 08. Màn hình: Phân tích ảnh hưởng. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-10-reports.png){width=5.8in}

Hình 19. Ảnh 10. Màn hình: Báo cáo sự cố. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

### AI & NGHIÊN CỨU

#### Khám phá luồng

Sơ đồ và hợp đồng pipeline tĩnh. Dải trạng thái JSON tới Advisor ở Điều tra nguyên nhân. Trạng thái MỘT PHẦN. Xem ảnh 11.

#### Mô hình & đánh giá

Khung danh mục checkpoint và kết quả. Registry trong E2E-V3 chưa có dữ liệu hiển thị. Trạng thái NOT AVAILABLE. Xem ảnh 12.

#### Khám phá dữ liệu

Mở vùng phạm vi kiểm chứng. Phân bố COHORT-26 chưa được nạp qua API. Trạng thái MỘT PHẦN. Xem ảnh 13.

#### Trung tâm nghiên cứu

Khung nội dung nghiên cứu. E2E-V3 có ô tìm kiếm và mục lục chưa nạp bài báo. Trạng thái MỘT PHẦN. Xem ảnh 14.

![](figures/app/menu-11-pipeline.png){width=5.8in}

Hình 20. Ảnh 11. Màn hình: Khám phá luồng. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-15-e2e-investigation.png){width=5.8in}

Hình 21. Ảnh 15. Màn hình: Điều tra nguyên nhân. E2E-V3. Tệp đầu vào: `docs/e2e/examples/complete.json`. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-17-e2e-research.png){width=5.8in}

Hình 22. Ảnh 17. Màn hình: Trung tâm nghiên cứu. E2E-V3. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-18-e2e-missing.png){width=5.8in}

Hình 23. Ảnh 18. Màn hình: Điều tra nguyên nhân. E2E-V3. Tệp đầu vào: `docs/e2e/examples/missing.json`. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

| Mục menu | Tầng và nguồn | Bằng chứng | Trạng thái |
| --- | --- | --- | --- |
| Tổng quan hệ thống | Tiền xử lý · Giao diện tĩnh | 10 / ảnh 01 | MỘT PHẦN |
| Sơ đồ hệ thống | DKG · Luật, đồ thị tất định | 10 / ảnh 02 | MỘT PHẦN |
| Hạ tầng | Tiền xử lý · Giao diện tĩnh | 10 / ảnh 03 | MỘT PHẦN |
| Ứng dụng | Tiền xử lý · Giao diện tĩnh | 10 / ảnh 04 | MỘT PHẦN |
| Khám phá telemetry | Tiền xử lý / GNN1 · Giao diện tĩnh | 10 / ảnh 05 | MỘT PHẦN |
| Sự cố | Tiền xử lý / GNN1 · Giao diện tĩnh | 10 / ảnh 06 | MỘT PHẦN |
| Điều tra nguyên nhân | Tiền xử lý / GNN0 + resolver / DKG / GNN1 / GNN2 / Advisor · Resolver và Advisor dùng luật. Mô hình học qua cổng tương thích | 10 / ảnh 07 | MỘT PHẦN |
| Phân tích ảnh hưởng | GNN-P · BFS theo đồ thị cutoff, tất định | 10 / ảnh 08 | MỘT PHẦN |
| Phát lại hệ thống | Tiền xử lý / DKG / GNN1 / GNN2 / GNN-P / Advisor · Replay fixture. Nguồn kết quả theo từng tầng | 10 / ảnh 09 | MỘT PHẦN |
| Báo cáo sự cố | GNN2 / Advisor · Hiển thị hiện vật và luật dự kiến | 10 / ảnh 10 | NOT AVAILABLE |
| Khám phá luồng | Tiền xử lý / GNN0 + resolver / DKG / GNN1 / GNN2 / GNN-P / GNN3 / Advisor · Sơ đồ tĩnh và nguồn kết quả theo tầng | 10 / ảnh 11 | MỘT PHẦN |
| Mô hình & đánh giá | GNN0 / GNN1 / GNN2 / GNN-P / GNN3 · Hiện vật mô hình và baseline dự kiến | 10 / ảnh 12 | NOT AVAILABLE |
| Khám phá dữ liệu | Tiền xử lý · Thống kê hiện vật dự kiến | 10 / ảnh 13 | MỘT PHẦN |
| Trung tâm nghiên cứu | GNN0 / GNN1 / GNN2 / GNN-P / GNN3 · Hiện vật bài báo và FINAL_RESULTS dự kiến | 10 / ảnh 14 | MỘT PHẦN |

Bảng 18. Đối chiếu menu, pipeline và bằng chứng ứng dụng.

## 11. Kết luận và hướng phát triển

B2 là cấu hình duy nhất qua cổng đã đăng ký trên COHORT-26 development. Thêm bậc vào, bậc ra và số láng giềng nâng macro-F1 LOFO từ 0,147 lên 0,278. Mức tăng gắn với topology do bộ sinh sandbox tạo ra và chưa được kiểm chứng trên JSON thật. Vẫn có 12/26 lớp F1 bằng 0 và worst-family bằng 0. B8 dịch chuyển phân bố dự đoán và chưa qua cổng vì xáo cấu trúc chỉ làm mất 29,1% mức tăng. Chỉnh logit hậu kỳ tăng B2 thêm 0,042 macro-F1. [S59] [S61] [S68]

Giữ hybrid lịch sử. B2 model-only có accuracy 0,551 trên 485 dòng resolver bỏ qua, còn chính sách fallback đã khóa chấp nhận 0 dòng. Sáu lớp Certificate, Application, Task, Job, Container và CronJob tiếp tục dùng resolver-only/abstain. [S62] [S68]

GNN-P chưa chứng minh lợi ích của truyền thông điệp trên đồ thị. Quy tắc nhãn v2 ghi nhận 25 incident dương và thứ tự khởi phát là NOT ESTIMABLE ở độ phân giải cửa sổ. GNN1 phụ thuộc mạnh vào context, GNN2 chưa vượt prior điều kiện trên incident LOFO đã đối chiếu. Kiểm chứng trên hệ thống thật cần nhãn do người duyệt và telemetry có thời điểm đủ phân giải. GNN3 cần kết quả khắc phục kiểm chứng được trước khi đánh giá. [S01] [S47] [S63] [S64]

## Tài liệu tham khảo đã kiểm chứng

- [1] Pham và cộng sự. [RCAEval](https://arxiv.org/abs/2412.17015).
- [2] Zheng và cộng sự. [LEMMA-RCA](https://arxiv.org/abs/2406.05375).
- [3] FudanSELab. [TrainTicket và nghiên cứu lỗi](https://fudanselab.github.io/research/MSFaultEmpiricalStudy/).
- [4] Wu và cộng sự. [MicroRCA](https://doi.org/10.1109/NOMS47738.2020.9110353).
- Corso và cộng sự. [Principal Neighbourhood Aggregation](https://arxiv.org/abs/2004.05718).
- Xu và cộng sự. [GIN và sức biểu đạt của GNN](https://arxiv.org/abs/1810.00826).
- Hamilton và cộng sự. [GraphSAGE](https://arxiv.org/abs/1706.02216).
- Ganin và cộng sự. [Domain-Adversarial Training](https://jmlr.org/papers/v17/15-239.html).
- Sagawa và cộng sự. [Group DRO](https://arxiv.org/abs/1911.08731).
- Zheng và cộng sự. [LEMMA-RCA](https://arxiv.org/abs/2406.05375).
- Fang và cộng sự. [Fault Propagation-Aware Benchmark trên TrainTicket](https://arxiv.org/abs/2510.04711).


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

## Phụ lục A. Tái lập và phạm vi kiểm tra

Môi trường tái lập dùng Python, PyTorch, NumPy và scikit-learn. Sổ nguồn khóa checkpoint, report và trace. Lệnh xuất bài **python scripts/build_logrca_paper.py** chỉ đọc artifact đã sinh. Script huấn luyện được lưu để kiểm toán chứ không chạy lại trong quá trình viết bài. Các lệnh tái lập development bao gồm **python scripts/run_independent_audit_experiments.py gnn0 tune** và **python scripts/run_relation_type_v1.py leave-family-out**. Các lệnh này ghi artifact mới và không cần mở Test. [S39] [S44]

Tái dựng bản này bằng `docs/paper/rebuild/assets.py` và `docs/paper/rebuild/manuscript.py`. Bảng ánh xạ công thức vào mã nằm trong `supplement/formula-code.csv`. Sổ nguồn ghi vị trí và SHA-256. [S25] [S42]

## Phụ lục B. Siêu tham số và cấu hình

Các tệp selection.json chứa cấu hình nguyên độ chính xác, toàn bộ ứng viên và rung. Bảng 2 hiển thị các giá trị đã làm tròn để đọc. Dải cũ dùng log-uniform cho LR và weight decay, dropout đều, width rời rạc 32/64/128, độ sâu 1–3, head 2/4 và patience 15 với cap 20 epoch. Audit dùng lịch halving trong mục 6. Nhiệt độ và ngưỡng đã chọn của từng nhánh lưu trong calibration.json. [S36] [S27] [S30] [S31] [S32]

Bảng cấu hình nguyên trạng nằm trong `supplement/chosen_configs.csv`.

## Phụ lục C. Bảng ablation đầy đủ

| Outer | Biến thể | n | Điểm [CI] |
| --- | --- | --- | --- |
| Key | full_replay | 1508 | 0.422 [0.399, 0.438] |
| Key | no_edges | 1508 | 0.153 [0.139, 0.157] |
| Key | topology_only | 1508 | 0.079 [0.057, 0.092] |
| Key | degree_preserving | 1508 | 0.373 [0.354, 0.386] |
| Key | within_key_permuted | 1508 | 0.209 [0.171, 0.237] |
| Key | availability_with_topology | 1508 | 0.398 [0.379, 0.413] |
| Key | drop_relation_type | 1508 | 0.422 [0.399, 0.438] |
| Key | drop_explicit_neighbor_class | 1508 | 0.422 [0.399, 0.438] |
| LOFO | full_replay | 1508 | 0.176 [0.156, 0.190] |
| LOFO | no_edges | 1508 | 0.081 [0.069, 0.088] |
| LOFO | topology_only | 1508 | 0.010 [0.001, 0.017] |
| LOFO | degree_preserving | 1508 | 0.175 [0.156, 0.190] |
| LOFO | within_key_permuted | 1508 | 0.117 [0.107, 0.125] |
| LOFO | availability_with_topology | 1508 | 0.174 [0.155, 0.190] |
| LOFO | drop_relation_type | 1508 | 0.176 [0.156, 0.190] |
| LOFO | drop_explicit_neighbor_class | 1508 | 0.176 [0.156, 0.190] |

Bảng 19. Đối chứng DKG, key và LOFO. [S39] [S40]

| Outer | Biến thể | n | Điểm [CI] |
| --- | --- | --- | --- |
| Key | full_replay | 1508 | 0.885 [0.855, 0.912] |
| Key | drop_authorization | 1508 | 0.873 [0.840, 0.900] |
| Key | drop_config_consumer | 1508 | 0.873 [0.833, 0.901] |
| Key | drop_route_controller_health | 1508 | 0.856 [0.820, 0.887] |
| Key | drop_rbac_structure | 1508 | 0.858 [0.826, 0.886] |
| Key | drop_dependency_check | 1508 | 0.866 [0.828, 0.894] |
| Key | drop_joint_probe | 1508 | 0.805 [0.765, 0.835] |
| Key | only_authorization | 1508 | 0.640 [0.601, 0.681] |
| Key | only_config_consumer | 1508 | 0.643 [0.601, 0.684] |
| Key | only_route_controller_health | 1508 | 0.677 [0.630, 0.716] |
| Key | only_rbac_structure | 1508 | 0.674 [0.628, 0.711] |
| Key | only_dependency_check | 1508 | 0.657 [0.617, 0.699] |
| Key | only_joint_probe | 1508 | 0.748 [0.709, 0.793] |
| LOFO | full_replay | 1508 | 0.841 [0.806, 0.873] |
| LOFO | drop_authorization | 1508 | 0.812 [0.778, 0.847] |
| LOFO | drop_config_consumer | 1508 | 0.809 [0.767, 0.848] |
| LOFO | drop_route_controller_health | 1508 | 0.799 [0.758, 0.838] |
| LOFO | drop_rbac_structure | 1508 | 0.791 [0.755, 0.826] |
| LOFO | drop_dependency_check | 1508 | 0.806 [0.766, 0.843] |
| LOFO | drop_joint_probe | 1508 | 0.750 [0.711, 0.785] |
| LOFO | only_authorization | 1508 | 0.563 [0.529, 0.594] |
| LOFO | only_config_consumer | 1508 | 0.566 [0.536, 0.600] |
| LOFO | only_route_controller_health | 1508 | 0.590 [0.550, 0.628] |
| LOFO | only_rbac_structure | 1508 | 0.595 [0.561, 0.626] |
| LOFO | only_dependency_check | 1508 | 0.572 [0.538, 0.604] |
| LOFO | only_joint_probe | 1508 | 0.665 [0.631, 0.704] |

Bảng 20. Đối chứng context, key và LOFO. [S40]

Các hàng đầy đủ ở `supplement/gnn0_ablation.csv` và `supplement/gnn1_ablation.csv`.

## Phụ lục D. Đối chiếu artifact và SHA-256

Bảng chỉ mục 68 nguồn nằm trong `supplement/sources_sha256.csv`. `SHA256SUMS.txt` ghi checksum các tệp giao. `VERIFICATION.json` lưu kết quả đối chiếu nguồn, 374 SHA-256 bảo vệ, kiểm tra số và bố cục.

## Phụ lục E. Ảnh chụp ứng dụng bổ sung

| Thuật ngữ | Diễn giải tiếng Việt | Nghĩa trong báo cáo |
| --- | --- | --- |
| Observed failure | Lỗi quan sát được | Dấu lỗi có bằng chứng từ quan sát tại cửa sổ phân tích. |
| Model alert | Cảnh báo mô hình | Cảnh báo phát từ đầu ra mô hình có tương thích. |
| Root candidate | Ứng viên nguyên nhân gốc | Thực thể được đưa ra để kiểm tra giả thuyết nguyên nhân. |
| Missing telemetry | Thiếu telemetry | Thiếu số đo liên quan. Trạng thái per-node của API là `missing_telemetry`. |
| Degraded | Suy giảm mức bằng chứng | Tầng trả kết quả giới hạn qua mã `degraded`. |
| Abstain | Từ chối kết luận | Tầng từ chối kết luận qua mã `abstain` khi cổng từ chối. |
| REPLAY-DEMO | Phát lại minh họa | Hiển thị `REPLAY/DEMO` cho lượt chạy fixture hoặc ảnh minh họa giao diện. |

Bảng 21. Thuật ngữ và trạng thái đầu ra.

[Danh mục ảnh, đầu vào và SHA-256](figures/app/menu-image-index.csv).

![](figures/app/menu-01-overview.png){width=3.1in}

Hình 24. Ảnh 01. Màn hình: Tổng quan hệ thống. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-03-infrastructure.png){width=3.1in}

Hình 25. Ảnh 03. Màn hình: Hạ tầng. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-04-applications.png){width=3.1in}

Hình 26. Ảnh 04. Màn hình: Ứng dụng. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-05-telemetry.png){width=3.1in}

Hình 27. Ảnh 05. Màn hình: Khám phá telemetry. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-06-incidents.png){width=3.1in}

Hình 28. Ảnh 06. Màn hình: Sự cố. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-09-replay.png){width=3.1in}

Hình 29. Ảnh 09. Màn hình: Phát lại hệ thống. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-12-models.png){width=3.1in}

Hình 30. Ảnh 12. Màn hình: Mô hình & đánh giá. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-13-dataset.png){width=3.1in}

Hình 31. Ảnh 13. Màn hình: Khám phá dữ liệu. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-14-research.png){width=3.1in}

Hình 32. Ảnh 14. Màn hình: Trung tâm nghiên cứu. Trung tâm điều hành. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-16-e2e-lab.png){width=3.1in}

Hình 33. Ảnh 16. Màn hình: Mô hình & đánh giá. E2E-V3. Tệp đầu vào: không nạp tệp. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

![](figures/app/menu-19-e2e-invalid.png){width=3.1in}

Hình 34. Ảnh 19. Màn hình: Điều tra nguyên nhân. E2E-V3. Tệp đầu vào: `malformed-demo.json`. REPLAY/DEMO, minh họa pipeline, không phải kết quả đánh giá.

## Phụ lục F. Hợp đồng JSON

Fixture đầy đủ kiểm tra resolver, DKG theo cutoff và định dạng đầu ra từng tầng. Fixture thiếu trường kiểm tra đường degraded/abstain. Mẫu sai cú pháp chỉ kiểm tra phản hồi lỗi. Ba luồng đều không tạo kết luận thống kê. GNN3 hành động: BLOCKED. Không thực thi hành động trên cụm.

## Phụ lục G. Ma trận nhầm lẫn

Hai heatmap mô tả B2 từ logits OOF đã lưu. Các cặp ngoài đường chéo thường gặp trên LOFO gồm Role → ServiceAccount (83), RoleBinding → ServiceAccount (80) và Gateway → Ingress (71). Các họ cronjob, gateway expansion, mount và storage có macro-F1 B2 bằng 0 ở artifact này. CSV hai ma trận 26 lớp và các biến thể quan hệ lịch sử có checksum trong gói bổ trợ. [S59] [S61] [S66]

![](figures/academic-confusion-key.png){width=3.1in}

Hình 35. Ma trận B2, key, n=1.508 [D]. Màu log theo số dòng.

![](figures/academic-confusion-lofo.png){width=3.1in}

Hình 36. Ma trận B2, LOFO, n=1.508 [D]. Màu log theo số dòng.

## Phụ lục H. GNN-P theo họ và incident

| Họ | Incident | Nút | PR0 / 1 / 2 / 3 / 4 | L1 / L2 / xáo / bỏ / hop |
| --- | --- | --- | --- | --- |
| config-dynamic-history | 28 | 84 | 0.064 / 0.064 / 0.064 / 0.060 / 0.064 | 0.430 / 0.378 / 0.323 / 0.419 / 0.056 |
| config-early-consumer | 10 | 30 | 0.033 / 0.033 / 0.033 / 0.033 / 0.033 | 1.000 / 0.500 / 0.500 / 0.500 / 0.050 |
| controller-availability-history | 9 | 17 | 0.059 / 0.059 / 0.059 / 0.059 / 0.059 | 1.000 / 1.000 / 1.000 / 1.000 / 0.059 |
| controller-dynamic-history | 29 | 59 | 0.068 / 0.068 / 0.068 / 0.068 / 0.068 | 0.591 / 0.600 / 0.600 / 0.600 / 0.068 |
| gateway-accuracy-expansion | 20 | 240 | 0.075 / 0.075 / 0.075 / 0.075 / 0.075 | 0.845 / 0.857 / 0.860 / 0.856 / 0.075 |
| infra-accuracy-expansion | 55 | 660 | 0.067 / 0.073 / 0.067 / 0.071 / 0.067 | 0.416 / 0.341 / 0.338 / 0.371 / 0.101 |
| joint-hpa-namespace-telemetry | 29 | 348 | 0.089 / 0.101 / 0.089 / 0.101 / 0.089 | 0.258 / 0.287 / 0.319 / 0.317 / 0.117 |
| joint-topology-telemetry-sandbox | 25 | 300 | 0.140 / 0.140 / 0.140 / 0.140 / 0.140 | 0.538 / 0.539 / 0.548 / 0.530 / 0.145 |
| route-dynamic-history | 19 | 19 | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 |
| route-probe-history | 5 | 5 | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 |

Bảng 22. AP theo họ, đủ 10 họ [D]. CI cấp toàn tập ở RQ5. [S54]

Hai ví dụ dùng trace PR1 theo thứ tự lưu. Incident `5ff6a8e0a71fc154e7` (config-dynamic-history) có 3 nút trong trace, 3 nút dương. Incident `f7c35eaea625a6d5f2` (config-dynamic-history) có 3 nút trong trace, 2 nút dương. Toàn bộ điểm, thứ hạng, onset, nhãn và acceptance theo nút có trong `supplement/gnnp-incident-traces.csv`. Chỉ mục nút giữ thứ tự mảng gốc của từng incident và cấu hình.
