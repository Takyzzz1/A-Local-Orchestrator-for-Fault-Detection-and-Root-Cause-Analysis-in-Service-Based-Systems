# Kế hoạch hiện hành — train riêng, so sánh fusion bốn GNN (2026-12-02)

## 2026-12-09 · Prompt E hiệu chỉnh ảnh hưởng và vai trò

Đăng ký trước `0e977f1`. Cổng sản phẩm giữ max_z sớm cho GNN-P và resolver v2-rule cho GNN0. E2-P1 hiệu chỉnh theo hệ thống đạt coverage 70,05% / 71,68% trên hai trục RCAEval, dưới 85%. E3 gộp vẫn từ chối toàn bộ fold Sock Shop. R2-GATv2 tăng coverage từ 58,43% lên 59,18%, dưới mức tăng yêu cầu 10 điểm phần trăm. Không phát hành FREEZE_v2. GNN1/GNN2 dùng nguyên checkpoint, ngưỡng và temperature v1. [Báo cáo Prompt E](experiments/logrca-prompt-e-20261209/E_SUMMARY.md)

## 2026-12-09 · Prompt B2 gated fusion trên development

Đã chạy 171 lượt fold–seed với G1/G2/G3 và ba đối chứng, chỉ fit cổng từ logit OOF đã khóa ở Prompt A/B. Prereg `0d5646e`, sửa đường đọc PPR OOF `2668251`. Không biến thể nào đạt quy tắc đề xuất thay P1. Các phạm vi đủ điều kiện xét cổng nghiên cứu đều trượt; GNN1 RCAEval thiếu probe. GNN2 Corpus B G3 đạt Hit@1 0,8600 và SD 0,0751, cùng mức P1. Ứng dụng và `FREEZE.json` giữ nguyên. [Báo cáo B2](experiments/logrca-gated-20261209/STEP_GATED_SUMMARY.md)

## 2026-12-09 · Prompt D tích hợp ứng dụng RCAEval

Workbench dùng checkpoint đã kiểm tra SHA-256 qua `FREEZE.json`. GNN1/GNN2 dùng P1, GNN-P dùng max_z theo cặp, GNN0 dùng resolver v2-rule. P3-Dense GNN2/GNN-P là đối chứng thăm dò chạy trực tiếp; đã refit nguồn trên development và đối chiếu logit chính xác sau khi nạp lại trên ba ca. GNN1 Dense chỉ báo cáo AUC Prompt B 0,9588 / 0,9812. Bốn fixture development gồm một ca Dense từ chối theo ngưỡng và một ca ảnh hưởng nhiều tầng. Kiểm tra CPU đã chạy đến giới hạn 128 nút, 109 cạnh. [PERF.md](PERF.md)

## 2026-12-09 · Prompt C sử dụng RCAEval cho development

Danh mục outer trùng 735/735 ID với tập refit. Bước mở danh mục outer đã bị hủy. Toàn bộ RCAEval được dùng cho development, đánh giá bằng kiểm định chéo giữ riêng theo hệ thống (3 fold) và theo loại lỗi (11 fold). Phụ lục Prompt C đổi đơn vị GNN-P sang cặp dịch vụ–horizon có nhãn; bảng đúng toàn ca giữ làm tham chiếu. [Báo cáo Prompt C](experiments/logrca-product-freeze-20261209/FINAL_RESULTS.md)

## 2026-12-09 · Hoàn tất Prompt C trên development

Đã đóng băng P1 cho GNN1/GNN2, max_z sớm cho GNN-P và resolver v2-rule cho GNN0. Trên val theo trục họ lỗi / hệ thống, accuracy của các ca được trả lời là 0,7978 / 0,8588 cho GNN1 và 0,8630 / 0,8831 cho GNN2, với coverage từ 0,9955 đến 1,0000. GNN-P abstain toàn bộ theo tiêu chí đúng ở mọi quyết định có nhãn trong ca. GNN0 trả lời 52/89 dịch vụ và đúng cả 52 trên dev. P1 GNN2 Corpus B có SD Hit@1 giữa seed là 0,0751. Cổng nghiên cứu về đóng góp riêng của truyền tin vẫn chưa đạt.

Refit dùng đủ 735 ca dev. Hiệu chỉnh phát hành dùng 724 ca có OOF đã xác minh, theo phụ lục đăng ký trước `a050773`. Cả hai checkpoint P1 vượt kiểm tra nạp lại và đối chiếu logit. Đã xác minh SHA-256 của 274 mục đầu ra và 8 mục checkpoint hoặc mã resolver. Holdout vẫn niêm phong. [Báo cáo Prompt C](experiments/logrca-product-freeze-20261209/FINAL_RESULTS.md) · [FREEZE.json](experiments/logrca-product-freeze-20261209/FREEZE.json)

## 2026-12-09 · Hoàn tất Prompt B trên development

Prompt B đăng ký trước tại `77e76c6`. Đã chạy P1, P3-Dense và P3-GATv2 trên 180 cặp fold–seed của Prompt A. GATv2 FULL giữ nguyên L chọn trên fit. P1/P3 đưa RF_full vào GNN2 RCAEval, RF_diagnostic và max_z sớm vào GNN-P, RF_diagnostic vào GNN1 và RF_STRICT vào GNN0. Cả 114 lượt GNN2/GNN-P có dữ liệu hai head khớp theo ca, catalog và block OOF. P2 bốn head, gồm cả ba chiến lược trọng số, bị chặn vì thiếu ánh xạ hàng/nhóm/thời điểm chung.

GNN2 RCAEval P1 đạt Hit@1 0,8607 / 0,8814 so với RF_full 0,8316 / 0,8676, theo trục lập fold họ lỗi / hệ thống. CI chênh lệch đều dương, nhưng bản bỏ cạnh đạt 0,8580 / 0,8791 nên không đạt điều kiện mất ít nhất nửa mức tăng. P3-Dense đạt 0,8231 / 0,8549. Corpus B GNN2 có SD 0,1136 ở GATv2 FULL, 0,0751 ở P1, 0,1128 ở P3-Dense và 0,1529 ở P3-GATv2. GNN0 tốt nhất đạt macro-F1 L1 0,2303 với P3-Dense, dưới 0,70 nên khuyến nghị giữ resolver luật làm chính.

Trong 30 phép xét cổng, 24 không đạt và 6 GNN1 RCAEval bị chặn do thiếu probe tương ứng. Đã xác minh 365 mục SHA-256. Dừng trước Prompt C; holdout vẫn niêm phong. [Báo cáo Prompt B](experiments/logrca-fusion-dense-20261209/STEP3_SUMMARY.md) · [Manifest](experiments/logrca-fusion-dense-20261209/PROMPT_B_ARTIFACTS.sha256)

## 2026-12-09 · Bộ prompt MLP + GATv2 + Dense — hoàn tất Prompt A

Lộ trình A → E thay thế prompt encoder/fusion trước. Prompt A đăng ký trước tại `f2bcd20`. GATv2 FULL và ablation dùng lại lượt P0 tương thích đã đăng ký tại `69ebd82`, sau khi đối chiếu SHA-256, khóa ca/cửa sổ, catalog và nhóm OOF. Baseline MLP hai lớp ẩn dùng cùng đặc trưng và 15 epoch. Đã hoàn tất theo thứ tự GNN2 → GNN-P → GNN1 → GNN0. Dừng ở mốc báo cáo Prompt A và chờ xác nhận trước Prompt B. Holdout RCAEval vẫn niêm phong. [Đăng ký Prompt A](experiments/logrca-base-dense-20261209/PREREG_PROMPT_A.md)

GNN2 đã xác minh đủ 57 cặp fold–seed tại `d0a6d72`. RCAEval GATv2 FULL đạt Hit@1 0,8412 / 0,8621 và MLP 0,8099 / 0,8331. RF đầy đủ cùng ba seed đạt 0,8316 / 0,8676, theo trục lập fold họ lỗi / hệ thống. Corpus B GATv2 FULL và MLP cùng đạt 0,8156. Cả ba phạm vi chưa qua cổng.

GNN-P đã xác minh đủ 57 cặp fold–seed tại `5254cca`. RCAEval FULL đạt AP nhóm mới 0,9578 / 0,9329 và MLP 0,9443 / 0,9271. Mốc mạnh nhất tương ứng là max z 0,9654 và RF chẩn đoán 0,9497. Corpus B FULL 0,9722, MLP 0,9631, cận dưới CI bằng 0. GNN-P chưa qua cổng ở ba phạm vi.

GNN1 đã xác minh đủ 57 cặp fold–seed tại `6dcddea`. RCAEval FULL đạt AUC 0,9600 / 0,9770 so với 0,9402 / 0,9668 của các mốc mạnh nhất có thể tính. Thiếu biến probe tương ứng nên cổng RCAEval là BLOCKED. Hai đối chứng cạnh trên trục hệ thống lần lượt đạt 0,9774 và 0,9776. Corpus B FULL đạt AUC 0,9443, dưới MLP 0,9476.

GNN0 đã xác minh 9 cặp fold–seed RCAEval tại `b06c5c1`. FULL đạt macro-F1 L1 0,1507, MLP 0,1972, RF_STRICT 0,3296. Corpus B thiếu nhãn vai trò cùng mapping. Tổng Prompt A có 180 cặp fold–seed và 725 mục SHA-256 đã đối chiếu. Không phạm vi nào qua cổng. Kết quả chỉ dùng cho development, với ID ca lặp giữa các lát validation RCAEval. [Báo cáo Prompt A](experiments/logrca-base-dense-20261209/STEP2_SUMMARY.md) · [Manifest](experiments/logrca-base-dense-20261209/PROMPT_A_ARTIFACTS.sha256)

## 2026-12-09 · GATv2 toàn mạng, walk và fusion — hoàn tất Bước 1

GNN0 hoàn tất trên 89 dịch vụ theo ba lượt P2, seed 1305–1307. RF_STRICT đạt macro-F1 L1 0,3462. GATv2 với walk hai chiều và restart đạt 0,2244. Bảy biến thể GATv2 đều trượt cổng CI. [Bảng GNN0](experiments/gatv2-rw-fusion-20261208/STEP1_GNN0.md) · [Đăng ký Bước 1](experiments/gatv2-rw-fusion-20261208/PREREG_STEP1.md)

Corpus B đã xong năm fold theo họ trên 168 ca. GNN1 + PPR tăng AUC từ mốc probe 0,9467 lên 0,9612, CI 95% chênh lệch [0; 0,0437] và không đạt cổng. GNN1, GNN2 và GNN-P RCAEval đã xong đủ 14 split fit/val cho từng nhiệm vụ. GNN1 RCAEval thiếu biến probe để xét cổng. GATv2 + PPR GNN2 đạt Hit@1 0,7811 / 0,7612 so với RF_full 0,8322 / 0,8647. GATv2 + PPR GNN-P đạt AP nhóm mới 0,9476 / 0,9144 so với max z 0,9654 / 0,9477, theo hai trục lập fold họ lỗi / hệ thống. Cả hai trục chỉ chấm validation nội bộ có ID lặp. Không biến thể nào qua cổng áp dụng. Dừng ở mốc báo cáo Bước 1 theo quy trình tuần tự, trước encoder chung và fusion. [Tổng hợp](experiments/gatv2-rw-fusion-20261208/STEP1_SUMMARY.md) · [Hash đầu ra](experiments/gatv2-rw-fusion-20261208/STEP1_ARTIFACTS.sha256)

## 2026-12-08 · GATv2 toàn mạng, walk và fusion — Bước 0

Đã kiểm kê trên 735 ID fit/val RCAEval và 168 ca dev Corpus B. K*=2 theo p90 của 567 cặp root–nạn nhân RCAEval. 16/229 ca dương A1 có nạn nhân xa 3 hop; walk GNN0 lịch sử trung bình dưới 0,60 bước ở cả ba hệ thống với cấu hình p=0,5/q=2. Giao thức và dữ liệu băm trước lượt chạy tại fdee15f. Bảy test liên quan qua. Nhãn và checkpoint đã khóa giữ nguyên. [Báo cáo Bước 0](runs/rcaeval-v2/depth-audit/SUMMARY.md)



**Checklist và hướng dẫn hoàn thành:** [`docs/PROJECT_COMPLETION_CHECKLIST_AND_GUIDE.md`](docs/PROJECT_COMPLETION_CHECKLIST_AND_GUIDE.md). Đây là file điều hành thống nhất cho mục tiêu toàn class GNN0, nhiều fault types GNN1, ranking/confidence GNN2, action/outcome GNN3, DKG, P0–P3 fusion, sử dụng 100% eligible Train data và bộ thông số báo cáo bắt buộc. Prompt/run ledger cũ chỉ bổ sung chi tiết; nếu mô tả khác hướng này thì theo checklist và research plan hiện hành.

## Cập nhật mới nhất — shared metadata features GNN0 V8 — 2026-12-02

- Tạo KubeObjects V6, Unified V8 và Tensor V8 bất biến; giữ V7 và các labels/groups hiện có. Thêm bốn số đếm metadata structure đồng nhất cho mọi KubeObjects manifest: labels, annotations, ownerReferences và finalizers; không xuất key/value. Tensor safety filter loại `metadata_label_count`, giữ ba feature còn lại.
- Namespace được mở vào strict cohort: 152/55 feature-backed Train/Validation entities thuộc 89/27 groups. Strict cohort tăng từ 26 lên 27 lớp; không có label/group/example nào được nhân bản hay thêm cho các lớp đã đủ. Còn 39 lớp thiếu: 38 dưới feature-backed entity floors, `Service` có 1.277/300 entities nhưng 18/4 Train/Validation groups.
- V8 strict MLP: 184.066 Train / 44.983 Validation rows, 0 Test rows. CE Accuracy/Macro-F1 0,9836/0,7734; class-weighted 0,9808/0,7967. Thay đổi feature và cohort nên không so trực tiếp với V7. Đây vẫn là development evidence, không phải GATv2 hay 66-class acceptance.
- V8 feature-signature audit (99%/1%) chỉ tìm thấy hai capacity fields riêng của Host; baseline dự đoán đúng 1.923/44.983 Validation rows và abstain 43.060. Audit chỉ loại trừ một dạng shortcut hẹp. Tensor có 128 dimensions, 53 lớp có feature support trước strict floors, 0 Test rows; 106.519 candidate relations, 0 training adjacency edges.
- Unified V8 có 254.940 entities, 330.667 labels cho 66/100 ontology classes, 1.633.527 observations, 108.983 relations, 107 incidents, 0 actions. V8 giữ group reallocation V7; Test là holdout mới, khác V6 Test và chưa được đánh giá. `train-gnn0-development` và feature-signature audit mặc định dùng V8.

## GNN0 V8 three-seed replication — 2026-12-02

- Hoàn tất MLP development seeds 1305/1306/1307 trên cùng 27-class V8 cohort, cùng source checksums, cùng 184.066 Train / 44.983 Validation rows, 128 dimensions và 0 graph edges. Test rows = 0 cho cả ba.
- CE Macro-F1 lần lượt 0,7734 / 0,7778 / 0,7661 (mean 0,7725; seed SD 0,0059); class-weighted lần lượt 0,7967 / 0,8018 / 0,7925 (mean 0,7970; seed SD 0,0047). Đây là biến thiên theo seed trên **cùng Validation**, không phải ba holdout độc lập.
- Cả hai seed mới có Validation-only pre-softmax logits và manifest; mọi output hashes/source checksums đã xác minh. Kết quả vẫn chỉ development-only, không đạt 66-class target và không phải GATv2 evidence.

## GNN3 simulation-fixture audit — 2026-12-02

- Unified V8 vẫn có 0 canonical actions. Một fixture riêng `gnn3-human-simulation-v1` có 105 episodes/420 candidates, với 85/20 Train/Validation incidents trên 17/4 groups; manifest ghi rõ `not_real_operational_ground_truth`.
- Cả 105 outcome đều `simulated_success`; action type là hàm xác định của `fault_family`. Rule lookup học từ Train đoán đúng 20/20 action trong Validation, chỉ trên 4 groups. Đây là shortcut của dữ liệu sinh, không phải kiểm chứng outcome hay khả năng khái quát.
- Bundle chỉ phù hợp pipeline smoke test `SIMULATION_ONLY`; generator script không có trong checkout. Không gộp nó vào coverage GNN3 đã xác minh hoặc xem actor `human_simulated_executed` là người thật. GNN3 real action/outcome vẫn `BLOCKED` cho đến khi có execution và pre/post outcome evidence cùng independent review.

## GNN1/GNN2 coverage against V8 27 classes — 2026-12-02

- Rebuilt the Train/Validation-only `gnn12-full-cohort-v1` from current source bundles; no Test rows were materialized. `tests/test_gnn12_full_cohort.py`: **2 passed**.
- GNN1 injection-phase coverage maps only to `Service`, which has no exact-name match in the selected V8 27 classes: 85/20 incidents, 17/4 groups; 25,505/6,000 cohort windows, with 22,953/5,400 actually used by the trainer. Targets are pre/post-injection phase proxies, not fault labels. Do not equate `Service` with `KubernetesService`.
- Separate GNN1 lifecycle-event coverage maps only to `Task` (1/27): 95,626/20,770 events, 840/187 groups; six source event labels, not faults.
- GNN2 feature-only ranker maps only `Service` candidates, outside the selected V8 class names: 85/20 incidents, 17/4 groups, 1,276/300 candidates. Its root targets are exact mappings from RCAEval `cases.root_cause_service`, but the model is feature-only and Validation has only four groups from one application family. The separate propagation preflight remains blocked: 105 weak targets unverified and zero candidate-touching edges.
- Therefore class-wise adjudicated GNN1 fault-label coverage is 0/27; only Task has an exact-name cohort overlap, but its targets are lifecycle events. The other 26 selected V8 classes have no exact entity-class records in these GNN1/GNN2 cohorts. No GNN1/GNN2 retraining was started under the evidence-first choice; retraining these different targets cannot make a 27-class fault benchmark.
- Added a fail-closed GNN1 class-wise fault intake contract, source-backed normal/fault JSONL templates, taxonomy and Train/Validation group templates, and a validator pinned to the exact GNN0 V8 27-class list. It verifies local evidence hashes, exact entity mapping, temporal windows, independent review, group/split consistency, and per-class/fault-type coverage. It always reports `training_authorized: false`; no examples or labels were fabricated. See [`docs/gnn1-classwise-fault-intake.md`](docs/gnn1-classwise-fault-intake.md). Intake/cohort checks: **7 passed**; Pylance syntax and diagnostics clean.

## V7 reference — group-rebalanced GNN0 — 2026-12-02

- Unified V7 và Tensor V7 là bundle mới, bất biến; nguồn features/labels giữ nguyên V6, nhưng 16 source groups được gán lại nguyên khối để tăng coverage cho Application, StorageClass, Gateway. V6 không bị sửa. V7 Test là holdout mới sau tái phân bổ, không đồng nhất với Test V6; không có Test rows trong tensor, huấn luyện hay metric.
- Strict MLP cohort tăng từ 23 lên 26 lớp. 26 lớp có 181.808 Train / 44.454 Validation rows; CE Accuracy/Macro-F1 0,9838/0,7742, class-weighted 0,9848/0,8364. Không so trực tiếp Macro-F1 với V6 vì group split Validation đã đổi. Đây không phải GATv2 hay nghiệm thu 66 lớp.
- Trong 40 lớp chưa vào V7 strict cohort, 39 thiếu feature-backed entity support; `Service` có 1.277/300 feature entities nhưng chỉ 18/4 Train/Validation groups. Namespace sau đó được mở bằng shared metadata-shape features ở V8. Không sao chép, bịa nhãn hay coi biến thể cùng group là independent examples.
- Tensor V7 có 185.450 Train / 45.322 Validation rows, 128 dimensions, 53 lớp có feature support trước strict floors, 0 Test rows; 106.519 relation candidates nhưng 0 adjacency edges dùng khi train. Unified V7 giữ nguyên 254.940 entities, 330.667 labels, 1.630.247 observations, 108.983 relations, 107 incidents, 0 actions.
- Unified/Tensor V7 verifier thành công; V7 remains a reproducible baseline, with V5/V6 explicit commands available.

## Cập nhật mở rộng GNN0 V6 — 2026-12-02

- Tạo bundle bất biến KubeObjects V5 bằng structural counts từ manifest; chỉ giữ số lượng node/list/scalar và độ sâu. Loại `kind`, `apiVersion`, `metadata`, `status`, tên và nội dung scalar khỏi đặc trưng; Secret `data` không được đưa vào, ConfigMap tiếp tục chỉ có shape counts. Không sinh nhãn, entity hay group giả.
- Unified V6 giữ nguyên nhãn và split từ các nguồn, có 254.940 entities, 330.667 labels cho 66/100 ontology classes, 1.630.247 observations, 108.983 relations, 107 incidents và 0 actions. Features được trích xuất theo cùng quy tắc cho Train/Validation/Test; Test không được dùng để train hoặc chọn model.
- Tensor V6 có 185.725 Train / 44.860 Validation và 0 Test rows; 53 lớp có feature support trước floor nhóm nghiêm ngặt. MLP trainer chọn 23 lớp theo entity/group floors, 181.851 Train / 44.024 Validation; class-weighted Macro-F1 0,8242, CE Macro-F1 0,7695, 0 Test rows. Đây chỉ là development evidence.
- Audit signature V6 chỉ thấy hai capacity fields riêng của Host tại ngưỡng 99%/1%; Train-derived rule đạt 1.923/44.024 Validation rows và abstain 42.101. Đây là một phép dò shortcut hẹp, không chứng minh đã loại trừ mọi shortcut.
- Coverage thực tế: 66 lớp có label ở đâu đó; 34 có label ở Test, 32 có feature-backed Test examples. Chỉ 40 lớp có ít nhất 3 source groups tổng cộng; 26 lớp chỉ có 1–2, nên không thể có ba split độc lập cho tất cả lớp từ nguồn hiện có. Không nhân bản/synthetic-clone sang Validation hoặc Test để làm đẹp coverage. Full 66-class Test evaluation chưa đạt.
- V6 triage (superseded by V7/V8): 43 lớp ngoài cohort, gồm 42 dưới feature floors và `Service` dưới group floors. V7 đưa Application, StorageClass, Gateway vào cohort; V8 đưa thêm Namespace vào bằng shared metadata-shape features.
- Tensor V6 và training artifacts đã được build/verify; V6 vẫn bất biến và có explicit command để tái lập historical baseline.

## Cập nhật mở rộng GNN0 V5 — 2026-12-02

**Lưu ý cleanup:** các run/checkpoint/audit GNN0 lịch sử và các processed bundle `gnn-pilot-10pct`, `gnn0-dev-tensors-v2`, `gnn0-frozen71-v2`, `gnn0-multiclass-v1` và `gnn0-multiclass-v2` đã bị xóa. Các số liệu về chúng bên dưới chỉ là ghi chép lịch sử; không còn artifact để tải lại. V5, graph-v4 lịch sử, raw/upstream data và audit coverage 66 lớp được giữ; CSV coverage 66 lớp là artifact lịch sử, không thể tái tạo từ các bundle legacy đã retire. CLI/trainer GNN0 đang hoạt động chỉ dùng Tensor V5.

- KubeObjects V4 là bundle bất biến, giữ nguyên 49.731 declarative labels / 38 classes / 3.210 repository groups / 0 runtime identities. Structural features tăng root observations từ 24.426 lên 31.604; parse/match failures giảm từ 23.908 xuống 16.730. ConfigMap feature-backed: Train 4.855/4.983 entities thuộc 1.016 groups; Validation 1.091/1.118 thuộc 204 groups. Chỉ lưu counts/types, không lưu data keys hay scalar values.
- Unified V5 qua verifier: 254.940 entities, 330.667 labels, 1.616.797 observations, 108.983 relations, 107 incidents, 0 actions; Train/Validation/Test entities 185.725/44.860/24.355. Nguồn Test chỉ giữ nguyên split/coverage, không đưa vào tensor hay train.
- Tensor V5 qua verifier: 48/66 labeled classes có features ở cả Train và Validation; trainer áp dụng floors 20/15 featured entities và 20/10 groups, chỉ chọn 19 lớp. Tensor có 185.725 Train / 44.860 Validation và `test_rows=0`; 106.518 graph candidates, 0 dùng làm adjacency huấn luyện.
- MLP V5 development-only, CPU, seed 1305, 19 lớp: 172.555 Train / 42.116 Validation, 11.135 optimizer steps tổng, Test rows 0. Cross-entropy best epoch 99: Accuracy 0,989, Macro-F1 0,7977 (group-bootstrap 95% CI 0,7658–0,8318). Class-weighted best epoch 16: Accuracy 0,9847, Macro-F1 0,7649 (CI 0,7198–0,8176). CronJob recall lần lượt 0 và 0,1875; chưa đạt điều kiện >0,88 recall từng lớp, không promote checkpoint.
- Audit [`gnn0-feature-signature-audit-v5`](results/gnn0-feature-signature-audit-v5/report.json) chỉ phát hiện capacity fields độc quyền cho Host theo ngưỡng 99%/1%; Train-derived exclusive-signature baseline dự đoán đúng 1.923/42.116 Validation hàng và abstain 40.193. Đây là kiểm tra một loại shortcut đơn giản, không chứng minh đã loại trừ mọi shortcut.
- Comparator V5 đã chạy đủ 4 cấu hình GATv2/MLP × hai loss trên cùng cohort/split/seed. Cross-entropy: GATv2 Accuracy/Macro-F1 0,9399/0,1817 (CI Macro-F1 0,1732–0,1949); MLP 0,9373/0,1787 (CI 0,1701–0,1915). Class-weighted: GATv2 0,7803/0,1419 (CI 0,1238–0,1670); MLP 0,9594/0,2531 (CI 0,2408–0,2680). Mỗi run có 42.116 Validation rows; 14/19 lớp có recall 0 trong cả hai GATv2 runs. Adjacency chỉ có self-loops; không đánh giá cross-node message passing. Pair dùng AdamW full-batch lr 0,003, khác recipe minibatch/lr của MLP V5 gốc; chỉ so sánh trực tiếp các model trong pair.
- Comparator manifest: 14/14 output hashes khớp; `test_rows=0`, `test_access=none`, 106.518 relation candidates và 0 relation edges được train. Output: `results/gnn0-gatv2-comparison-v5/`. Không promote hay tuyên bố đạt graph gain.
- Đã hoàn tất cleanup processed legacy theo yêu cầu: xóa `gnn-pilot-10pct`, Tensor V2, Frozen-71 V2 và multiclass V1/V2 sau khi chuyển CLI/trainer, graph-preparation và feature-signature audit sang V5; gỡ tests chỉ đọc pilot/frozen bundles. Giữ V5, raw/upstream, graph-v4 và CSV coverage 66 lớp. GNN2 reconciliation builder được retire thay vì chuyển sang V5: V2/V3 và V5 tạo source-versioned entity IDs khác nhau, nên thay input sẽ làm sai exact root mapping; kết quả hiện có chỉ được giữ làm historical evidence.
- Validation sau cleanup: focused suite mới `22 passed`. Hai tests ban đầu không chạy do Windows từ chối quyền ghi vào pytest temp mặc định; chạy lại với basetemp riêng trong workspace thành công. Trace replay integration test legacy đã gỡ vì source fixture checkoutservice không tồn tại và normalized span bundle đã retire.
- Kiểm tra liên quan: `26 passed`; manifest run MLP có 6/6 artifact hashes khớp. V5 cải thiện strict support từ 18 lên 19 lớp, nhưng vẫn thiếu dữ liệu độc lập cho 47/66 lớp và không mở khóa GNN3 action/outcome supervision.

## Mở rộng dữ liệu GNN0 — 2026-12-02

- Người dùng cho phép truy cập Test. KubeObjects V3 giữ nguyên Train/Validation/Test split và được verifier xác nhận: 49.731 declarative labels, 38 ontology classes, 3.210 repository groups và 0 runtime entities. Bộ feature mới chỉ gồm structural counts từ manifest `spec`; không đưa kind, metadata identity hay scalar values vào input. 24.426 root records và 1.397 nested records có feature; 23.908 parse/match failures cần kiểm tra.
- Unified V4 đã qua verifier: 254.940 entities, 66/100 ontology classes có labels, 1.609.619 observations, 108.983 relations, 107 incidents, 0 actions; 185.725/44.860/24.355 Train/Validation/Test entities. 203.509 là runtime entities đã được phân giải theo nguồn; KubeObjects vẫn là declarative, không phải runtime identities.
- Tensor V4 đã qua verifier: 185.725 Train / 44.860 Validation entities, 169.254/41.373 có feature; 47 lớp có feature ở hai split nhưng chỉ 18 vượt đồng thời floors 20/15 entities và 20/10 groups. Metrics ghi `graph_edges=106.518` candidate edges nhưng `graph_edges_used_for_training=0`; Test rows = 0.
- MLP V4 development-only: 18 lớp, 167.700 Train / 41.025 Validation, 11.070 optimizer steps tổng, seed 1305. Cross-entropy: Accuracy 0,9884, Macro-F1 0,7847, group-bootstrap 95% CI Macro-F1 [0,7513; 0,8095]. Class-weighted: Accuracy 0,9863, Macro-F1 0,7798, CI [0,7403; 0,8182]. Majority baseline Macro-F1 0,0513. Mô hình không đạt >0,88 Macro-F1 và nhiều class recall thấp hơn 0,88.
- Train-derived exact feature-mask/state-presence rule trên cùng 18 lớp đạt Validation accuracy 0,9398 với coverage 100% (41.025/41.025); đây là shortcut-risk diagnostic, không phải model/acceptance score. Run artifacts 6/6 khớp hashes trong manifest; Test rows loaded = 0.
- Test được dùng trong bundle nguồn để bảo toàn split/coverage theo yêu cầu mới, nhưng không dùng để train, chọn feature/ngưỡng/model hay báo cáo hiệu năng. 66 class có nhãn không đồng nghĩa 66 class đủ support; GNN0 full-target và scorecard end-to-end vẫn chưa đạt.

## GNN0 diagnostic và xử lý kiểm tra bundle — 2026-12-02

- Thêm `verify_training_bundle_outputs`: trainer kiểm tra manifest contract, SHA-256 của mọi tensor output, row-count với metrics và `graph_edges_used_for_training=0`, nhưng không mở lại source parquet. Cấu hình run ghi rõ source checksums không được revalidate trong training. Full `verify-gnn0-tensors-v2` vẫn là lệnh riêng và có thể quét source; lệnh đó không được dùng trong run này.
- Bundle V2 hiện có: 6/6 output checksums khớp, `features/targets/groups` đều 230.585 hàng; metrics khai báo Train+Validation cũng 230.585 và manifest ghi Test nodes/edges bị loại. Không đọc source parquet trong lúc verify/train.
- Chạy `python main.py train-gnn0-development` thành công trên CPU, từ bundle V2; 2 lớp (`Task`, `Host`), 150.042 Train / 37.143 Validation, 2.368 optimizer steps, 16 epochs, 2.671 Validation groups, Test rows = 0. Cross-entropy và class-weighted đều best epoch 1, Accuracy/Macro-F1 = 1,00. Toàn bộ 6 run artifact hashes khớp manifest.
- Diễn giải: **diagnostic only, không phải benchmark/acceptance**. Audit trên tensor cho thấy 62/64 fields chỉ hiện diện ở Task; Host có riêng `capacity_cpu` và `capacity_memory`. Một rule feature-presence với signature rút ra chỉ từ Train phân loại đúng 37.143/37.143 hàng Validation, không abstain. Đây là field-availability/source signature đủ giải thích kết quả hoàn hảo. Không promote checkpoint.
- Coverage audit 66 lớp: 26 lớp có feature hai split, 18 có numeric hai split, nhưng chỉ Task/Host đạt đồng thời floors 20/15 featured entities và 20/10 groups. Service có 1.277/300 entities nhưng chỉ 17/4 groups. Phần lớn KubeObjects có label `source_declared_kind` nhưng adapter để `attributes=None` và không sinh observations; không đưa `kind` vào feature vì đó là label shortcut.
- Tensor V3 có CLI build/verify/train riêng, output V3 bất biến; chưa build do unified source chưa chứng minh row-group isolation. Không mở Test, không gửi Kaggle/Colab job, không đọc/truyền credential. GNN0 full 66 lớp cùng GNN1/GNN2/GNN3 acceptance vẫn chưa đạt.
- Kiểm tra sau cập nhật code: `15 passed` cho tensorizer/trainer tests; Pylance không báo diagnostics trong trainer. Pylance syntax checks sạch cho tensorizer, trainer và CLI. `python main.py --help` hiển thị các lệnh V3.

## Implementation ledger và kiểm tra runtime — 2026-12-02

- Đã tạo `docs/IMPLEMENTATION_RUN_LEDGER_2026-12-02.md` theo Phase 0 của implementation guide. Ledger khóa phạm vi của các run hiện có, artifact checksum, Test exclusion, kết quả đã xác minh, proxy/weak result và điều kiện mở gate tiếp theo; không thay đổi artifact lịch sử.
- Đã chạy kiểm tra tập trung runtime: `21 passed` cho DKG runtime/replay API, GNN2 propagation readiness/contract và GNN3 action-outcome validator. Kết quả xác minh fail-closed behavior, exact endpoint/time/split checks và snapshot replay; không phải kết quả train/evaluation end-to-end.
- DKG runtime hiện hỗ trợ in-memory, loopback replay với `snapshot(split, group_id, as_of)` và chỉ nhận runtime trace-span evidence có endpoint/split/time đúng. Hai case RE2 thuộc `development_only`, `training_eligible=false`; live ingestion/persistence vẫn chưa có.
- Gate hiện hành giữ nguyên tính trung thực: GNN1 anomaly BLOCKED, GNN2 message-passing BLOCKED, GNN3 learned action/outcome BLOCKED, scorecard end-to-end NOT ESTIMABLE / NOT PASSED. Không khởi chạy proxy sweep mới để thay thế evidence còn thiếu.

## Mục tiêu đề án do người dùng chốt — chuẩn ưu tiên cao nhất

Phần dưới đây ghi **đích cần hoàn thành**, không phải tuyên bố rằng repository hiện đã đạt:

1. **GNN0 — phân loại đủ class:** phân loại đầy đủ tập class mục tiêu 66–71 class với hiệu năng trên 88% theo tiêu chí đã thống nhất. Không được dùng kết quả 3/18/26 class để nói đã hoàn thành. Trước khi train phải khóa danh sách class canonical và semantics của ngưỡng >88% (overall, macro/per-class và denominator); class nào thiếu evidence/features phải có kế hoạch bổ sung thực tế, không nhân bản.
2. **GNN1 — phát hiện nhiều loại lỗi trên các class:** mục tiêu là phát hiện lỗi/anomaly trên các entity thuộc toàn bộ class mục tiêu; một class có thể có nhiều fault type. Cần benchmark theo ma trận `class × fault type`, không giới hạn thành một nhãn trước/sau injection hay chỉ 20 incident. Phase/lifecycle chỉ là nguồn dữ liệu hỗ trợ nếu được nối đúng entity, thời gian và provenance; chúng không thay thế bộ lỗi/anomaly mục tiêu.
3. **GNN2 — tăng độ tin cậy của xếp hạng:** tiếp tục là root-cause ranking gồm lỗi khởi phát và lỗi lan truyền; mục tiêu cải thiện ranking và độ tin cậy/hiệu chuẩn confidence. Không được chỉ tăng confidence score mà không tăng độ đúng; phải báo Top-K/Recall@K, calibration/coverage và confidence theo đúng nhãn, candidate universe, group holdout.
4. **GNN3 — action và outcome để train:** hoàn tất luồng thu/nhập action đã đề xuất, action đã thực hiện, target, thời gian, outcome và evidence; kiểm tra/chuẩn hóa records thành dataset versioned; sau đó mới train và đánh giá recommendation. Chỉ yêu cầu người dùng “đẩy action/outcome vào” mà không có ingestion/validator/report cụ thể là chưa hoàn thành công việc.
5. **Tích hợp:** giữ flow GNN0 → Dynamic KG → GNN1 → GNN2 → GNN3. Mỗi tầng phải có artifact đầu ra dùng được bởi tầng sau. Proxy benchmark, audit lặp lại hoặc checksum không được tính thay cho tiến độ model/data/integration.

### Khoảng cách hiện tại so với mục tiêu

- GNN0 mới có các run development 3/18/26 class; **chưa hoàn thành target 66–71 class >88%**. Việc kế tiếp phải là lập coverage gap theo từng class và một kế hoạch nguồn dữ liệu cụ thể, không lặp thêm run trên cohort hẹp.
- GNN1 hiện có detector trên injection-derived proxy 20 incident/4 Validation groups (F1 0,8343), phase classifier và lifecycle-event model. **Chưa có benchmark bao phủ nhiều fault type × class như mục tiêu**, cũng chưa có nhãn anomaly được adjudicate để chứng minh >0,88.
- GNN2 có temporal/feature-only ranker phát triển; **chưa có propagation/message-passing ranker** vì graph edges không chạm candidate. MRR/Hit@K trên cùng Validation không phải bằng chứng confidence đã tăng trên độc lập.
- GNN3 hiện chưa có dataset action/outcome đủ điều kiện và chưa hoàn thành quy trình ingest→validate→train; recommendation yếu hoặc draft không thay cho outcome.
- Vì vậy, trạng thái đúng của đề án là **chưa hoàn thành các mục tiêu người dùng**, dù một số benchmark phụ và run phát triển đã chạy xong.

### Quy tắc ưu tiên để tránh vòng lặp

- Không chạy thêm benchmark phase/lifecycle hoặc sweep ranker nếu kết quả đó không đóng một ô cụ thể trong coverage/gap plan của mục tiêu chính.
- Mỗi lượt làm việc phải kết thúc bằng một deliverable yêu cầu được định nghĩa trước (dataset/card, trainer/checkpoint, integration trace, hoặc evaluation report) hoặc một blocker có chủ thể/nguồn cần cung cấp cụ thể.
- Trước khi khởi chạy job dài, nêu trước: mục tiêu, input cohort, số class/fault types/action rows, output path, ước tính runtime, success/failure gates. Khi chạy xong phải xác minh checkpoint, metric, denominator, checksum và ghi trạng thái; không báo “đang làm” như đã hoàn tất.
- Không tuyên bố đạt >88% nếu định nghĩa metric, class coverage, group holdout và bằng chứng chưa thỏa điều kiện. Mục tiêu được giữ nguyên; thiếu dữ liệu là blocker cần giải quyết cụ thể, không phải lý do đổi sang mục tiêu nhỏ hơn.

**Hướng mentor hiện hành:** train từng GNN riêng để lấy baseline và raw logits; sau đó so sánh bốn protocol: (P0) independent baseline, (P1) weighted raw logits khi mapping tương thích, (P2) weighted-total-loss fine-tuning, (P3) ghép raw logits và train CNN fusion với task-specific heads. Bỏ softmax trước fusion; softmax chỉ ở output cuối của các head. Sau khi xong output fusion mới thử layer/representation fusion. Hướng inference-sequential chỉ là comparator lịch sử, không phải mục tiêu chính. 18 logits (3+5+4+6) chỉ là ví dụ; cần xác minh mapping/output width thật. Hướng dẫn đầy đủ ở `docs/research-direction/independent-training-and-fusion-plan.md` và prompt thực thi ở `docs/research-direction/LOGRCA_CODEX_EXECUTION_PROMPT.md`.

Flow chức năng vẫn là GNN0 → Dynamic KG → GNN1 → GNN2 → GNN3, nhưng đây là **luồng nhiệm vụ/dữ liệu**, không có nghĩa phương pháp nghiên cứu chỉ là train rồi suy luận tuần tự. Mục tiêu người dùng: GNN0 đủ 66–71 class với >88%; GNN1 nhiều fault types trên các class; GNN2 ranking chính xác và confidence đáng tin cậy; GNN3 action/outcome được đưa qua intake/validation để huấn luyện. Tầng thiếu dữ liệu vẫn được báo đúng trạng thái, song các lượt làm tiếp phải tiến trực tiếp tới các mục tiêu và protocol fusion này, không lặp benchmark phụ thay thế. Không mở Test.

| Thứ tự | Checklist và việc cụ thể | Trạng thái | Tiêu chí hoàn tất / phụ thuộc |
|---:|---|---|---|
| 0 | Chốt protocol P0–P3 cho fusion bốn GNN; giữ inference-sequential là historical comparator | DONE — tài liệu | Bốn protocol: independent, weighted logits, weighted-total-loss fine-tuning, logits→CNN fusion. P1 chỉ khi mapping tương thích; P2/P3 cần aligned targets/rows/groups/time. |
| 1 | Đo shortcut GNN0 bằng ba view: full, numeric-values-only, availability-only | DONE — chẩn đoán | 18-class / seed 1305: weighted Macro-F1 lần lượt 0,9549 / 0,4175 / 0,8126. Availability có tín hiệu dự báo đáng kể; đây là dấu hiệu shortcut, chưa chứng minh leakage. Cùng Validation dùng để early-stop/chọn cấu hình nên chưa phải xác nhận độc lập. |
| 1a | Lặp ablation trên cohort nghiêm ngặt (Service/Task/Host), hai seed | DONE — chẩn đoán shortcut | Availability-only weighted Macro-F1 = 1,0000 ở cả hai seed; full = 0,8979 ở cả hai; values-only dao động 0,9569/0,4950. Hash 27/27 khớp; Test không được đọc. Không promote; cần source-independent holdout và feature-signature control. |
| 1b | Chạy GNN0 trên Colab T4 và lưu validation/checkpoint metadata | DONE — development-only | 4 cấu hình, 125 optimizer steps, 3 lớp; Macro-F1: 1,0000 / 0,8979 / 0,8979 / 0,8979. Chỉ Service/Task/Host; 0 eligible target nodes chạm cạnh. Archive lịch sử đã đạt 11/11 manifest hashes trước khi bị xóa trong cleanup. Colab đã dừng; không promote hoặc claim graph gain. |
| 2 | GNN1 anomaly detection: anomaly detection là tác vụ đích; phase/lifecycle là nguồn proxy/context có giới hạn | BLOCKED — mục tiêu F1 >0,88 chưa đạt trên nhãn hợp lệ | Fresh proxy F1 0,8343 (<0,88), recall 0,73, FPR 0,00167; nhãn positive lấy từ injected target sau mốc tiêm, không phải anomaly đã adjudicate. Cần normal/fault cohort có provenance và normal exposure hợp lệ. |

**Làm rõ vai trò Phase/Lifecycle:** phase model hiện được dùng trong GNN2 thử nghiệm qua group-OOF prediction hoặc joint training. Separately, anomaly proxy model fit dự báo cửa sổ pre-injection và dùng mốc injection để tạo proxy positives; điểm số trên proxy không thay thế ground truth anomaly. Lifecycle classifier vẫn là benchmark nguồn riêng, không cấp feature/label cho GNN1/GNN2 RCA vì Google Cluster event không có exact entity/case mapping tới candidate RE1. `post_injection` không tự động là anomaly; event type không tự động là anomaly/root cause. Xem runbook `docs/IMPLEMENTATION_GUIDE_GNN0_TO_GNN3.md` mục Phase 3.
| 3 | GNN2: train feature-only baseline and phase-conditioned temporal rankers | PARTIAL — weak-label baseline xong; propagation GNN BLOCKED | Fresh sweep: 17 variants, 8.670 ranker optimizer steps; best Validation MRR 0,7983, Hit@1 0,75, Hit@3 0,75, Hit@5 0,95 trên 20 incidents / 4 groups. Nhãn `injected target, unverified`; không dùng adjacency. Readiness audit: exact candidate-endpoint overlap = 0 ở Train/Validation; 105/105 targets unverified; chưa train propagation. |
| 4 | DKG: hoàn thiện local evidence replay/query-at-cutoff | DONE cho development-only replay; live runtime chưa có | `scripts/replay_rcaeval_re2_dkg.py` xác minh manifest/checksum của đúng hai RCAEval RE2 trace cases, tạo node/edge Parquet và replay snapshot có evidence. Hai case vẫn là hai group `development_only`, không trainable; API chưa có live telemetry hoặc persistence. |
| 5 | GNN3: thu action/outcome thực đã xác minh; sau đó mới lập Train/Validation và train | BLOCKED — 2 draft sandbox pending review; 0 rows đủ điều kiện | Validator đã kiểm hash/split/time/reviewer. Hai draft hiện chưa có independent review; coverage chỉ một application/action family, chưa đủ để train/rank. |
| 6 | Chạy benchmark fusion P0–P3, sau đó layer fusion; đánh giá theo từng head và toàn hệ thống | CHƯA CHẠY | Cùng benchmark/split/row alignment; lưu logits pre-softmax; P3 CNN theo ghi chú mentor; sau đó mới layer fusion. GNN3 head chỉ tham gia supervised comparison khi action/outcome data sẵn sàng. |

**Bước kế tiếp:** (1) thu cohort anomaly normal/fault đã adjudicate để đánh giá GNN1 theo F1 >0,88 mà không dùng proxy label; (2) cung cấp graph relation evidence có exact endpoint/case mapping tới GNN2 candidate IDs và nhãn root đã xác minh; (3) hoàn tất independent review và mở rộng action/application/deployment groups cho GNN3. Không ghép graph hoặc action giả lập để vượt gate. DKG replay development-only đã hoàn tất, nhưng không chuyển hai case RE2 sang Train/Validation.

**Báo cáo huấn luyện hiện tại:** xem [`docs/TRAINING_RESULTS_AND_COMPLETION_STATUS_2026-12-02.md`](docs/TRAINING_RESULTS_AND_COMPLETION_STATUS_2026-12-02.md). GNN0 V8 hiện là development baseline mới nhất; các run Colab T4 bên dưới là lịch sử. GNN1 vẫn chưa đạt F1 mục tiêu trên nhãn xác minh; GNN2 propagation audit `BLOCKED`; GNN3 vẫn có 0 optimizer steps đủ điều kiện. Toàn pipeline chưa đạt scorecard.

## Historical status — V3 checkpoints and downstream gates (2026-12-02)

## GNN0 checkpoint — đã xác minh artifact, chưa khóa downstream

- Run V3 lịch sử có 8 checkpoint; các SHA-256 khớp manifest trước khi output bị xóa trong cleanup. Protocol: cohort `numeric`, 151.337 Train / 37.461 Validation rows, 18 lớp, CPU, seeds 1305/1306, GATv2 và MLP, CrossEntropy thường và class-weighted CrossEntropy, tối đa 100 epoch, patience 12.
- Chọn epoch trong mỗi run theo Validation Macro-F1 cao nhất; dừng sớm sau 12 epoch không cải thiện. Hai ứng viên tốt nhất:

| Ứng viên — chưa promote | Cấu hình / kết quả | SHA-256 |
|---|---|---|
| MLP feature-only, class-weighted, seed 1305 (artifact đã xóa) | epoch 14/26 steps; Validation Macro-F1 0,9549, accuracy 0,9928 — cao nhất trong 8 run | SHA-256 lịch sử `d37582d2c2770e3371e152f76662d73b3eff383dee2bc05ce71d004e63277c4c` |
| GATv2, class-weighted, seed 1306 (artifact đã xóa) | epoch 29/41 steps; Validation Macro-F1 0,9259 — cao nhất trong các GATv2 run | SHA-256 lịch sử `1b03dab07acf211ce95030620981bffcb53d391b67dc7ca6672eb4452c146d66` |

- Đây là so sánh development trên cùng Validation, không phải lựa chọn độc lập để promote. Ứng viên có điểm cao nhất là MLP, không phải GNN; GATv2 cũng không có cạnh hợp lệ chạm target. Vì vậy checkpoint GNN0 **chưa khóa cho downstream**; không dùng các điểm số này để claim graph gain hoặc generalization 66 lớp.

## GNN0 feature-backed cohort — đã train, chưa promote

- Run `results/gnn0-unified-v3-training-feature-backed-cpu-v1/` dùng toàn bộ 151.347 Train và 37.470 Validation rows feature-backed trên 26 lớp; không oversampling, group overlap = 0, không đọc Test. Đây là mở rộng coverage từ cohort numeric 18 lớp, nhưng chỉ thêm 10 Train và 9 Validation rows; không phải bộ dữ liệu độc lập lớn hơn đáng kể.
- Hoàn tất 8 run trên CPU (GATv2/MLP × CrossEntropy/class-weighted × seeds 1305/1306), tối đa 100 epochs với early stopping; tổng 315 full-batch optimizer steps. Protocol là `weak_development_only`; chỉ Service, Task, Host đạt strict qualification.
- Validation Macro-F1 trong 8 run: 0,4425–0,6598; accuracy: 0,8295–0,9998. Run có Macro-F1 cao nhất là GATv2 class-weighted seed 1306 (0,6598; accuracy 0,9961), checkpoint SHA-256 `86190e68adbed413f02314a5fb781a014e5ea98cd8dcf661fc562c666e32d9b0`. Tuy nhiên 19/26 lớp chỉ có một Validation row; mỗi run có 8–12 lớp F1 bằng 0. Accuracy cao không chứng minh chất lượng cân bằng lớp.
- Có 964 cạnh tĩnh Train và 202 Validation, nhưng không cạnh nào chạm eligible target node; GATv2 chỉ dùng self-loop và không chứng minh graph/message-passing gain. Nhãn kế thừa từ Unified V3, chủ yếu rule-derived, không được tạo mới. Checkpoint chưa được promote hoặc khóa cho downstream.
- Đã sửa tên trường protocol từ `excluded_classes` thành `strict_support_shortfalls` để phân biệt lớp thiếu strict support với lớp thực sự bị loại khỏi cohort; cập nhật checksum protocol trong manifest. Đã xác minh lại đủ 19 checksum và chạy targeted tests: 7 passed.

## DKG development replay — đã nối nguồn; live source — `NOT FOUND`

- Nguồn thật có sẵn tại `data/raw/rcaeval-re2-pilot-v22/manifest.json`, revision `8b6c06a7a15bcecdbf70b611a13b789c5925dc17`, license MIT, đúng hai case `development_only`. SHA-256 của cả sáu file manifest-listed đã khớp; adapter chỉ đọc hai trace files và không mở metrics, inject-time hoặc Test.
- `scripts/replay_rcaeval_re2_dkg.py` tạo `results/dkg-re2-development-v1/` với `nodes.parquet`, `edges.parquet`, `replay.json` cho mỗi case, cùng coverage/manifest checksum. Online Boutique: 392.420 span rows, 23.874 trace IDs, 168.911 cross-service parent-child edges, 9 directed service pairs. Train Ticket: 628.113 span rows, 6.477 trace IDs, 159.796 edges, 55 pairs. Đây là hai case groups; trace IDs là quan sát lồng trong case, không phải group độc lập.
- Cạnh chỉ giữ parent-span → child-span khớp exact trong cùng trace; scope node/edge giữ trace ID riêng. Replay dùng một trace có nhiều cross-service spans nhất trong mỗi case làm ví dụ cutoff, không phải đánh giá mô hình. Không tạo nhãn causal/root-cause/action/outcome.
- Core/API `src/logrca/preprocessing/dkg_runtime.py`, `scripts/serve_dkg_replay.py` cho phép `development_only` để replay nhưng trả rõ split không trainable; Test vẫn bị từ chối. State API vẫn chỉ ở memory.
- Hai bộ output `results/logrca-dkg-enrichment-v1/` và `results/logrca-dkg-enrichment-v1-initial/` đọc được; 19 checksum trong mỗi manifest đều khớp. Đây là artifact offline cho hai trace scope (85 nodes/81 observed edges và 426 nodes/412 observed edges), với `verified_cross_layer_links=0`. `source-manifest.json` ghi rõ capture revision của các manifest tham chiếu chưa được xác minh.
- API mới chỉ là replay service loopback, state trong memory và chưa nhận live telemetry hoặc persistence. `scripts/serve_logrca.py`, `scripts/run_gnn0_graph.py` và DKG runtime job logs vẫn không có. Do đó **live source ingestion: `NOT FOUND`**; offline snapshots không chứng minh hệ thống đã nối telemetry production.
- `src/logrca/preprocessing/v2_graph.py` đã được sửa raw trace path sang manifest hiện hành; helper lịch sử này vẫn cần frozen relation/span artifacts vốn không có trong workspace, nên không dùng làm nguồn của replay mới.

## Gate hiện hành

- **Dynamic KG — `DEVELOPMENT-ONLY REPLAY DONE`; live runtime `BLOCKED`:** source trace đã được hash-verify và chuyển thành exact trace-scoped graph/snapshots. Đây không phải Train/Validation, graph không có deployment identity, không chứng minh causal propagation, và API chưa có live feed/persistence.
- **GNN1 anomaly detection — `BLOCKED` để tuyên bố/đánh giá anomaly đã xác minh:** đã train temporal anomaly proxy, nhưng nhãn dựa trên pre/post injection chứ không phải adjudicated fault labels; phase classifier dự đoán toàn bộ Validation là `post_injection`. Cần cohort normal/fault có provenance, group split phù hợp và normal exposure hợp lệ.
- **GNN2 message passing — `BLOCKED` cho benchmark Train/Validation:** RE2 giờ có exact trace-scoped cross-service adjacency trong hai group `development_only`; các cạnh này không map chính xác tới candidate/root targets hoặc deployment của benchmark RE1-SS. Sidecar `results/gnn2-root-label-reconciliation-v1/` xác minh 105/105 source root mappings cho benchmark feature-only (1.576 candidates, 1.575 có feature); đây không phải model run hay bằng chứng GNN ranking. Giữ feature-only baseline riêng, không dùng RE2 development edges làm Train/Validation hoặc causal labels.
- **GNN3 learned action/outcome — `BLOCKED`:** `results/logrca-gnn3-development-v2/gnn3-split-manifest.json` có Train=0, Validation=0; 17 nhãn tham khảo Tier C đều `execution_verified=false`, training history có 0 optimizer steps. Đã thêm `src/logrca/preprocessing/gnn3_outcomes.py` và `scripts/validate_gnn3_action_outcomes.py` để tiếp nhận records có execution event, evidence checksum, pre/post windows, review độc lập và split manifest khớp. Có thêm hai draft action/outcome sandbox trong `results/gnn3-aiopslab-sandbox-pilot-v2/`, một group Train và một Validation; cả hai đang chờ reviewer độc lập, chỉ một application/action family nên chưa đủ làm cohort train/ranking. Số record đủ điều kiện và số optimizer steps vẫn là 0.

## Artifact availability

- Các artifact GNN0, GNN2 sidecar, DKG offline và GNN3 được đọc và kiểm checksum tương ứng: 8 checkpoint, 2 output sidecar, 19 output mỗi DKG manifest, 12 GNN3 files. System audit checksum list khớp 16/16 sau khi đọc SHA file có UTF-8 BOM.
- Không có file hiện hữu nào trong các nhóm trên bị từ chối quyền đọc. Script replay mới đã chạy trên hai trace files development-only đã xác minh; live runtime logs và nguồn telemetry trực tiếp **không có trong workspace**. Trạng thái không suy diễn từ UI.

## GNN0 feature-availability ablation — 2026-12-02

- Đã mở rộng trainer để so sánh ba input views mà không sửa tensor/raw labels: `full` (values + masks + state counts), `values_only` (missing values vẫn zero-imputed), và `availability_only` (masks + state counts, không có numeric values). CLI giữ `full` làm mặc định cũ; output mới dùng thư mục riêng và không ghi đè run trước.
- Numeric cohort 18 lớp, seed 1305, MLP: class-weighted Validation Macro-F1 là `full=0.9549`, `values_only=0.4175`, `availability_only=0.8126`; accuracy tương ứng `0.9928`, `0.9948`, `0.8377`. Accuracy cao không đại diện cân bằng lớp. Availability-only vẫn phân loại đáng kể, nên full score có nguy cơ hưởng lợi từ missingness/source signatures; chưa đủ kết luận là leakage hay generalization.
- Run nằm tại `results/gnn0-unified-v3-feature-ablation-v1/`; chỉ đọc tensor Train/Validation, protocol xác nhận không materialize Test. Đây là một seed và cùng Validation chọn checkpoint cho mọi view; không promote checkpoint. Cohort nghiêm ngặt hai seed đã chạy tại `results/gnn0-unified-v3-feature-ablation-qualified-v1/`.
- Cohort nghiêm ngặt (Service/Task/Host), hai seed: weighted Macro-F1 `full=0.8979/0.8979`, `values_only=0.9569/0.4950`, `availability_only=1.0000/1.0000`. Availability-only đạt điểm tuyệt đối trên Validation cho cả hai seed, là bằng chứng mạnh về shortcut theo availability trong split này; chưa chứng minh hành vi trên nguồn/deployment mới. Run `results/gnn0-unified-v3-feature-ablation-qualified-v1/` có 27/27 checksum khớp và `test_access` xác nhận chỉ Train/Validation.

## GNN1 full-cohort artifacts — đã kiểm tra

- `results/gnn12-full-cohort-v1/` xác nhận Train/Validation-only; 6/6 output checksums khớp. Lifecycle-event task: 95.626/20.770 records, 840/187 groups, 846 optimizer steps, best epoch 5, Validation Macro-F1 0,7052. KILL recall 0,0108; FAIL recall 0,30. Đây là dự đoán loại source lifecycle event, không phải RCA/anomaly.
- Phase task: 22.953/5.400 records, 17/4 groups, 225 optimizer steps, Validation Macro-F1 0,3571; mô hình dự đoán tất cả là post-injection. Giữ `WEAK-DEVELOPMENT-ONLY`; không dùng làm anomaly detector.

## GNN2 feature-only ranker — 2026-12-02

- Tạo `scripts/train_gnn2_feature_ranker.py` và focused tests. Input labels lấy từ RCAEval RE1-SS `cases.root_cause_service`, exact mapping 105/105; candidate set được kiểm tra exhaustive và negative chỉ là non-root Service trong cùng incident. Inputs được checksum-verify; Parquet loader lọc Train/Validation trước khi materialize; không đọc Test.
- Ranker dùng 6 metric values trước cutoff, masks và freshness; loại ID/name/label/group khỏi feature; normalization fit trên Train. Không dùng adjacency/message passing, nên đây là **feature-only baseline**, không phải GNN.
- Train: 85 incidents/17 groups/1.276 candidates; một candidate thiếu feature và được giữ với mask. Validation: 20/4/300; 0 featureless. Hai seed có 75 optimizer steps mỗi seed; Validation Hit@1/3/5 = 0,75/0,75/0,75; MRR = 0,7848/0,7869; random baseline MRR = 0,2212.
- Kết quả phân cụm mạnh: 3/4 Validation groups đạt Hit@1 1,0, còn một group đạt 0,0 ở cả 5 incidents. Train/Validation cùng một application family; Validation có 4 groups và được dùng chọn epoch. Vì vậy đây là `WEAK-DEVELOPMENT-ONLY`, không phải bằng chứng cross-application/deployment generalization hay graph gain.
- Output mới: `results/gnn2-feature-ranker-v1/`; 6/6 output hashes khớp, checkpoint chứa model weights, 150 optimizer steps được xác nhận, `test_access=none`. Focused ranker tests: 4 passed.

## DKG local replay core — 2026-12-02

- Thêm `DkgEvidenceGraph` cho ingest/snapshot in-memory. Runtime edge yêu cầu exact source/target Service khớp cặp span, trace-span evidence file nằm dưới evidence root và SHA-256 khớp, timestamp nằm trong time window, cùng group/split/deployment/environment; chỉ Train/Validation và `runtime_observed` được chấp nhận.
- Snapshot bắt buộc `split`, `group_id`, `as_of`; chỉ trả node còn hiệu lực và cạnh quan sát trước/đúng cutoff, sắp xếp deterministic. Candidate/unverified edges, cross-group links và Test split bị từ chối. Core không khẳng định causal propagation.
- Bốn unit tests cho core và một HTTP smoke test dùng fixture trong thư mục tạm, không tạo hoặc bổ sung research evidence. API chỉ bind `127.0.0.1`, body tối đa 128 KiB, state không persistent; live source adapter và job log vẫn còn trong checklist.

## GNN3 verified action/outcome intake — 2026-12-02

- Thêm validator chỉ đọc: `src/logrca/preprocessing/gnn3_outcomes.py` cùng CLI `scripts/validate_gnn3_action_outcomes.py`. Mỗi record phải có exact incident/target/action/group, source-preserved Train/Validation split, trạng thái executed, evidence file checksum cho execution và hai cửa sổ metric, pre/action/post timestamp đúng thứ tự, metric trước/sau cùng unit và independent reviewer.
- CLI kiểm tra manifest `test_rows_materialized=false`, SHA-256 của JSONL và split manifest chỉ chứa Train/Validation. Collection phải có cả hai split, group mapping khớp và không trùng action event. `outcome_label`/`success_label` bị từ chối; kết quả chỉ là `STRUCTURALLY_VALIDATED_NOT_CAUSAL`.
- Tests dùng evidence files tạm để kiểm tra validator, không tạo research records. Existing GNN3 manifest vẫn Train=0 / Validation=0; do đó chưa có gì được train hay thêm vào canonical dataset.

## GNN3 AIOpsLab sandbox pilot — 2026-12-02

- Thêm `scripts/collect_gnn3_aiopslab_sandbox.py` để ghi action event, exact Kubernetes Deployment UID, fault evidence, các cửa sổ metric pre/post, checksum, cấu hình scenario và split manifest. Collector chỉ chạy nếu kubeconfig chứa duy nhất context `kind-kind`, namespace mới theo run ID và có cờ `--execute`; actor được ghi đúng là `automation`, không giả nhận `human`.
- Bundle thử nghiệm tại `results/gnn3-aiopslab-sandbox-pilot-v2/` có 2 draft records: một Train group và một Validation group ở hai namespace/deployment UID riêng. Cả hai đo `available_replicas`/`ready_replicas` từ 0 lên 1 sau hành động scale; thời gian thỏa `pre_end < action_time < post_start`. SHA-256 của records, split manifest và mọi evidence reference đã kiểm tra. `test_rows_materialized=false`; không đọc Test.
- Cả hai record mang `review.status=pending_independent_review`; validator dừng đúng tại review gate. Vì vậy chúng chưa là verified outcome, chưa được thêm vào canonical GNN3 dataset và chưa train. Đây chỉ là một action family trên một application family, cùng một scenario; không đủ để đánh giá learned recommendation/ranking hay khái quát hóa.
- AIOpsLab source revision `576c3f080c7ae2459a972afd4a2f8d5f01828430`, application submodule `8038be6b4989c647126f27715acc591c47133c2d`. Chart dùng image tags chưa pin digest. Các namespace pilot đã được xóa khỏi cluster riêng `kind-kind`; image đã tải có thể còn trong cache local.
- Pilot v1 bị loại khỏi eligible data vì collector ghi nhận `pre_window.end == action_time`; bằng chứng gốc được giữ ở `results/gnn3-aiopslab-sandbox-pilot-v1/` để audit, không “sửa” timestamp và không đưa vào bundle v2.

# Cập nhật hiện tại — Remediation V1 (2026-12-02)

## Hướng dẫn triển khai theo flow mục tiêu

- `docs/IMPLEMENTATION_GUIDE_GNN0_TO_GNN3.md` là runbook theo gate cho flow chức năng GNN0 → Dynamic KG → GNN1 anomaly detection → GNN2 root-cause/propagation ranking → GNN3 remediation recommendations, và tách flow đó khỏi phương pháp train/fusion. Phase/lifecycle models là benchmark độc lập; dữ liệu nguồn có thể hỗ trợ dựng GNN1 dataset khi exact lineage phù hợp. Runbook ghi protocol fusion, preflight/resume và tiêu chí hoàn tất run.
- Đây là hướng dẫn triển khai, không phải ghi nhận đã chạy các bước mới. Hiện trạng và bằng chứng vẫn theo checklist `docs/GNN0_TO_GNN3_PROGRESS_AUDIT.md` và báo cáo Remediation V1. GNN1 anomaly detection, Dynamic KG runtime, GNN2 graph ranking và GNN3 learned actions chỉ được đánh dấu hoàn tất sau khi gate tương ứng đạt.

## Cập nhật evidence data GNN0–GNN3 — 2026-12-02

- Đã bổ sung bảng coverage đủ 66 lớp Train/Validation tại `docs/GNN0_TO_GNN3_PROGRESS_AUDIT.md` và `results/gnn0-66-class-audit-v1/class-coverage.csv`. Xác minh identity/group bằng exact entity ID; 26 lớp có feature cả hai split, 18 numeric. Chưa tìm thấy nguồn Train/Validation tương thích để bổ sung cho GNN0, nên không cân bằng bằng duplicate và không thay mapping/split.
- Đã tìm được root ground truth chính thức trong RCAEval RE1-SS `cases.root_cause_service` (license MIT, revision `8b6c06a7a15bcecdbf70b611a13b789c5925dc17`). Exact source-record/case ID, source-case lineage và exact candidate service mapping cho 105/105 incidents: 85 Train, 20 Validation; có 105 positive và 1.471 benchmark non-root candidate rows. Tất cả positive và 1.575/1.576 candidates có feature tại snapshot +300 giây sau injection; một negative Train không có feature và cần mask.
- Sidecar tại `results/gnn2-root-label-reconciliation-v1/` không sửa weak labels, Unified V3 hay split. GNN2 supervision được phục hồi cho benchmark feature-only; graph GNN vẫn bị chặn vì candidate là capture-scoped metric subjects, deployment ID thiếu và không có exact time-valid evidence-backed adjacency. Train/Validation đều chỉ một application family.
- GNN1 có 105 controlled injection cases đã xác minh source injection timestamp khớp fault-start (85/20, 17/4 disjoint groups); đây là benchmark Sock Shop, không phải production/generalization trên 66 class hoặc deployment holdout.
- GNN3 còn 25 weak recommendations có rationale/evidence reference, 34 candidates unknown, 0 execution và 0 outcome đã xác minh. Rationale hiện tại là weak annotation, không phải causal explanation đã học.
- Checklist hiện tại: A–B DONE; C PARTIAL (đếm/lineage đã làm, nhưng identity độc lập ở mức application/deployment chưa được chứng minh); D BLOCKED; E PARTIAL (benchmark GNN1 có dữ liệu controlled RE1-SS nhưng chỉ một application family); F PARTIAL (GNN2 feature-only benchmark có supervision, graph adjacency hợp lệ còn thiếu); G PARTIAL (25 rationale weak có evidence locator, execution/outcome = 0); H NOT PASSED. Không train, không mở Test, không thay đổi raw data, source labels, historical splits, checkpoints hoặc source manifests.
- Đã đối soát checksum SHA-256 của bảng coverage GNN0, manifest, generator; sidecar root-label GNN2 (incident/candidate CSV, manifest, generator); và coverage report GNN3. Các hash hiện hành được ghi trong `docs/GNN0_TO_GNN3_PROGRESS_AUDIT.md` phần Integrity and artifacts. GNN2 sidecar được dẫn nguồn từ RCAEval RE1-SS MIT và giữ riêng trong `results/`; không sửa nhãn/source cohort.
- SHA-256 báo cáo coverage GNN0–GNN3 hiện tại: `c2f9275f35d85be7205b216d6f258c8ec29a5fec0b29cbff21d044f1ae594176`.
- Trạng thái thực hiện lượt này: hoàn tất các audit/sidecar có thể dựng từ evidence hiện có. Không có dữ liệu thực tế mới được thêm. Blocker cần nguồn/evidence mới: feature-backed Train+Validation có lineage cho lớp GNN0 đang thiếu (D); application/deployment độc lập có nhãn GNN1 (E); cạnh trực tiếp hợp lệ có endpoint/time/split cho GNN2 (F); action execution và outcome được kiểm chứng độc lập (G); cohort locked độc lập cùng kết quả run đạt scorecard (H). Không được coi benchmark hẹp là model đã train hoặc tuyên bố đủ điều kiện nghiên cứu rộng.

## LOGRCA REMEDIATION V1 — 2026-12-02

- Đã tìm thấy `results/logrca-full-system-audit-v1/` trong workspace; toàn bộ checksum được liệt kê trong `SHA256SUMS.txt` khớp. Vì vậy nhận định trong `docs/LOGRCA_REMEDIATION_V1.md` rằng audit package không có trong workspace đã cũ.
- Đã cập nhật `docs/LOGRCA_REMEDIATION_V1.md` để đóng Gate A/R0 trong workspace hiện tại và loại bỏ chỉ dẫn sai rằng audit package chưa có.
- Đã tạo [báo cáo remediation](docs/LOGRCA_REMEDIATION_REPORT_V1.md): ghi nguồn, finding, trạng thái, quyết định nhánh và blocker. GNN0 provenance/coverage còn một phần chưa đủ chi tiết theo identity/group; graph gain bị chặn. GNN1 Phase giữ trạng thái proxy/yếu; GNN1 Lifecycle là phân loại source event riêng. GNN2 và GNN3 vẫn BLOCKED. Scorecard end-to-end vẫn NOT SCORED / NOT PASSED.
- SHA-256 báo cáo remediation: `67ea6e44af4993dbddfedfdb4d46b8091b04166dc01b9cf54c3837502f12b284`.
- UI mặc định hiện trang tổng quan nghiên cứu tĩnh bằng tiếng Việt, tách năm task/nhánh cùng giới hạn và đường dẫn tới artifact. Đã gỡ request `/api/gnn0-test` và bỏ hiển thị cột Test khỏi bảng coverage. Không truy cập Test hoặc gọi API trong lượt remediation này.
- `README.md` ghi rõ giới hạn UI: frontend có trong workspace nhưng UI backend/API không được tìm thấy; DKG replay API mới là công cụ loopback riêng, chưa nối UI hoặc live telemetry. Không xác nhận tương tác browser.
- Không thêm dữ liệu; không sửa raw evidence, label, split, dataset, manifest hoặc checkpoint. Không train, không khởi chạy GPU/Colab/Kaggle, không dọn/xóa artifact.

## LOGRCA FULL SYSTEM AUDIT V1 — 2026-12-02

- Đã hoàn tất audit source/repository cho GNN0, hai task GNN1 tách biệt (injection-phase proxy và lifecycle-event classification), GNN2 candidate ranker, và nhánh thứ tư action/reference (được docs gọi GNN3, code gồm `ActionRanker`/`RootActionRanker`). Đây là audit tài liệu/artifact; không sửa source/data/split/label/checkpoint/manifest, không train, không mở Test, không khởi tạo GPU/Colab.
- Kết luận: các tầng có code hoặc artifact riêng nhưng **chưa có hệ thống learned RCA end-to-end được xác minh**. GNN0 là phát triển hẹp, 18 numeric-supported classes; graph không chạm target nodes. GNN1 phase là weak proxy và dự đoán toàn bộ Validation là post-injection; lifecycle event classifier là dự đoán loại source event, không phải RCA, với KILL recall 0.0108 và FAIL recall 0.30. GNN2 bị BLOCKED (105 positive targets unverified, không có adjudicated negatives/graph hợp lệ). Nhánh action GNN3 bị BLOCKED (0 action/outcome Train/Validation đủ điều kiện).
- Kết quả GNN0 Macro-F1 0.9549/Accuracy 0.9928 vẫn `WEAK-DEVELOPMENT-ONLY`; Service F1 0.1928 và nhiều lớp có group support rất nhỏ. Không tuyên bố 66-class generalization, graph gain hay >88% end-to-end.
- Bộ báo cáo mới nằm ở `results/logrca-full-system-audit-v1/`: inventory, class audit, audit riêng GNN1/GNN2/nhánh thứ tư, graph/features/labels, RCA methodology, integration, risk register, experiment/method comparisons, roadmap, final report, summary JSON và SHA-256. `SHA256SUMS.txt` bao phủ các deliverable audit.
- Không dọn/xóa checkpoint hoặc intermediate artifacts. Hành động tiếp theo là source-backed class/lineage audit, giữ GNN2/GNN3 blocked cho tới khi evidence gates đạt, và chỉ lập benchmark fusion khi cohort/task/row/time alignment đủ điều kiện.

- Đã kiểm tra cohort Train/Validation hiện có, không sửa raw evidence, source labels, split hay manifest và không truy cập Test. Unified V3 có 66 lớp được gán nhãn; 26 lớp có feature support ở cả Train/Validation, trong đó 18 lớp có numeric values ở cả hai split. Mở rộng feature cap không bổ sung lớp nào có support.
- Dataset dẫn xuất `results/gnn0-colab-handoff-v3/logrca-gnn0-unified-v3-balanced-v1.zip` dùng toàn bộ unique Train rows thuộc 18 numeric-supported classes, không oversample: 151.337 Train và 37.461 Validation rows. Chỉ Service, Task và Host đạt ngưỡng nghiêm ngặt về numeric rows và independent groups; 15 lớp còn lại thiếu group support tối thiểu. Cohort 18 lớp được gắn `WEAK-DEVELOPMENT-ONLY`, không phải bằng chứng tổng quát hóa cho từng lớp.
- Package chỉ chứa dữ liệu Train/Validation đã ẩn danh ID; SHA-256 `55f176cab400998578241e2422e341483df4e97db962e667a22e2cd9c1747d48`. Kiểm tra leakage xác nhận không overlap group Train/Validation. Static graph V4 không có cạnh hợp lệ chạm target node của cohort, nên chưa có bằng chứng message passing giúp ích.
- Trainer `scripts/train_gnn0_unified_v3.py` đã được mở rộng để dùng cohort `numeric` và so sánh CrossEntropy thường với inverse-square-root class-weighted CrossEntropy, qua GATv2/MLP và seeds 1305/1306. Test tập trung trước đó: 5 passed; `py_compile` passed.
- Huấn luyện lại lịch sử hoàn tất trên CPU cục bộ do Colab T4 chưa xác định được là zero-cost: dùng toàn bộ 151.337 Train rows, giữ nguyên 37.461 Validation rows, không oversample; 18 lớp, 2 seeds, 2 kiến trúc, 2 loss, tổng cộng 317 optimizer steps. Output/manifest đã được xóa sau khi xác minh 19 artifact checksums, group overlap 0 và `test_access=none`.
- Các cặp Validation Macro-F1 (seed 1305 / 1306): GATv2 + CrossEntropy `0.6588 / 0.6969`; GATv2 + class-weighted `0.8888 / 0.9259`; MLP + CrossEntropy `0.8146 / 0.7776`; MLP + class-weighted `0.9549 / 0.9259`. Run có Macro-F1 cao nhất là MLP class-weighted seed 1305 (accuracy `0.9928`, Macro-F1 `0.9549`), nhưng Service F1 chỉ `0.1928` trên 300 Validation records. Phần lớn 15 lớp không đạt ngưỡng nghiêm ngặt chỉ có 1 Validation group và 1–2 records; các điểm số cao ở các lớp đó không phải bằng chứng generalization. Kết quả vẫn `WEAK-DEVELOPMENT-ONLY`; không chứng minh GNN tốt hơn MLP vì không có target nào chạm static edge.
- Colab CLI từng nhận HTTP 412 khi cấp T4. Sau terminate assignment mồ côi, Colab UI và `colab sessions` báo không có session, nhưng `colab usage` vẫn báo balance `0.00`, rate `1.24/hr`, active assignments `1`. Không cấp thêm GPU; cần xem đây là trạng thái billing chưa giải quyết, dù lượt train mới đã chạy local CPU.

# Current update — full GNN1/GNN2 cohort (2026-12-01)

- Built the immutable Train/Validation-only cohort at `data/processed/gnn12-full-cohort-v1/`; manifest checksums and temporal/group isolation have been verified. No Test rows were read, copied, hashed, or reported.
- GNN1 injection-phase coverage is the complete existing cohort: 31,505 windows across 85 Train / 20 Validation incidents, with 17 / 4 collection groups. The label remains a weak injection-phase proxy; each split contains one application and one deployment.
- Registered the separate lifecycle-event task using exact Google source event IDs, timestamps, Task IDs, job groups, original labels, provenance, and strictly earlier history. 95,626 Train and 20,770 Validation samples qualify across 840 / 187 independent job groups; 299,195 source events remain in coverage as `no_strictly_prior_event`. Target fields and identity/provenance are not model inputs.
- Fresh GNN1 models were trained sequentially on Colab Tesla T4, without LEGACY weights, optimizer state, OOF, embeddings, or Test. Injection-phase: 22,953 Train / 5,400 Validation sequences, 225 optimizer steps; Validation accuracy 0.556, Macro-F1 0.357, with every prediction `post_injection`; checkpoint SHA-256 `9ff9094287631ad7b692ed32694dc9d9bd0b513980fb131a6715177d4747c83f`. This remains `WEAK-DEVELOPMENT-ONLY`, and its 4 Validation groups do not support a group-bootstrap interval.
- Separate lifecycle-event model: all 95,626 eligible Train / 20,770 Validation samples, 840 / 187 job groups; 846 optimizer steps, best epoch 5/9. Validation accuracy 0.946 and Macro-F1 0.705. The 187-group mean Macro-F1 is 0.882 (group-bootstrap 95% CI 0.850–0.913); class weakness remains material (`KILL` recall 0.011, `FAIL` recall 0.300). Checkpoint SHA-256 `69f0b0a290918a5c4afca0a6b702b578a2e063d476682e1bb35af6fc6134f157`. This is source event-type prediction only, not root-cause or incident-level success.
- GNN2 coverage is 1,276 Train / 300 Validation candidate rows across 85 / 20 incidents and 17 / 4 groups. All 105 weak targets map exactly to candidates, remain `unverified`, and have metric-feature support (85/85 Train, 20/20 Validation); candidate unknowns are not treated as negatives. Candidate metric support is 1,275 / 1,276 Train and 300 / 300 Validation. Each RE1 split contains only one application and one deployment. No eligible evidence-backed entity graph or adjudicated negatives are available, so GNN2 is `BLOCKED` and was not trained.
- Kaggle T4 remained queued for about 45 minutes and was deleted before execution; it produced no optimizer steps. The requested Colab CLI fallback completed successfully in session `logrca-gnn12-full-cohort-v1`. Results/checkpoints and checksums are in `results/gnn12-full-cohort-v1/` and `results/gnn12-full-cohort-v1-colab.zip`; the Colab session was stopped after download (0.00 compute units, 0 active assignments). The project scorecard remains NOT PASSED for end-to-end/root-cause claims.
- Builder/trainer: `scripts/build_gnn12_full_cohort_v1.py` and `scripts/train_gnn12_full_cohort_v1.py`; Colab launcher: `scripts/colab_run_gnn12_full.py`. Focused integrity tests pass. GNN3 was not expanded or trained in this request.

# Historical update — Kaggle GNN0 pilot 10% (2026-12-01)

- ?? chu?n b? v? t?i l?n Kaggle **dataset private** `anhktrng/logrca-gnn0-pilot-10-percent-v1` (Train/Validation; kh?ng c? Test/raw evidence). Kaggle b?o tr?ng th?i dataset `ready`. K?m mapping 66 l?p nguy?n g?c, manifests/checksum, source attribution v? GATv2 trainer.
- Eligibility c?a pilot ???c gi?i h?n theo b?ng ch?ng th?c c?: **6 l?p** trong mapping 66 ? Host, Service, Task (feature-backed), Pod, Container, Volume (direct declarative-edge-backed). Train/Validation c? l?n l??t 15.182/37.780 node thu?c s?u l?p; 75/202 c?nh tr?c ti?p tr??c khi chuy?n sang hai h??ng (150/404 c?nh trong adjacency). C?c l?p c?n l?i kh?ng ???c coi l? ?? h?c.
- Job Kaggle `anhktrng/logrca-gnn0-pilot-10-percent-20261201-01`, notebook version 2, accelerator y?u c?u Tesla T4, tr?ng th?i g?n nh?t **QUEUED**. Version 1 ?? kh?i ch?y tr?n Tesla T4 nh?ng d?ng tr??c trainer do notebook d?ng sai ???ng d?n file; ?? l?u log, s?a c? ch? d? mount v? ??y version 2. **Ch?a c? optimizer step, checkpoint ho?c metric** c?a l?n hu?n luy?n m?i t?nh ??n l?c c?p nh?t n?y. Kh?ng submit job th? hai.
- Trainer m?i: `scripts/train_gnn0_pilot10_gatv2.py`, random initialization, GATv2, Train-only normalization, split/group leakage check, checksum check, Test unopened; kh?ng d?ng MLP, checkpoint, OOF ho?c cache LEGACY. L??t n?y l? feasibility development, kh?ng ph?i full 66-class training hay official model.
- Artifacts ??a ph??ng v? log: `results/kaggle-gnn0-pilot-10pct-v1/`. Link Kaggle: https://www.kaggle.com/code/anhktrng/logrca-gnn0-pilot-10-percent-20261201-01 .

# Trạng thái dự án LogRCA

## Lịch sử — GNN pilot 10% trên 66 lớp có nhãn (2026-12-01)

- Đã tạo package pilot bất biến seed 1305 tại `data/processed/gnn-pilot-10pct/{gnn0,gnn1,gnn2,gnn3}` bằng `scripts/build_gnn_pilot.py`. Bốn manifest đều ghi `test_access: none` và checksum source/output.
- GNN0: 14.470 Train groups, chọn 1.447 group (10,00%); pilot có 63.002 entity records, gồm 18.142 Train records và full 44.860 Validation records; mapping canonical đúng 66 lớp có nhãn nguồn. Chỉ 277 cạnh `declares` có evidence/endpoint/split hợp lệ được giữ trong ledger riêng; không ghi candidate hoặc runtime edge làm adjacency huấn luyện.
- **Giới hạn hỗ trợ lớp của pilot:** mapping 66 lớp không đồng nghĩa 66 lớp có dữ liệu huấn luyện. Kiểm tra trực tiếp `class-support.json`, `targets.parquet`, `features.parquet` và `groups.parquet` cho thấy Train của pilot có 32 lớp có record nhưng chỉ **3 lớp có feature hợp lệ** (Host, Service, Task; 15.047 feature-backed records trong 1.191 group). Validation có 53 lớp có record, 18 lớp có feature hợp lệ. Do đó pilot này **không đủ điều kiện huấn luyện/đánh giá 66 lớp**; chưa được gọi là mô hình 66 lớp. Ở tensor nguồn đầy đủ trước sampling, Train có 66 lớp có nhãn nhưng feature-backed support là 29 lớp; Validation có 53 lớp có nhãn, feature-backed support là 18 lớp. Các số liệu này không bao gồm Test.
- GNN1: 85 Train incidents, chọn 8 incident (9,41%), giữ 2.400 Train windows; full 20 Validation incidents và 6.000 Validation windows. Nhãn `pre/post_injection` vẫn được ghi là proxy/weak, không gọi ground truth.
- GNN2: giữ cùng 8 incident Train và 20 incident Validation; candidate/weak-target records không được relabel. Candidate graph vẫn là thiếu evidence và không được kết hợp GNN0/GNN1.
- GNN3: 0 verified executed/attempted actions và 0 verified outcomes; package action supervision giữ 25 weak recommendations (15 `investigate_further`, 10 conditional `mitigate_resource_contention`), 34 unknown-grade candidates, 5 network abstentions, 4 unresolved-target abstentions và 17 seed annotations riêng. GNN3 training vẫn `BLOCKED` vì không có exact-target Train cohort và hai holdout target chưa map chính xác. Khi mở khóa, dùng 100% eligible Train groups (full-cohort, không phải pilot 10%); đây là mức sử dụng dữ liệu, không phải accuracy 100%.
- Trạng thái huấn luyện: chưa chạy GNN mới. Kaggle CLI đã xác thực qua cấu hình máy hiện có; quota API tại lần kiểm tra 2026-12-01 báo còn 29,19/30 GPU-hours (free-tier), nhưng đây chỉ xác minh quota, không xác minh một runtime T4 cụ thể. Kernel gần nhất là notebook mặc định, tắt GPU và gắn Frozen-71; không phải run pilot 66 lớp. Output/status API hiện trả 404 cho kernel đó. Pilot Train chỉ có 3 lớp feature-backed nên không gửi job và không gọi đây là run 66 lớp. Chưa có incident-level metric hoặc claim >88%; kết quả cuối vẫn NOT ESTIMABLE cho đến khi có nhãn root-cause được xác minh độc lập và independent application/deployment holdout.

- Ghi chú chuyển hướng cũ bên dưới đã được supersede: ontology/catalog có 100 lớp nhưng GNN0 dùng đúng **66 lớp có nhãn gốc**; không sinh nhãn cho 34 lớp còn thiếu. Ưu tiên pilot GNN-only khoảng 10% Train groups; bỏ feature-only MLP.
- Trạng thái dữ liệu: current labeled bundle có 66/100 lớp; feature-backed support thấp hơn label coverage. Pilot 10% hiện có feature hợp lệ cho Train ở Host/Service/Task, và chưa đáp ứng cohort huấn luyện 66 lớp. Historical frozen head có 71. GNN1/GNN2 có proxy/weak supervision; GNN3 có weak recommendation references nhưng 0 executed-action/outcome labels đã xác minh.
- Scorecard ở [`docs/research-direction/gnn-scorecard.md`](docs/research-direction/gnn-scorecard.md) định nghĩa mục tiêu **>88% incident-level end-to-end success** (fault detected trong tolerance và đúng root cause Top-1), cùng precision/recall/F1, false-positive rate, class metrics, uncertainty, calibration và integrity gates. Chưa có kết quả mới được chấm.
- Kế hoạch sampling: khoảng 10% Train groups lấy deterministic, giữ group nguyên vẹn, Validation gốc, Test đóng; ghi actual record fraction, adjacency evidence, logits, checkpoint và checksum trong artifact riêng. Xem [`docs/research-direction/independent-training-and-fusion-plan.md`](docs/research-direction/independent-training-and-fusion-plan.md).

## Ghi chú lịch sử — bản nháp chuyển hướng trước (superseded)

Các con số về cohort ba lớp, 18 chiều hoặc MLP baseline trong ghi chú bản nháp cũ không còn là chỉ dẫn hiện hành. Prompt thực thi đầy đủ và trạng thái mục tiêu 66 lớp nằm tại `docs/research-direction/LOGRCA_CODEX_EXECUTION_PROMPT.md` và `docs/research-direction/gnn-scorecard.md`.

## Cập nhật 2026-12-01 · graph V3 và giao diện cạnh

- Bản đồ hệ thống hỗ trợ bấm vào cạnh để xem node nguồn/đích, loại quan hệ, evidence, thời gian và SHA-256. Checkbox lọc loại cạnh chỉ đổi phần hiển thị; không chỉnh sửa adjacency huấn luyện.
- `results/gnn0-unified-v3-graph-v4/` có 1.166 cạnh `declares` tĩnh đã xác minh: 964 Train, 202 Validation. Không có cạnh runtime đã xác minh trong adjacency này.
- Đã thêm `scripts/train_gnn0_unified_v3.py` để so sánh GATv2 với MLP feature-only trên tensor Unified V3. Tập chứa 230.585 hàng Train/Validation; support floor hiện chọn 3 lớp (Service, Task, Host), tổng 188.762 hàng có feature cho loss. Static edges chạm 0 node mục tiêu được chọn ở cả hai split; chưa thể kết luận GATv2 có lợi ích từ cạnh.
- Notebook và package T4 mới ở `results/gnn0-colab-handoff-v2/`. Package không có Test, raw observations hay edge candidates chưa xác minh. Máy local PyTorch CPU-only; lượt train mới vẫn **0 optimizer steps** cho đến khi notebook chạy xong trên Colab T4.

## LogRCA V2 · thực nghiệm phát triển

V1 vẫn phục vụ tại `http://127.0.0.1:8765/`. V2 chỉ mở rộng các panel nghiên cứu và replay; checkpoint inference chính vẫn thuộc V1. Không tạo Test mới và không tải nguồn mới.

### Tái lập

```powershell
python scripts/run_gnn0_graph.py v2-entity --data data/processed/gnn0-frozen71-v2 --output results/logrca-v2-repro-entity --epochs 12
python scripts/run_gnn0_graph.py v2-cross --data data/processed/gnn0-frozen71-v2 --output results/logrca-v2-repro-cross --variant results/logrca-v2-repro-entity --epochs 5
python scripts/infer_logrca_v2.py --incident "ID_VALIDATION"
python scripts/serve_logrca.py --port 8765
```

Các checkpoint nghiên cứu chính thức ở `results/logrca-v2/entity/` và `results/logrca-v2/cross/`. State optimizer/scheduler được lưu khi áp dụng. Hai lệnh tái lập ở trên chạy lại từ seed cố định trong thư mục mới.

### Diễn giải

- GNN0 có encoder riêng cho từng modality, residual GATv2 và 71 logits. Nhóm RE1 được loại khỏi bước fit. Checkpoint được chọn trên Validation, do đó kết quả downstream vẫn là development.
- Context GNN0 cho RE1 được tính từ prefix cửa sổ và gồm embedding, phân phối, confidence, entropy. GNN1 Frozen tạo đặc trưng ngoài fold theo nhóm. Các cấu hình Joint cho gradient ranking đi vào dự báo, dùng loss dự báo trên cửa sổ normal proxy. GNN0 luôn frozen ở bước này.
- Report GNN2 so sánh cảnh báo nội tại với cảnh báo V1 cố định. Nhãn đích tiêm lỗi và proxy chưa xác minh chỉ dùng cho huấn luyện/chấm điểm. Dependency-aware ranking chưa khả dụng ở RE1.
- Replay RE2 chỉ gồm span đã hoàn tất tại thời điểm truy vấn. Cạnh CALLS giữ trace/capture và bằng chứng gốc. Đường impact thể hiện reachability, chưa xác minh nhân quả. Báo cáo RE1 dùng so sánh cửa sổ đầu/cuối quan sát và không suy diễn phục hồi.
- Mask-only và source-prediction là probe chẩn đoán. Tensor đóng băng chưa đủ căn cứ để phân biệt mọi trường hợp thiếu, stale và not-applicable trên mọi nguồn.
- GNN3 tiếp tục unavailable với 0 action labels. Hai ca phục hồi hiện có vẫn được ghi nhận riêng.

### Dữ liệu bổ sung cần phê duyệt nếu tiếp tục nghiên cứu

| Nguồn đề xuất | Giới hạn đề xuất ban đầu | Mục đích |
|---|---:|---|
| Một capture microservices với metrics và trace cùng deployment, có incident đã xác minh | 1–2 capture, tối đa 100 MB nén | Kiểm tra dependency-aware ranking và replay cùng scope |
| Bản ghi thao tác khắc phục đã thực thi, có timestamp và kết quả quan sát được | Chỉ metadata đã duyệt, tối đa 10 MB | Xác định có đủ action labels cho GNN3 hay chưa |
| Một application/deployment độc lập, giữ nhóm entity và incident nguyên vẹn | Một cohort giới hạn 100 MB nén | Thiết kế đánh giá độc lập V2 |

Các mức dung lượng là đề xuất ngân sách, chưa xác nhận khả dụng. Chưa thu thập, mở Test mới hay thay checkpoint phục vụ.


## Kết quả đánh giá Test đã được phép

GNN0 đã chạy theo giao thức đóng băng. Báo cáo đầy đủ nằm trong `results/logrca-final-test-v1/report.json`. Các đoạn lịch sử mô tả Test khóa phản ánh trạng thái trước lượt đánh giá này. GNN1 và GNN2 vẫn thiếu Test độc lập. GNN3 vẫn unavailable.

### UI và API

Giao diện baseline dùng HTML/CSS/JavaScript thuần, phục vụ bởi Python HTTPServer. Không có build tool hay thư viện đồ thị bên ngoài. Biểu đồ và đồ thị vẽ bằng Canvas, bảng dùng HTML. Bản sao giới hạn của giao diện trước thay đổi ở `results/logrca-ui-baseline-v1/`. Browser host không khả dụng khi thử mở baseline.

| Khu vực | Endpoint và dữ liệu |
|---|---|
| Workspace | `GET /api/summary` cung cấp danh sách incident, cấu hình và trạng thái. `GET /api/incident?id&model` cung cấp ranking, chuỗi điểm, cạnh thời gian và evidence. `GET /api/classify?id&model` cung cấp nhãn, confidence, phân phối và trạng thái. |
| Nhập liệu | `GET /api/upload-example?id` xuất dữ liệu quan sát đã đóng băng. `POST /api/analyze` chạy lại trích xuất, dự báo, ranking và DKG từ JSON đã xác minh. |
| Model Lab | `GET /api/model?model` trả lịch sử và Validation. `GET /api/gnn0-test` trả báo cáo Test tổng hợp, confusion matrix và support. Endpoint này không phục vụ bản ghi Test. |
| Research Hub | `GET /api/research-context` trả số liệu danh mục, nhóm ontology và chỉ số phương pháp. `GET /api/dependencies` trả cạnh RE2 tổng hợp. `GET /methods-report` trả bảng theo seed. `GET /api/gnn0-test` cung cấp chỉ số và giới hạn Test. |

Điều hướng lưu không gian, incident và node trong URL. Playback đồng bộ các cửa sổ và cạnh thời gian có quan sát, giữ ranking tại cutoff đã công bố. Với cohort RE1-SS, replay snapshot toàn hệ thống và quan hệ liên dịch vụ của incident chưa đủ evidence. GNN3 hiện không cung cấp hành động. Kiểm tra trực quan ở cả hai theme và ảnh màn hình còn chờ browser host.


## Bàn giao nghiên cứu

### Kiến trúc thực tế

```mermaid
flowchart LR
    Raw["Quan sát đã đóng băng"] --> Feat["Kiểm tra nguồn và trích xuất cửa sổ"]
    Entity["Tensor thực thể và feature bằng chứng"] --> G0["GNN0 · 71 logits"]
    G0 --> Cal["Temperature scaling · phân phối và confidence"]
    Feat --> KG["DKG · giữ mọi node, cạnh có bằng chứng"]
    Cal --> KG
    KG --> G1["GNN1 · sai số dự báo GATv2 + GRU"]
    KG --> G2["GNN2 · temporal ranking, ensemble 3 seed"]
    G1 --> Result["Kết quả và bằng chứng"]
    G2 --> Result
    KG --> Result
    Result --> G3["GNN3 · giao diện hành động, unavailable"]
```

Phân phối GNN0 và confidence đi theo metadata của node đến kết quả downstream. Đầu vào checkpoint GNN1 và GNN2 dùng đặc trưng cửa sổ như lúc huấn luyện. Ngưỡng confidence Unknown cũ chỉ còn là phép đối chiếu. Unknown mặc định báo thiếu feature hoặc lớp dự đoán chưa có giám sát dương và giữ nguyên node.

### Chạy và tái lập

```powershell
# Ứng dụng cục bộ
python scripts/serve_logrca.py --port 8765

# Suy luận từ quan sát của một incident Validation thật
python scripts/handoff_runtime.py --incident "ID_INCIDENT"

# Xuất và nạp lại tệp JSON quan sát đã đóng băng
python scripts/handoff_runtime.py --incident "ID_INCIDENT" --export-raw | Set-Content -Encoding UTF8 logrca-incident.json
python scripts/handoff_runtime.py --input logrca-incident.json

# Tái lập phương pháp nghiên cứu trong thư mục mới
python scripts/run_gnn0_graph.py incident71 --output results/logrca-methods-reproduction --epochs 6

# Tái lập hai seed checkpoint GNN0 đã chốt trên tensor hiện có
python scripts/run_gnn0_graph.py optimize71 --data data/processed/gnn0-frozen71-v2 --output results/logrca-gnn0-reproduction --variant evidence --epochs 24

# Kiểm tra lệnh ở chế độ khóa
python scripts/final_test_logrca.py
```

Mở `http://127.0.0.1:8765/`. Workspace cho phép tải xuống quan sát của một incident Validation, rồi tải tệp lên để chạy lại trích xuất feature, forecast và ranking. Phân tích chạy bằng PyTorch và artifact cục bộ. Upload xác minh khớp nguồn đã đóng băng và không ghi thêm dữ liệu vào dataset.

### Checkpoint và báo cáo

| Thành phần | Artifact |
|---|---|
| GNN0 chính | `results/gnn0-optimization-evidence-v1/encoder_evidence_seed1305-best.pt` |
| GNN0 seed đối chiếu | `results/gnn0-optimization-evidence-v1/encoder_evidence_seed1306-best.pt` |
| Calibration | `results/logrca-final-models-v1/gnn0-calibration.json` |
| GNN1 chính | `results/logrca-incident-optimization-v3/anomaly-best.pt` |
| GNN2 ensemble | `results/logrca-final-methods-v1/projection_weighted_joint_loss-{1305,1306,1307}-best.pt` |
| GNN3 | Kiến trúc, masked loss và giao diện huấn luyện/suy luận. Trạng thái unavailable |
| Bảng 11 phương pháp | `results/logrca-completion-v1/methods-table.html` và `methods-by-seed.json` |
| Kiểm chứng GNN1 | `results/logrca-completion-v1/gnn1-verification.json` |
| Khóa phiên bản | `results/logrca-completion-v1/evaluation-protocol-final.json` |

### Giới hạn và Test

Đây là kiến trúc nghiên cứu bốn GNN với ba GNN đã huấn luyện. Có 0 action labels và hai ca phục hồi có bằng chứng. GNN1 dùng nhãn proxy. GNN2 xếp hạng theo đích tiêm lỗi và graph thời gian. Cạnh RE2 được hiển thị riêng theo phạm vi, vì cohort RE1-SS thiếu khóa liên kết deployment phù hợp. Chỉ số Validation trên số nhóm nhỏ dùng cho nghiên cứu, chưa xác lập ý nghĩa thống kê. Thời gian huấn luyện theo seed đo từ lượt tái lập có cùng kết quả xếp hạng.

Manifest downstream chỉ ghi 85 incident Train, 20 Validation và 0 Test đủ điều kiện được lập hồ sơ. Giữ Test khóa và giữ nguyên các cohort hiện có. Sau khi có xác nhận riêng, lệnh đánh giá duy nhất cho GNN0 là:

```powershell
python scripts/final_test_logrca.py --unlock-test --output results/logrca-final-test-v1
```

Lệnh kiểm tra SHA-256 của cấu hình, checkpoint và các manifest trước khi mở Test. Báo cáo confidence abstention cũ ở mục chẩn đoán riêng. GNN1/GNN2 sẽ trả trạng thái thiếu Test độc lập đã lập hồ sơ. GNN3 giữ trạng thái unavailable.


## Tích hợp nghiên cứu cuối kỳ

- Checkpoint development GNN0 là `results/gnn0-optimization-evidence-v1/encoder_evidence_seed1305-best.pt`. Giữ 71 logits. Seed thứ hai và các ablation vẫn nằm trong artifact gốc.
- GNN0 dùng temperature scaling và ngưỡng Unknown chọn trên nửa nhóm Validation. Phần nhóm còn lại dùng để đo NLL, ECE, coverage, chỉ số raw và chỉ số sau từ chối. Recall theo lớp tính cả dự đoán bị từ chối vào mẫu số. Báo cáo raw trên 50 lớp ban đầu và với mẫu số cố định 71 lớp.
- Bốn cấu hình GNN1 dùng các cửa sổ quá khứ để dự báo. Mốc tiêm lỗi chỉ phục vụ nhãn huấn luyện proxy và chấm điểm. Chọn thử nghiệm theo Recall trên nhóm hiệu chuẩn với Precision tối thiểu 90% và FPR tối đa 1%; đánh giá trên nhóm Validation tách riêng với cửa sổ chung. Checkpoint GNN1 đã có tiếp tục dùng trong luồng chính dựa trên đối chiếu calibration.
- GNN2 dùng ensemble hạng nghịch đảo của ba seed đã định trước. Oracle chấm đủ incident có nhãn đích tiêm lỗi. End-to-end chấm 0 nếu chưa có cảnh báo trong khoảng đánh giá tại thời điểm cắt đã đóng băng hoặc đích vắng khỏi danh sách. Candidate Recall dùng toàn bộ incident cùng cohort làm mẫu số. Khoảng đánh giá dùng mốc tiêm lỗi để phân biệt báo sớm và phát hiện; mốc này không đi vào mô hình.
- DKG của incident RE1-SS gồm cạnh thời gian có quan sát. Cạnh liên dịch vụ RE2 chỉ hiển thị trong phạm vi trace tương ứng. GNN3 báo thiếu mô hình học với 0 action labels.
- Kết quả và provenance của 20 incident nằm ở `results/logrca-final-integration-v2/integration.json`. Nhật ký thử nghiệm, mean và standard deviation theo phương pháp nằm ở `results/logrca-final-integration-v2/method-aggregates.json`.

## Giao thức Test đã chuẩn bị

Test chưa được mở. Khi có xác nhận riêng, dùng lệnh một lần cho GNN0:

```powershell
python scripts/final_test_logrca.py --unlock-test --output results/logrca-final-test-v1
```

Lệnh kiểm tra checksum checkpoint, tạo tensor Test-only trong thư mục mới và dùng normalization, temperature, ngưỡng Unknown đã chốt. Báo cáo Accuracy, Macro Precision, Recall, F1 và confusion matrix 71×71 trên toàn bộ Test và nhóm có feature. Lưu riêng nhóm được chấp nhận, coverage và per-class recall tính từ chối là lỗi. Các chỉ số theo support và chỉ số Macro F1 theo mẫu số 71 được giữ cùng nhau. Phần GNN1/GNN2 cần cohort Test có cửa sổ và nhãn phù hợp; protocol proxy Validation được bảo toàn cho đến khi có xác nhận và xác minh cohort. GNN3 chưa có nhãn để chấm.


## Tối ưu trên split đóng băng

- Kết quả GNN0 gốc vẫn ở `results/gnn0-frozen71-v2/`. Các thử nghiệm mới ở `results/gnn0-optimization-v1/` và `results/gnn0-optimization-evidence-v1/`.
- Kiểm tra confusion, normalization, độ thưa và tín hiệu nhận diện nguồn ở `results/gnn0-optimization-diagnostics-v1.json`. Sidecar phép đo có provenance ở `results/logrca-frozen-evidence-v2/`.
- GNN1 có hai đánh giá riêng cho pha tiêm lỗi và phát hiện bất thường theo nhãn proxy. GNN2 dùng OOF theo nhóm nguồn cho fusion frozen. Các kết quả chính thức nằm ở `results/logrca-incident-optimization-v3/`.
- GNN3 có giao diện suy luận và trạng thái thiếu dữ liệu huấn luyện. Hai ca phục hồi có bằng chứng; bảng hành động có 0 bản ghi.

Chạy Workspace, Model Lab và Research Hub trên máy cục bộ.

```powershell
python scripts/serve_logrca.py --port 8765
```

Mở `http://127.0.0.1:8765/` trong trình duyệt. Giao diện đọc artifact tại chỗ và gọi checkpoint PyTorch khi phân loại.


## Phạm vi đã đóng băng

- Ontology giữ 100 lớp. GNN0 sử dụng mapping cố định 71 lớp từ danh mục dữ liệu đã đóng băng.
- Tensor và graph chính thức nằm ở `data/processed/gnn0-frozen71-v2/`. Train có 198.241 node, Validation có 56.617 node và Test khóa 24.355 bản ghi. Graph có 40.012 cạnh có bằng chứng.
- GNN0 dùng hai tầng GATv2, 71 logits và checkpoint `results/gnn0-frozen71-v2/gatv2_multimodal-best.pt`. Validation Macro F1 là 0,2947 trên 50 lớp có thể chấm và 0,2076 theo mẫu số cố định 71 lớp.
- Kết quả của tám cấu hình nằm ở `results/gnn0-frozen71-v2/comparison.json`. Support từng lớp nằm ở `results/gnn0-frozen71-verification-v2/support-by-class.json`.
- Dynamic KG, GNN1, GNN2 và các cấu hình fusion nằm ở `results/logrca-research71-v1/`. GNN3 trả trạng thái thiếu bằng chứng vì bảng hành động trống.

## CLI cho incident đã ghi nhận

```powershell
python scripts/infer_logrca.py --data data/processed/gnn0-frozen71-v2 --gnn0 results/gnn0-frozen71-v2/gatv2_multimodal-best.pt --incident "ID_INCIDENT" --ranker results/logrca-research71-v1/joint-best.pt
```

Có thể dùng `--entity "ID_THUC_THE"` để chạy riêng GNN0. CLI xuất kết quả bằng JSON.

## Lịch sử các phiên bản trước

Clean rebuild: Unified V3 and GNN0 tensor V2 are verified. CPU MLP development runs have artifacts, but their perfect two-class Validation result is contaminated by source/class-specific feature signatures; checkpoints are diagnostic only and not accepted for downstream use. No graph model, 100-class model or Test evaluation exists.

## Latest verified continuation

- Built and verified `google-clusterdata-2011-2-host-tasks-v2` without modifying the original task bundle or `unified-v2`. The new bundle has 190,926 Tasks, 450,146 observations and 107,545 evidence-backed `scheduled_on` intervals. It reports 3,441/748/706 distinct job groups in Train/Validation/Test; 74,978 intervals have no observed closure and therefore retain null `valid_to`. These are deterministic source counts; confidence intervals do not apply.
- Interval semantics: starts at SCHEDULE, closes at the next terminal or reschedule event, uses half-open validity, and includes start/end event evidence when closed. Null end means closure was not observed, not that placement is proven ongoing. Cross-split relations remain excluded.
- Reproducibility/validation: `python main.py build-google-clusterdata-2011-2-task-intervals` completed; both new and original task-bundle verifiers passed; `python -m pytest -q` passed 31 tests. During the build, sampled peak system CPU/RAM were 60.3%/69.6%; no paid or remote compute.
- Unified V3 and tensor V2 now exist; the relation ledger remains candidate-only. Temporal candidates are not inference-time edges until an aligned snapshot and leakage/shortcut checks are established.
- Added the licensed Google Cluster Data 2011-2 task-events shard and adapter. The artifact has 190,926 `(job_id, task_index)` Task identities, 12,583 Host identities, 450,146 observations and 107,545 split-safe `scheduled_on` relations. It has no incidents or actions. FAIL/EVICT are source lifecycle events, not root-cause labels.
- `unified-v1` remains unchanged. `unified-v2` contains 253,543 entity records, 1,583,796 observations, 107,586 relations, 107 incidents and 0 actions; 64/100 classes have labels. Labeled classes by Train/Validation/Test: 64/51/32; labeled records: 184,761/44,658/24,124. Unique split groups from `splits.parquet`: 14,470/3,167/3,130. These are deterministic counts; confidence intervals do not apply.
- The 203,509 Host/Task identities are source-scoped records from one Borg cell, not independent-cell or new-family generalization evidence. KubeObjects remain declarative and local captures remain capture-scoped.
- Historical tensor V1: `data/processed/gnn0-dev-tensors-v1/`. It excludes Test rows and keeps targets out of features. It has 151,347 Train and 37,470 Validation entities across 26 eligible classes, 64 Train-selected numeric fields (128 mean/std value dimensions), separate masks/state counts, and 0 graph edges. There are 33,377 featureless Train and 7,188 featureless Validation labeled entities. `APIEndpoint` has 2 Train/0 Validation featured entities; `Request` has 12/0.
- Validation command: `python main.py verify-gnn0-tensors` passed. Full suite: `python -m pytest -q` passed 29 tests. Resource monitor during tensorization observed peak CPU 55.8%, RAM 62.2%; no paid or remote compute.
- At the earlier V1 stage no model/checkpoint existed; local PyTorch was CPU-only. Sparse class support and the empty model adjacency still make the bundle unsuitable for claiming GNN/GAT training readiness.
- The Google task bundle's existing `job_groups_by_split` metric is mislabeled: it repeats task-record counts (141,275/35,220/14,431), not unique job-group counts. Do not use that field as a group count; the overall distinct job count is 4,895. Unified split-group counts above were recomputed from actual split tables.

## Latest verified training continuation

- `python main.py train-gnn0-development` historically produced the V1 development output from tensor V2, seed 1305, CPU PyTorch 2.10.0, four Torch threads. The output was removed during cleanup. CUDA unavailable; no paid or remote compute. Test rows loaded: 0.
- Two MLP runs (plain and inverse-square-root class-weighted CrossEntropy) each completed 16 epochs, 1,184 optimizer steps, best epoch 1. Both report Validation Accuracy/Macro Precision/Macro Recall/Macro F1 = 1.0; grouped 95% CIs are [1.0, 1.0]. These are **not valid generalization claims**.
- Only Task and Host were trainable under entity/group support floors. Task: 141,303/35,220 Train/Validation rows across 3,443/748 groups. Host: 8,739/1,923 across 8,739/1,923 groups. Service (1,277/300) was excluded: only 18/4 groups.
- The V1 feature-signature audit (output removed during cleanup), seed 1305, found near-exclusive Task signatures (`priority`, `cpu_request_cores`, `disk_request`, `event_type`, `memory_request`, `task_lifecycle_event`) and Host signatures (`capacity_cpu`, `capacity_memory`) in both splits. This explains the perfect score as a shortcut risk; checkpoints must not be used downstream. No independent-source/family evaluation has been done.
- The separate V2 feature-signature audit (output removed during cleanup) bound the analysis to verified tensor outputs and the training run manifest. It audited the selected Task/Host cohort: 62/64 features met the >=99% Task / <=1% Host presence criterion, while two Host capacity fields met the inverse criterion. The Train-derived rule predicted all 37,143 featured Validation rows correctly (1.0 accuracy, zero abstentions), confirming source/class signature shortcut risk. Test rows and source Parquet were not read.
- `run_manifest.json` input, metrics, history, audit and checkpoint SHA-256 checks passed; both checkpoints load with matching class maps. No Test inference was performed.
- Resource monitor: 77 samples; peak CPU 75.2%, RAM 76.7%; zero samples at/above 85%. Training source SHA-256: `93e7fc04837d9374088b94339c8d1283e8cc6d5e560c745b020d82cdb834b8cd`. Git HEAD unavailable (`null`).
- Validation: `PYTHONPATH=src python -m pytest -q` passed 36 tests; `python -m py_compile ...` passed. Plain pytest initially failed collection because `src` was not on `PYTHONPATH`; no code defect.
- Follow-up validation: the focused audit/tensorizer/trainer set passed 16 tests with `--basetemp .pytest-tmp-gnn0-audit-session`; default pytest temp setup failed with Windows `WinError 5` before running four fixture-based tests. The audit script also passed `python -m py_compile`.
- Next: design feature/source-signature ablations and obtain multi-source support before accepting metrics/checkpoints; do not overwrite immutable run V1. Graph readiness remains unmet (0 training adjacency edges).

## Implemented

- Official 100-class ontology and `logrca-unified-v1` schema retained.
- RCAEval RE1-SS, expanded KubeObjects and Google Cluster Data bundles retained separately.
- Selected 58 first-party controlled local capture groups; copied only allowlisted manifests and referenced evidence, excluding credential/host/volume/query-log/module-inventory data.
- Local adapter produced 124 capture-scoped labeled records, 174 observations, 41 evidence-backed relations and 2 incidents; 0 independently resolved runtime identities and 0 actions.
- Unified adapter namespaces entity, group and relation identity by source bundle; preserves existing group splits, provenance and source-local relations. It performs no cross-source identity joins or random resplitting.
- Unified outputs: entities, observations, relations, labels, splits, incidents, actions, 100-row class coverage, metrics and checksummed manifest.

## Verified runs

- `python main.py build-local-runtime-captures`: passed; 58 capture groups, 38 local label types and 124 records. `python -m pytest -q tests\test_local_runtime_captures.py`: 4 passed.
- `python main.py build-unified-dataset`: passed build and published-output verification. Result: 62,617 entity records; 64/100 classes labeled (Train 64, Validation 50, Test 31); 43,486/9,438/9,693 labeled records by split; 1,133,650 observations; 41 relations; 107 incidents; 0 actions.
- Independent runtime identities: 12,583 Google Host IDs only, all from one Borg cell; local captures remain unresolved. KubeObjects are declarative, not runtime entities. Do not describe the union as 64 independent runtime classes.
- Split groups: Train 11,029; Validation 2,419; Test 2,424. Source groups remain namespaced; Test records are only structurally counted, not used for model selection/evaluation.
- Exact per-class counts and the 36 unsupported classes are in `data\processed\unified-v1\class-coverage.csv`. The source and output SHA-256 values are in `dataset_manifest.json`; its SHA-256 is `b9468ad3b23df75e7d6c2fb3a57b3f3c9191b57822be9c7a9fa763e2e1950dbd`.
- `python -m pytest -q`: 18 passed. `python -m py_compile src\logrca\adapters\unified_dataset.py main.py tests\test_unified_dataset.py`: passed.
- Pylance diagnostics for the unified adapter, CLI and focused tests: no diagnostics.
- Unified manifest seed 1305; aggregation is deterministic and preserves source split artifacts. No model training, locked Test evaluation, remote compute or paid service was used. Project Git HEAD is unavailable (`null`).
- Resource snapshots: RAM 68.37% observed during the merge and 55.86% after tests; five post-build CPU samples averaged 20.96% (maximum 37.88%). CPU peak during the long merge was not recorded.
- Deterministic integrity counts have no confidence intervals; no model metrics were produced.

## Not implemented / next executable work

- 36 ontology classes remain unlabeled; continue only with source-backed mappings and provenance. Highest-value candidates need evidence for runtime/container, process, network, messaging, database-instance and observability identities.
- No cross-source identity resolution, GNN0-GNN3, Dynamic KG inference, recovery outcomes, action labels or model evaluation.
- The new task-bundle metric corrects distinct job-group counts. The old task bundle remains immutable and retains its historical mislabeled field; use V2 interval bundle counts for subsequent work.
- No independent-cell or new-application-family holdout claim; existing Google Host coverage is one cell and local captures are development-only.
- Identify and verify another license-compatible public source or safe local telemetry source; do not infer classes from ambiguous object names or synthesize records.

## Current gates

| Check | Status | Evidence |
|---|---|---|
| Local capture integrity and tests | PASS | 58 groups; 4 focused tests; checksummed raw evidence |
| Unified schema, references, split isolation and checksums | PASS | `python main.py build-unified-dataset`; verified output manifest |
| GNN0 tensor artifact integrity and Test exclusion | PASS | `python main.py verify-gnn0-tensors`; 29 tests pass |
| GNN0 graph-model readiness | NOT MET | 0 tensorized graph edges; only 26 classes have Train and Validation features |
| 100 ontology classes with labels | NOT MET | 64 labeled, 36 zero in class coverage |
| Independent runtime coverage across families | NOT MET | 12,583 trace-scoped Hosts from one Borg cell; 0 local resolved identities |
| CPU/RAM during latest tensorization | PASS | Peak CPU 55.8%, RAM 62.2%; earlier unified merge CPU peak remains unrecorded |

## Trạng thái xác minh Unified V3 (2026-12-01)

Tham chiếu hiện hành: số liệu được đối chiếu trực tiếp từ `data/processed/unified-v3/metrics.json`, `data/processed/gnn0-dev-tensors-v2/metrics.json` và graph report ở `results/gnn0-unified-v3-graph-v4/`. Phần này supersede các số lịch sử ở trên khi mô tả Unified V3. Test vẫn khóa.

- Unified V3: 254.940 entity records; 203.509 independent runtime entities trong phạm vi nguồn; 1.583.796 observations; 108.983 relations; 107 incidents; 0 actions. Ontology có 100 lớp, trong đó 66 lớp có nhãn. Entity Train/Validation/Test: 185.725/44.860/24.355.
- Tensor V2 chỉ gồm Train/Validation. Có 26 lớp feature-backed ở cả hai split theo `_has_observed_feature`; 18 lớp có numeric value mask ở cả hai split. Các bảng per-class gồm entity support, group support và nhãn theo nguồn nằm trong `results/gnn0-unified-v3-graph-v4/graph-report.json`. Nhãn Train/Validation có 230.577 nguồn `rule` và 8 nguồn `authoritative`; rule-derived không đồng nghĩa nhãn được xác minh độc lập.
- Tensor hiện có 128 numeric aggregate dimensions cùng value masks/state counts. Text, structural, temporal và measurement freshness chưa có trong tensor này. Ground-truth type/label và identity/provenance không được thêm làm feature.
- Trong 106.518 relation candidates Train/Validation, 1.166 cạnh `declares` có evidence locator, endpoint ID/index khớp, cùng source namespace, collection group và split, không có runtime timestamps. Adjacency declarative chứa Train 964 và Validation 202. Còn 105.349 cạnh cần aligned temporal snapshot, 3 validity chưa xác minh; 2.465 Test candidates bị loại. Không có runtime microservice edge được xác minh từ tensor/manifest hiện tại.
- Coverage graph static: Train 185.725 nodes, 184.091 isolated, 184.761 weak components; Validation 44.860 nodes, 44.523 isolated, 44.658 weak components. Đây là đồ thị cấu hình khai báo, không đại diện runtime dependency.
- Artifact graph hiện hành là `results/gnn0-unified-v3-graph-v4/`; script tái lập là `scripts/build_gnn0_unified_v3_graph.py`. Tensor và checkpoint cũ không bị sửa. Thư mục graph V3 là output lỗi dở dang, có marker `INCOMPLETE.txt`, không dùng.
- Trên Unified V3 chưa có optimizer step, checkpoint hay evaluation GNN0 mới. Local PyTorch CPU-only và không có runtime Colab/Kaggle khả dụng trong phiên, nên không chuyển sang full training CPU. Các checkpoint trong `gnn0-frozen71-v2` và `gnn0-optimization-evidence-v1` thuộc split/artifact riêng; không coi là đã huấn luyện trên Unified V3.

## Kiểm chứng telemetry links và DKG (2026-12-01)

- Đã đọc schema DKG, adapter, pipeline tạo DKG, tensor relation ledger Train/Validation, local capture relations và hai pilot RCAEval đã gắn `development_only`. Không đọc Test và không sửa raw evidence.
- Validator mới: `scripts/validate_dkg_telemetry_links.py`; quy tắc tái sử dụng ở `src/logrca/preprocessing/dkg_telemetry.py`; fixture tests ở `tests/test_dkg_telemetry.py`. Output hiện hành: `results/logrca-dkg-telemetry-validation-v6/` gồm `telemetry-edge-ledger.jsonl`, `validation-report.json`, `manifest.json` và SHA-256.
- Ledger hợp nhất có 106.623 quan hệ: 1.166 `declarative_dependency`, 102 `runtime_observed`, 105.355 `candidate_unverified`; có 0 cạnh phủ định đủ điều kiện để gọi `no_observed_interaction`. Các candidate giữ nguyên trạng thái, không được đưa vào adjacency runtime.
- Unified tensor relation ledger chỉ gồm 106.518 cạnh Train/Validation: 1.166 declarations có locator evidence; 105.349 cần temporal snapshot/định danh hoặc validity alignment. Validator xác nhận endpoint ID↔index, split và evidence; 0 lỗi. Trong temporal candidates, 105.311 `scheduled_on` nối hai collection group khác nhau (100.765 Train, 4.546 Validation); đây là quan hệ candidate có thể hợp lệ giữa Task/Host, vẫn chưa được materialize thành adjacency vì thiếu temporal snapshot phù hợp. Validator chỉ coi lệch group là lỗi cho declaration tĩnh. Hai declaration local `serves` bổ sung vào số declarative.
- 41 local relations: 12 `calls` là Request→APIEndpoint theo request capture; 2 `serves` là service→APIEndpoint được đối chiếu chính xác với `server_requests`; cả hai loại đều là runtime route evidence, không phải service-to-service RPC. 24 `dispatches` có `task_id` trùng chính xác giữa `published` và `executed`. Hai `contains` và một `hosts` vẫn unverified. Không có lỗi endpoint/group/evidence được báo.
- Pilot Online Boutique: 392.420 span rows, 168.911 quan sát cross-service parent-child, 9 cặp service có trace/span evidence trực tiếp. Pilot Train Ticket: 628.113 span rows, 159.796 quan sát cross-service parent-child, 55 cặp. Đây là capture `development_only`, không phải runtime identity đã map vào Unified V3. Snapshot DKG hiện có thêm 72 và 357 `OBSERVED_BY` theo prefix metric; các cạnh này là `candidate_unverified`. Khi bỏ metric-series links, số service node cô lập lần lượt là 6/13 và 43/69; components 7 và 45. Vì vậy số isolated=0 trước đây từ graph có OBSERVED_BY không đo service dependency coverage.
- Online Boutique trace `serviceName` hiện có 7 service, trong đó `frontendservice`; không có các metric-prefix identity `frontend`, `frontend-external`, `adservice`, `cartservice`, `redis`, `shippingservice` trong serviceName. Tuy vậy operationName ghi 10.281 `AdService/GetAds`, 17.453 phương thức `CartService`, 5.226 phương thức `ShippingService`, và 18.358 operation `frontend`. Do schema không có span kind/peer service, các operation này không đủ xác minh target service/entity; giữ unresolved/candidate, không gộp `frontendservice` với `frontend`.
- Pilot trace schema có `traceID`, `spanID`, `parentSpanID`, `serviceName`, `operationName`, timestamp/duration/status. Thiếu peer/remote service, span kind, typed HTTP route/protocol, DB client/server identity, deployment/Pod UID gắn vào span, sampling/drop coverage và clock calibration. Logs hiện có không cùng capture Online Boutique pilot; adapter không trích correlation ID. Không có căn cứ để kết luận service chưa thấy trong span không hề tương tác.
- Validation cuối: `python -m pytest -q tests/test_dkg_telemetry.py` — 7 passed; `python -m py_compile scripts/validate_dkg_telemetry_links.py scripts/build_dkg_enrichment.py src/logrca/preprocessing/dkg_telemetry.py` — passed; script chạy xong, hashes output khớp manifest. Không tải dữ liệu, train model hay truy cập Test.
- Bước cần thiết để nâng candidate: cùng deployment/capture có resource identity (namespace/cluster/deployment/Pod UID), span kind và `peer.service`/remote endpoint, sampling completeness/drop counters, clock alignment; log correlation IDs; DB client/server attributes; producer/consumer message ID; network flow endpoints. Nếu không có các trường đó, giữ quan hệ unresolved và không tạo cạnh.

## Quyết định development GNN0 trước seminar (2026-12-01)

- Không có `AGENTS.md` trong repository hoặc các thư mục cha được kiểm tra.
- Hợp đồng dữ liệu phù hợp nhất cho lượt GNN0 71-logit là `data/processed/gnn0-frozen71-v2/`, không phải tensor V2: mapping có đúng 71 lớp liên tục; node table chỉ có Train 198.241 và Validation 56.617, không có Test; feature-backed lần lượt 162.756 và 46.272. Có 58 lớp có feature ở Train, 50 ở Validation và 50 ở cả hai. 13 lớp thiếu feature ở Train; 21 lớp thiếu feature ở Validation. Đây là hỗ trợ quan sát được, không chứng minh đủ nhóm độc lập cho từng lớp.
- Feature archive hiện có Numeric 60, Text 48, Masks 63, Temporal 4, Structural 2 dimensions (177 tổng). Text là token hashing từ operation và tên tài nguyên khai báo; structural lấy thống kê kề; temporal gồm log timing/age. Trainer fit center/scale trên Train, dùng observation masks, fanout 6×2, batch 512, gradient clipping 1, AdamW và early stopping patience 15. Output head vẫn là 71 logits dù support chưa đủ cho mọi lớp.
- Adjacency frozen71 có evidence/split/time từ pipeline riêng: Train 20.040 cạnh (1.030 declaration tĩnh, 6.748 Borg `scheduled_on` tại snapshot, 38 local capture events, 12.224 trace events); Validation 19.972 (202 declaration, 143 Borg snapshot, 19.627 trace events). Coverage thấp: 9,8% Train và 18,7% Validation có cạnh; đa số node cô lập. Cạnh khai báo không được gọi runtime; trace parent-child, placement snapshot và local capture event giữ lớp evidence riêng. Không dùng các candidate từ Unified tensor làm runtime edge.
- Riêng Unified V3 tensor V2 chỉ có 128 numeric dimensions và ghi `graph_edges_used_for_training=0`; graph V4 có 1.166 declaration tĩnh, không có runtime microservice edges được xác minh trong bundle. Trainer `gnn0_frozen.py` hiện không đọc trực tiếp tensor V2. Trainer `gnn0_gatv2.py` đọc `gnn0-multiclass-v2` với 32 output classes, nên không thay thế lượt 71 lớp.
- Kết quả Validation đã có, không phải lượt mới: checkpoint `gatv2_multimodal` ở `results/gnn0-frozen71-v2/`, best epoch 59, 592 optimizer steps; Accuracy 89,53%, Macro F1 trên 50 lớp có support 29,47%, Macro F1 cố định 71 lớp 20,76%. Không dùng checkpoint này làm upstream mới. Probe `mask_only` và source-signature diagnostics cho thấy rủi ro shortcut; feature masks có sức phân biệt nguồn/lớp cao. Hầu hết nhãn Unified V3 Train/Validation là rule-derived (230.577) và chỉ 8 authoritative; không mô tả kết quả như giám sát độc lập đầy đủ.
- Lượt huấn luyện mới trong phiên này: 0 optimizer steps. PyTorch là `2.10.0+cpu`, CUDA unavailable/device_count 0, `nvidia-smi` không cài; không có tích hợp Colab/Kaggle/cloud GPU trong môi trường. Không chạy full training CPU và không gửi job cloud.
- Có thể chạy khi GPU miễn phí được kết nối: `python scripts/run_gnn0_graph.py optimize71 --data data/processed/gnn0-frozen71-v2 --output results/gnn0-seminar-gatv2-dev-v1 --epochs 200 --variant evidence`. Lệnh này phải được xem như Development Only; dùng khởi tạo mới, không nạp checkpoint cũ. Hiện chưa chạy do blocker GPU.
- Kiểm tra sau sửa phân loại `serves`: `python -m pytest -q tests/test_dkg_telemetry.py` — 7 passed. Ledger v6 đã đổi hai local `serves` thành runtime evidence từ server request; dữ liệu, split và graph huấn luyện không đổi.
- Người dùng yêu cầu dùng Colab T4. Helper điều khiển Windows/Colab lỗi cả trước và sau reset (`failed to write kernel assets: os error 3`), nên chưa thể mở trang đăng nhập hoặc thao tác trong tài khoản. Đã chuẩn bị `results/gnn0-colab-handoff-v1/logrca-gnn0-t4-development.ipynb` và package 280.390.218 byte `logrca-gnn0-t4-trainval-package.zip`; package chỉ gồm Train/Validation frozen71, sidecar evidence, mã trainer và manifest checksum, không có Test/raw evidence. Notebook từ chối nếu không phát hiện CUDA T4, chạy seed 1305/1306 từ random init, giữ output mới và tải kết quả xuống. SHA-256 package `43378ec85b9b149c6e1dfb2ddca6db8467235bc58330b2cd1edf093f4e3db070`; notebook SHA-256 `c6dfecbf5f7e57d8a0b388e770d6abefe66b9000fd7c9883a69e9299340f9cd6`. Chưa upload hoặc huấn luyện trên Colab; cần mở notebook và xác thực/chọn T4 thủ công.
- Người dùng cho phép chuyển sang Kaggle nếu phù hợp. Máy local không có Kaggle CLI/package/API credential; không yêu cầu người dùng gửi API key. Đã tạo notebook thay thế `results/gnn0-colab-handoff-v1/logrca-gnn0-kaggle-development.ipynb` (đã kiểm tra cú pháp cell), cần đính kèm cùng ZIP như Kaggle Dataset và bật GPU. Cả notebook Kaggle và Colab đều chưa thực thi; browser helper vẫn là blocker xác thực tương tác.

## GNN3 action supervision audit — 2026-12-01

- Tạo package dẫn xuất `data/processed/gnn3-action-supervision-v1/` bằng script tái lập `scripts/build_gnn3_action_supervision_v1.py`. Manifest SHA-256: `0b5f54711d4502cb5f5978eee4ac8695b37ff7062568c60cea7e259a2518835a`; toàn bộ 7 output và 10 input checksum đều khớp.
- Đối chiếu 17 nhóm có sẵn trong split GNN3 weak, 68 candidate rows và 17 source metric checksums. Giữ 25 weak recommendations: 15 `investigate_further`, 10 `mitigate_resource_contention` có điều kiện. 34 candidate null-grade vẫn là unknown, không phải negative. Abstain 5 `repair_network` do thiếu trace/peer/flow evidence và 4 nhãn từ hai pilot do target entity chưa map chính xác.
- Bảo toàn riêng 17 seed annotations. `verified-action-labels.parquet` rỗng đúng schema: 0 executed, 0 attempted và 0 verified outcomes. Không thêm hành động hoặc recovery giả.
- Pass B là self-consistency/evidence audit, không phải annotator độc lập. 15 group có target chính xác đều thuộc source Validation; hai development-holdout group không có exact target. Weak fit chỉ có một application family. Vì vậy GNN3 training mới **BLOCKED**, không chạy optimizer; kết quả weak-v2 lịch sử không được promote thành verified labels.
- Không mở Test, không sửa raw evidence, split, labels hoặc checkpoint lịch sử. Chi tiết quality và lineage ở `docs/gnn3-weak-supervision.md` và package coverage report.

## Cập nhật hướng nghiên cứu so sánh phương pháp — 2026-12-01

- Hướng phương pháp hiện hành: train riêng bốn GNN trước, giữ task-specific softmax heads và lưu pre-softmax logits; sau đó so sánh baseline độc lập với ba cách tổng hợp cùng bốn nhánh: weighted logits (chỉ khi mappings tương thích), joint fine-tuning với weighted total loss, và concatenate logits → Dense → bốn heads. Không cộng logits khác mapping.
- Hướng tuần tự cũ được quy thành một `Sequential baseline` comparator trong benchmark mới; các cấu hình/run cũ được giữ nguyên như evidence lịch sử theo protocol nguồn, không tính mỗi biến thể thành phương pháp mới.
- Sơ đồ 18 logits là ví dụ, không phải dimension LogRCA. `L_total` chỉ gộp task losses khi target/provenance và row/group/time alignment hợp lệ. CrossEntropy dùng raw logits; giữ softmax mỗi GNN làm baseline, fusion lấy pre-softmax logits và head cuối có softmax riêng.
- Layer/representation fusion được xem sau benchmark độc lập; CNN chỉ là ablation nếu thứ tự vector có cấu trúc lân cận được chứng minh.
- Trọng tâm nghiên cứu được diễn đạt là so sánh có kiểm soát các phương pháp GNN0–GNN3 và phương pháp kết hợp; mở rộng dữ liệu là điều kiện hỗ trợ đánh giá, không phải kết quả thay thế.
- GNN0 có ba nhánh cần đối chiếu: feature-only MLP, GATv2, và kết hợp biểu diễn MLP–GATv2 (dense/gated). Mã dense/gated hiện thuộc hợp đồng Frozen‑71; Unified V3 chỉ có MLP/GATv2 và chưa có combined run trên cùng cohort.
- Frozen‑71 có artifact so sánh Validation trong `results/gnn0-optimization-v1/`; các kết quả development/history không phải Test và không chứng minh generalization. Log Kaggle V3 do người dùng cung cấp chưa có ZIP/checkpoint/run manifest trong repo để xác minh độc lập.
- GNN1/GNN2 có các so sánh pilot theo các protocol riêng trong `docs/logrca-v21-results.md`, `docs/logrca-v22-results.md` và `docs/logrca-v23-results.md`; không gộp hay xếp hạng chéo cohort. GNN3 hiện không có action/outcome Train/Validation eligible samples.
- Chỉ kết luận phương pháp tốt hơn khi task, cohort, split/group, feature, nhãn, ngân sách, seed và cách chọn checkpoint tương thích. Không chạy training, không đổi split/gate/checkpoint, không mở Test trong lần cập nhật tài liệu này.

### Bổ sung hợp đồng so sánh GNN0 — 2026-12-01

- Ba hướng cơ sở: MLP đơn, GATv2 đơn, MLP–GATv2 kết hợp. Kết hợp có hai loại khác nhau: embedding fusion (nhánh MLP và GATv2 song song, hợp nhất hidden representations) và logit fusion (hai logits 66 chiều → vector 132 → fusion head → 66 logits).
- Dense/gated embedding fusion có code theo Frozen‑71; chưa có run matched Unified V3. Logit fusion 132→66 là phương án thiết kế, chưa xác minh implementation/run hiện hành. OOF Train bắt buộc nếu fit head từ predictions của các model train riêng; joint end-to-end phải được ghi thành protocol riêng.
- Output width 66 là mục tiêu mapping, không chứng minh 66 lớp hiện trainable: V3 hiện chọn Service/Task/Host; 26 lớp có feature support ở cả split và 18 có numeric values ở cả hai. Lớp thiếu support phải được báo chưa trainable/evaluable, không loại âm thầm.
- Không chạy train hay mở Test trong lần cập nhật này.
