# Decisions

1. Keep the legacy project untouched while the new sibling project is built and validated.
2. Transfer only the official ontology, stable class mapping, RCAEval RE1-SS development source inputs and the already verified development split artifact; do not copy source code, checkpoints or automation.
3. Treat each RCAEval metric subject as a capture-scoped source record, not an independently resolved runtime entity.
4. Assign `Service` only from the pinned README's metric-column naming contract. Keep labels out of model features.
5. Do not infer relations, action labels, recovery outcomes, or unsupported ontology classes.
6. Preserve train/validation groups, keep Test unopened, and make dataset generation local-only.
7. Keep RCAEval root-cause and fault-type labels marked weak/unverified; distinguish injection phase from normal/faulty labels.
8. After matching every copied RCAEval raw file by SHA-256, delete only the legacy RCAEval raw directory as explicitly approved. Leave its historical manifest unchanged and mark it non-runnable; do not delete the workspace root or other archive content.
9. Treat KubeObjects as a declarative Kubernetes-manifest source, not runtime inventory. Map only explicit reviewed `kind` values; keep labels in `labels.parquet`, do not use `kind` or raw YAML as model features, and keep source-record identity distinct from runtime identity.
10. Use KubeObjects `hash_author_repo` as the split group and remove exact duplicate manifest contents before splitting. Do not treat the source's `metadata_namespace="default"` fallback as observed namespace evidence.
11. Record KubeObjects dataset-level CC BY 4.0 attribution and the missing per-row author/license provenance. Do not claim the source alone covers the 100-class ontology; its bundle reports unsupported classes as zero rather than fabricating examples.
12. Preserve the first KubeObjects bundle as an immutable 23-class artifact. Write the expanded mapping to a separate bundle rather than overwriting the earlier data or manifest.
13. Add KubeObjects mappings only for reviewed resource kinds with matching class semantics. Keep labels in supervision and exclude `kind` from model features. Leave ambiguous kinds such as Tekton `Task`, Flux `Alert`, OLM `Subscription` and Azure storage `Container` unmapped.
14. Map Google Cluster Data `machine_id` to a trace-scoped `Host` only. Keep relative trace timestamps out of wall-clock observation fields; do not infer cross-dataset identity, physical/virtual status or LogRCA `Task` labels.
15. Treat Google’s machine-ID holdout within one Borg cell as within-cell evaluation, not independent-cell generalization. Keep source bundles separate until identity and split semantics can be reconciled without unsupported joins.
16. Historical baseline before local captures: 38 distinct class names across the three public-source bundles. The later namespaced storage union is governed by decision 18; neither count implies independent runtime coverage or complete 100-class support.
17. Re-ingest only the 58 allowlisted first-party controlled local capture groups. Keep each entity capture-scoped unless source evidence resolves a stable identity; do not copy credentials, host/volume inventories, query logs or module inventories into the dataset.
18. Allow a unified storage bundle only as a deterministic, source-namespaced union. Preserve each source's split assignment and provenance, and retain relations only within their originating bundle; this does not establish cross-source identity or equivalent split semantics.
19. The current union has labels for 64 of 100 ontology classes. Keep the 36 unsupported classes at zero in coverage; do not synthesize examples or treat deterministic coverage counts as model evaluation.
20. Preserve `unified-v1` and build the Google task-events expansion as `unified-v2`. Task identity is `(job_id, task_index)`; all tasks from a job use one split. Task lifecycle events do not establish incident, root-cause, or recovery labels.
21. GNN0 tensorization uses numeric feature fields selected by Train frequency, excludes Test rows and identity/supervision/provenance fields, keeps explicit observation masks and state counts, and excludes `scheduled_on` as a potential Task/Host shortcut.
22. The current tensor artifact has zero usable graph edges after shortcut exclusion. Do not call it graph-model training-ready; acquire or validate non-shortcut evidence-backed relations before GAT training.
23. The task bundle's existing `job_groups_by_split` metric is a known historical mislabel for task-record counts. Recompute distinct groups from split tables; do not use that metric as evidence of group count or rewrite immutable source artifacts without producing a new version.
24. Tensorization is data preparation only. No model was trained, no checkpoint was created, and no Test rows were exposed to training or tuning.
25. Preserve the original Google task bundle and emit interval-aware relations only in `google-clusterdata-2011-2-host-tasks-v2`. Count distinct `job_group_id` values per split. A placement starts at SCHEDULE, ends at the next terminal/reschedule event when observed, and otherwise has null `valid_to`; null is not evidence that placement continues. Keep split-crossing relations excluded and retain source event evidence.
26. Treat `gnn0-development-v1` as a diagnostic only: its perfect two-class Validation result is explained by class/source-specific field-availability signatures (Task lifecycle/resource fields versus Host capacity attributes). Do not use its checkpoints downstream or claim generalization; require source/feature-signature ablations and broader multi-source support.
27. Select development classes by independent Train/Validation group support as well as entity count. Exclude Service from the current MLP run (18 Train and 4 Validation groups) despite 1,277/300 feature-backed entities; do not lower support floors to make it eligible.
28. Keep the new GNN0 tensor V3 bundle separate from V1/V2 and use `unified-v3` only as its declared source. Arrow predicates constrain rows materialized into the Python pipeline, but do not by themselves prove that Test data pages in a shared Parquet row group were not physically read. Do not build from merged split files until Train/Validation are physically isolated or row-group isolation is verified. Record filtered projection hashes as development-content checksums; do not claim they provide full-source-file integrity.
29. Training from an existing GNN0 development tensor bundle must verify its tensor output hashes and declared Train/Validation row counts without reopening source parquet that may share row groups with Test. Record that source checksums were not revalidated; keep full source verification as a separate operation. The resulting MLP run is diagnostic only and cannot satisfy full-class or end-to-end acceptance.
30. Treat perfect two-class Task/Host Validation metrics as a feature-source signature warning: in the verified V2 tensor outputs, 62 of 64 selected fields occur only for Task while Host has two capacity fields. Do not promote its checkpoints or use the score as evidence of generalization.
31. Keep the feature-signature audit v2 as a separate immutable result bound to the tensor output hashes and the GNN0 run manifest. Its Train-derived rule classifies all 37,143 selected-cohort Validation rows, confirming shortcut risk; it is diagnostic evidence only and does not change model eligibility or scorecard status.
32. User authorization on 2026-12-02 supersedes the earlier "Test unopened" constraint for the current dataset-expansion work: Test may be included in source bundles and structural coverage verification. It remains excluded from training, feature/threshold/model selection, and performance claims; GNN0 tensorization and training use Train/Validation only. This authorization does not convert Test into development data.
33. Preserve KubeObjects V3 and Unified/Tensor V4 as immutable. KubeObjects V4 may summarize ConfigMap `data`/`binaryData` by structural container/scalar-type counts only; never emit ConfigMap keys or scalar contents. Unified V5 and Tensor V5 reference the new bundle without changing labels or splits. On V5, only 19 of 66 labeled classes pass existing entity/group floors, so the data change does not justify lowering eligibility thresholds or an acceptance claim.
34. After the V5 GATv2/MLP comparator finished with verified output hashes, remove superseded GNN0 run/checkpoint/audit directories, Tensor V4, and the empty graph-v1 directory. Preserve raw/upstream data, V5 artifacts, graph-v4 evidence, and the 66-class coverage audit. The cleanup is partial: `gnn-pilot-10pct`, Tensor V2, Frozen-71 V2, and multiclass V1/V2 remain because current tests/scripts depend on them; none is input to V5. Do not claim all old processed bundles were removed. The comparator has zero Test rows and self-loop-only adjacency, so it supports neither acceptance nor a message-passing claim.
35. After the user explicitly approved retiring dependent consumers, remove `gnn-pilot-10pct`, `gnn0-dev-tensors-v2`, `gnn0-frozen71-v2`, and `gnn0-multiclass-v1/v2`. Keep the 66-class coverage CSV but treat it as historical and non-reproducible from deleted inputs. Make the active GNN0 CLI/trainer, graph-preparation default, and feature-signature audit use V5; remove tests that require retired data and use synthetic inputs for remaining algorithm contracts. Retire rather than migrate the GNN2 reconciliation builder because V5 source-versioned entity IDs differ from V2/V3 and substitution would invalidate exact mappings; preserve its existing result as historical. Keep raw/upstream bundles, V5 data/results and graph-v4 evidence unchanged. This supersedes decision 34's partial-cleanup status; the V5 comparator still does not establish acceptance or message-passing benefit.
36. Build KubeObjects V5, Unified V6 and GNN0 Tensor V6 as new immutable source-derived structural-feature bundles; preserve all labels and group splits, exclude identity/status/scalar contents, and keep ConfigMap data shape-only. Apply feature extraction across Train/Validation/Test in Unified, but keep Test outside tensorization, training, and model selection. Do not copy or synthesize records across splits. Current evidence: 66 labeled classes overall, 34 with Test labels and 32 with feature-backed Test rows; only 40 classes have at least three source groups overall. V6 MLP uses 23 classes under existing entity/group floors and is development-only; no 66-class acceptance claim.

37. Keep split v2 as an immutable child of the 26-class DKG sandbox cohort. Atomize normalized group keys and keep historical splits unchanged. Carved Test is a single locked evaluation on previously audited examples.
38. Stop fresh collection when the local sandbox fails the collection gate. Freeze the original 1,400 histories and record zero new histories and zero fresh Test examples.
39. Separate exact source-kind and API-path resolution from the learned GNN0. Abstain on ambiguous Pod paths or conflicting rules; use a calibrated fallback with its own abstention threshold.
40. Retain the blinded model-review pilot as an evidence diagnostic. Keep reviewer verdicts immutable after unblinding and keep human adjudication at zero.
41. Report each target separately. Cross-task weighted-logit addition is not applicable; supervised GNN3 and the end-to-end 88% claim remain out of estimator scope. Preserve P0, Sequential and P3 comparisons on matched proxy cases.

42. Freeze the v2 training cohort and checkpoints. New bundles feed Validation-new or Test-fresh only. Never open Test-carved again.
43. Check C: before every bundle and stop below 6 GB, preserving validated bundles. The prior v3 collection remains a separate immutable record.
44. Use Train-OOF cutoff selection only for the development hybrid audit. Fresh checkpoint evaluation retains the original v2 threshold 0.35.
45. Keep the 26-class V8 shortcut audit, conditional root priors and blind rubric study separate from DKG checkpoint evaluation.
46. Keep separate metrics for model, resolver, hybrid, anomaly and root-ranking tasks; new runs are development proxy from the same generator.

47. Preserve the complete pre-independence report and make nested key and family CV the primary estimate for the 26-class DKG cohort.
48. Keep the GNN2 independent P0 ranker free of GNN1 or GNN0 predictions. Report Sequential and fused methods separately.
49. Calibrate temperature and operating thresholds on nested Train-origin OOF. The independent-v1 protocol authorizes one pass per historical Test after configuration lock. This exception to decision 42 is restricted to independent-v1. Label both scores second-look reference only.

50. Keep both historical Test inputs closed during the independent audit. Withdraw invalid historical CIs when per-row predictions were not retained.
51. Keep the held family outside calibration and model fit. Track presence-only and structure probes separately.
52. Seal fresh-2 by source bundle and normalized key. Score once after model selection closes.

53. Require a positive paired family-held effect and matched shuffle loss for GNN0 typed-edge or predicted-neighbor features. Keep class-identifying relation types diagnostic.
54. Derive neighbor classes from fold-local out-of-fold predictions and keep all Test inputs closed.
55. Relation study gate result: V3.
56. Retain the existing hybrid. V3 passes the development feature gate but lowers family-held hybrid accuracy under fold-local calibration.


## Quyết định báo cáo COHORT-26

Báo cáo GNN-P theo kết quả LOFO và đối chứng xáo/bỏ cạnh. Trong ứng dụng chỉ mô tả baseline đồ thị; giữ GNN3 hành động BLOCKED. Các fold GNN0 chưa đủ CI ghép cặp không xuất hiện trong bảng công bố. [Kiểm chứng bài báo](docs/paper/VERIFICATION.json).

## Quyết định sau B10.1 · GNN0 sáu lớp

Trong báo cáo, Certificate, Application, Task, Job, Container và CronJob áp dụng **resolver-only/abstain**. Chỉ dùng kiểu thực thể khi resolver xác nhận từ bằng chứng quan sát đáng tin cậy. Nếu thiếu bằng chứng, trả `abstain`. Đây là hạn chế đã biết của hợp đồng đầu vào COHORT-26.

B9–B12 dừng sau phần kiểm kê B10.1. Điều kiện để xem xét chạy lại là hợp đồng đầu vào khai báo ngữ cảnh có cấu trúc và nguồn quan sát hợp lệ. Giữ nguyên [audit ngữ cảnh sáu lớp](runs/gnn0-26-improve/six-class-context-audit.csv).

## Duyệt kết quả B2 để đưa vào bản thảo

Trên vùng phát triển COHORT-26, thêm bậc vào, bậc ra và số láng giềng nâng macro-F1 LOFO từ 0,147 lên 0,278. Chênh lệch +0,1307 có CI 95% ghép cặp theo key [0,1108; 0,1539] và theo họ [0,0884; 0,2152]. Xáo chung ba cột làm mất 56,2% mức tăng. Các phép xáo riêng cho hiệu ứng trái chiều. Phần tăng phụ thuộc vào cấu trúc cạnh của đồ thị do bộ sinh sandbox tạo ra và chưa được kiểm chứng trên JSON thật.

Macro-F1 tuyệt đối còn thấp và thiếu đồng đều. Worst-family bằng 0,0000 ở GNN0-I, B2 và B3. Chín trong 20 lớp còn lại có F1 bằng 0 ở B2, gồm Deployment, HorizontalPodAutoscaler, PersistentVolume, PersistentVolumeClaim, Pod, Role, RoleBinding, StorageClass và Volume.

Giữ resolver-only/abstain cho sáu lớp đã nêu. Certificate, Application và Task mỗi lớp có 57 lịch sử, tập trung trong hai họ với 45 và 12 lịch sử. Job, Container và CronJob mỗi lớp có 26 lịch sử trong một họ. Giữ các F1 trần của nhóm này trong kiểm toán nội bộ. B3 chỉ được nêu như thăm dò chưa kết luận và không dùng làm cấu hình đề xuất. Đối chiếu checkpoint nêu 23 fold chạy tiếp khớp hash, MLP cũ chạm ngưỡng đĩa và năm fold B1_shuffle cũ thiếu log cùng thời điểm.

Gửi kết quả B4–B8 để duyệt trước khi cập nhật và xuất lại bản thảo. [Kiểm tra B2/B3](runs/gnn0-26-improve/B2-B3-followup.json) · [Audit checkpoint](runs/gnn0-26-improve/B1-resume-audit.csv).


## Đối chứng B8, hybrid LOFO và GNN-P v2

Áp dụng cùng cổng ghép cặp, mất ít nhất một nửa mức tăng khi xáo và không giảm worst-family. B8 chưa qua cổng. Giữ B3 ở phần thăm dò, giữ giới hạn topology sandbox của B2 và resolver-only/abstain cho sáu lớp.

Hybrid B2 chưa đủ điều kiện thay thế hybrid lịch sử với CI chênh theo key [-0.1751, -0.0879]. Bản vận hành giữ logic hiện hành. GNN-P v2 dùng nhãn đo được và đối chứng onset giữ bậc. UI tiếp tục dùng baseline BFS/khuếch tán. [Số và nguồn](docs/FINAL_RESULTS_2026-12-04.md).
