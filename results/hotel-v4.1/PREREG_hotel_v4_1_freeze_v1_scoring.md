# Pre-registration: Hotel v4.1 holdout scoring with FREEZE v1

**Status: PRE-DATA / label-blind.** Commit this protocol and its SHA-256 before renting the collection VM or starting any official case. It governs only the new, separate 25-case Hotel v4.1 cohort. It uses the same registered collection design, gates, label schema, and FREEZE model as v4; prior v4 cases are excluded and never pooled.

## Frozen artifacts and executable hashes

- FREEZE v1: `experiments/logrca-product-freeze-20261209/FREEZE.json`, SHA-256 `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`; its checked-in `FREEZE.sha256` must agree.
- Frozen root checkpoint: `GNN-root.joblib`, SHA-256 `e955a97826e6733eff8324b1660f68fec09d142f7c1fae4ce3ca61be67a18515`.
- FREEZE root P1 configuration is used unchanged: calibrated temperature `T=1.0193000470051272` and threshold `gamma*=0.17507578894547912`. No training, refitting, or threshold/temperature adjustment is permitted.
- Snapshot adapter SHA-256: `c4e4591b62d6fd0b11e14e95edaedd9cc1824c33ec3786b0a9260fd02f27f393` (`convert_hotel_snapshot.py`).
- Scoring script SHA-256: `eb7632acabab80e4d686781fce3eca61295feb2d3546921f01f13c3e5ac029ee` (`score_hotel_v4_1_freeze_v1.py`). The script checks its own hash, this protocol's sidecar, the adapter, FREEZE, both root/fault checkpoints, and inference runtime before either mode. Any mismatch stops scoring.
- Dry-run runtime: Python `3.13.6`, NumPy `2.2.6`, SciPy `1.18.1`, scikit-learn `1.6.1`, PyTorch `2.15.0+cpu`, joblib `1.6.0`. The sklearn version matches the checkpoint's serialized estimator version.
- Phase 1 label-free readiness dry-run artifact: snapshot SHA-256 `40be912a3630491f5ada923b2738f287f20b73c02252c117226c65e9ff1eb3d9`; dry-run report SHA-256 `4534656b1c1c6e8593e64e425f777e59bcdd072b8b0fe952757a09747c4cbcbf`. It ranked all 22 candidates for P1, max_z, and random, with 7 pre-cutoff edges and no empty-frame error; labels were not opened.
- Inference runtime SHA-256 locks:
  - `src/logrca/prompt_d.py`: `bf4bd5b5d8e9edf9bdcb2ae1c674a5d776219b4dc2c3e5a49705a5df3a94b8d6`
  - `src/logrca/workbench_telemetry.py`: `6f52546fd71fc9107d32ec3f2589629764ceaf324ebfb1de644395119a893fd3`
  - `scripts/run_prompt_c.py`: `61ff73bbf30fe60f3967934b83e6b6fe738a82968525f1c0dc09b9f5ec0259cb`
  - `scripts/refit_prompt_d_dense.py`: `33f59b2909beaea10752eccac764d5e824b96777ed2cc8335e75e6f6f34b58b9`
  - `scripts/gnn_app_telemetry.py`: `483ee274e7048498ea461c47ff623fb74baa79f38d314fb31a41af026953d5d1`
  - `scripts/prepare_rcaeval_phase1.py`: `3e3ec5181131440d044c072f04e89d9c6c3a8313cefc138edd8d60be125caab2`
  - `scripts/run_rcaeval_phase_a_followup.py`: `ab7a553bbcd6373b0b8aac4623da92e64d21ba49876dc7fa03e6f5a3577d48c4`
  - `scripts/run_rcaeval_nested_dev.py`: `e1967d4e3d35d3115e24529d612b4248f67e3d7a6e9f656da49f0efc07a72b6d`
- GAIA comparison source is read-only `runs/external-eval-v1/RESULTS_TEST_B.json`, SHA-256 `f616e96d05f6425a0348e98c70cd4a6bbaa86afafb32e512dda3c3c365d9606`. Do not rerun or modify GAIA.

## Label-blind snapshot and prediction protocol

1. Use only each case's `meta.json`, `metrics.csv`, and `traces.csv`; the prediction process must not open the label directory or inspect label hashes/content. Prediction JSON records `labels_opened=false`.
2. Candidate set is every service entity with mapped metric telemetry in that case snapshot, sorted by the frozen snapshot builder. This is service-level evaluation; do not remove infrastructure/service candidates based on label knowledge. The label target must be present in the candidate set for a model-scored case, otherwise stop and report a protocol/data-contract error.
3. The cutoff `t_c` is the registered `fault_start_time`. Build the FREEZE snapshot with contiguous 30-second metric frames. A dependency edge is included only when both the parent and child span end strictly before `t_c`. No label is used to build, filter, or rank candidates.
4. P1 is the frozen FREEZE v1 root pipeline and its complete descending probability ranking, with stable entity-ID tie breaking. `gamma*` is used only to report answer coverage and accuracy when answered; it does not alter ranking metrics. An answer requires confidence at least `gamma*` and a unique top logit.
5. `early max_z` ranks the same snapshot candidates by the FREEZE snapshot's `max_z`, descending, with stable entity-ID tie breaking.
6. Random comparator: for each case use 10,000 independent uniform random candidate permutations, from NumPy `default_rng` seeded by the first 8 hex digits of SHA-256(`hotel-v4.1-case-NN|1305`). The case score is the mean Hit@1, Hit@3, full reciprocal rank, and reciprocal rank truncated at 5 over those permutations. The adapter's one seeded random ordering is retained as an audit field and is not substituted for this registered Monte Carlo comparator.
7. Generate and hash a label-free prediction file and per-case snapshot files before Phase 5. At Phase 5, first verify this protocol sidecar, scorer self-hash, adapter/runtime/FREEZE locks, prediction sidecar, prediction schema, and snapshot/input hashes. Only then verify recorded label-file SHA-256 values and read labels. Never score if any lock fails.

## Endpoints and analysis

- Main metrics, across valid official cases: Hit@1, Hit@3, and full MRR for P1, early max_z, and random. Report 95% percentile confidence intervals from 10,000 case-level bootstrap resamples with NumPy `default_rng(1305)`; the resampling unit is the case.
- Paired bootstrap differences P1 minus max_z and P1 minus random for Hit@1, Hit@3, and full MRR, using the same sampled case indices for both methods.
- Secondary comparability endpoint: MRR@5. Report FREEZE `gamma*` answer coverage and accuracy conditional on answering for P1. Also report those coverage/accuracy values by fault type descriptively, without inferential claims.
- Report P1 service-level results alongside the existing GAIA service-level secondary table. Keep GAIA's primary instance-level results distinct; explicitly state that its unit differs. n=25 has wide intervals and is supplementary evidence.
- Exclude cases marked invalid by the registered v4.1 QC/reset/effect rules and report their count. Do not replace them. A valid collection case whose telemetry cannot form a model snapshot remains in the valid-case denominator and receives zero ranking credit for all ranking metrics; report the count separately. If no valid cases remain, stop without estimates.
- Report the registered case count (25), valid, invalid, and not-run counts; valid cases with scored snapshots; per-fault descriptive results; all lock hashes; and a `Deviations` section. Do not run alternate scorer/model configurations after labels are opened.

## Holdout boundary

Hotel v4.1 labels remain sealed through collection and label-free prediction generation. No holdout-derived result may be used for training or tuning. Open labels only once, in Phase 5, after all registered hash checks pass. Write `RESULTS_hotel_v4_1_freeze_v1.md` plus its machine-readable result. Commit the final report and machine-readable result without changing this protocol or rerunning with another configuration.
