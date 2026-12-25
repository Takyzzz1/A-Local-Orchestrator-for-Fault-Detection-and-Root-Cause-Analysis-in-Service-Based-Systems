# Results

![Reported P1 Hit@1](images/results_hit1.png)

## Development evaluation

The table reports P1 root-ranking Hit@1 from the frozen development summary. These are cross-validation results, not external-system performance.

| RCAEval axis | P1 Hit@1 | Comparison |
|---|---:|---|
| Held-out fault type (11 folds) | 0.8607 | RF full 0.8316; max-z 0.9654 is the impact task and is not a like-for-like root-ranking baseline |
| Held-out system (3 folds) | 0.8814 | RF full 0.8676 |

Source: `experiments/logrca-fusion-dense-20261209/STEP3_SUMMARY.md`, rows `rcaeval/root/fault_type` and `rcaeval/root/system`. The source also reports three-seed comparisons and paired intervals.

## External evaluation

| Dataset / method | n | Hit@1 | Hit@3 | MRR |
|---|---:|---:|---:|---:|
| GAIA MicroSS, P1 | 963 | 19.63% | 48.81% | not reported here |
| GAIA MicroSS, max_z | 963 | 13.91% | not reported here | not reported here |
| Hotel v4.1, P1 | 7 valid | 3/7 (0.429) | 6/7 (0.857) | 0.671 |
| Hotel v4.1, max_z | 7 valid | 2/7 (0.286) | 6/7 (0.857) | 0.556 |

Hotel v4.1 is descriptive, n = 7. P1 95% percentile case-bootstrap intervals are Hit@1 [0.143, 0.714], Hit@3 [0.571, 1.000], MRR [0.443, 0.857]. max_z intervals are [0.000, 0.571], [0.571, 1.000], and [0.326, 0.786], respectively. See the [aggregate result](../results/hotel-v4.1/RESULTS_hotel_v4_1_freeze_v1.md) and its [machine-readable summary](../results/hotel-v4.1/RESULTS_hotel_v4_1_freeze_v1.json). Case-level labels are not distributed.

## N1–N6 collection pilot

The Compose pilot ran 12 slots: 8 gate-valid, 3 gate-invalid, and 1 fail-stop. It is descriptive. For the six valid non-sham cases, P1 Hit@1 was 5/6 and Hit@3 was 6/6. Existing snapshot `max_z` values yielded 4/6 and 6/6 after post-hoc rank extraction. These small counts are not general performance estimates.

The external aggregate summary records GAIA `max_z` Hit@1 as 13.91%. It does not report max_z Hit@3, so that value is left unreported.

| Check | Status |
|---|---|
| N1 | FAIL |
| N2 | PARTIAL |
| N3 | PARTIAL: unknown-onset online replay not evaluated |
| N4 | PASS |
| N5 | PARTIAL |
| N6 | PASS |

See the [pilot report](../collection/pilot-n1n6/PILOT_REPORT_N1_N6.md), [summary](../collection/pilot-n1n6/PILOT_SUMMARY.json), and [public archive hash inventory](../collection/pilot-n1n6/ARCHIVE_SHA256.txt). Raw pilot telemetry, archives, and labels are not distributed.

External scores are substantially lower than development scores. Interpret Hotel and pilot results as small-sample descriptions, not evidence of generalization.

## Latency

The saved A7 profile records warm median latency of 87.7 ms for P1 and 198.3 ms for Dense on the measured machine, with checkpoint loading as the largest profiled component. See `bench/a7_profile.txt` and `bench/a7_profile.py`; timing depends on hardware and the warm-call condition.
