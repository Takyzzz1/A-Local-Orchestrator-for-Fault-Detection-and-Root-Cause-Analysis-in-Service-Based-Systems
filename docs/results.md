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

| Dataset | n | P1 Hit@1 | P1 Hit@3 | P1 MRR |
|---|---:|---:|---:|---:|
| GAIA MicroSS | 963 | 19.63% | 48.81% | not reported here |
| Hotel v4.1 | 7 valid | 3/7 | 6/7 | 0.671 |

Hotel is a small descriptive sample. External scores are substantially lower than development scores. Aggregate values are available in [`experiments/external-evaluation/results_summary.json`](../experiments/external-evaluation/results_summary.json), SHA-256 `629a1e915f04232c806f70d1bc3fb34978870a53ca53132ed03d5cd6b8293a8f`; no labels or raw records are distributed. Do not interpret these values as results from the experimental collection prototype.

## Latency

The saved A7 profile records warm median latency of 87.7 ms for P1 and 198.3 ms for Dense on the measured machine, with checkpoint loading as the largest profiled component. See `bench/a7_profile.txt` and `bench/a7_profile.py`; timing depends on hardware and the warm-call condition.
