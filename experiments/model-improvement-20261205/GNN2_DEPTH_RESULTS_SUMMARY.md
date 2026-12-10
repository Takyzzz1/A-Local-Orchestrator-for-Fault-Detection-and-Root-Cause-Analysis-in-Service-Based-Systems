# GNN2 depth probe ? recorded development results

Source: `experiments/model-improvement-20261205/gnn2_depth_results_reviewed.json`. Extracted from stored results; no new experiment run.

- Scope: development only, 168 incidents; v4=108, v5=60; LOFO over 5 families.
- Depths: 2, 3, 4, 6; GATv2; 3 seeds (1305, 1306, 1307); 55 epochs.
- CI: family-cluster bootstrap, 10000 draws. Point values are pooled Hit@1; counts are point ? 168.

| Depth | Graph Hit@1 (hits/n) | Edge-free Hit@1 | Shuffled Hit@1 | Graph ? edge-free ? family-weighted [95% CI] | Graph ? shuffled ? family-weighted [95% CI] |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.928571 (156/168) | 0.000000 | 0.309524 | 0.920000 [0.760000, 1.000000] | 0.612222 [0.454444, 0.724444] |
| 3 | 0.928571 (156/168) | 0.000000 | 0.303571 | 0.920000 [0.760000, 1.000000] | 0.618889 [0.474444, 0.724444] |
| 4 | 0.946429 (159/168) | 0.000000 | 0.285714 | 0.940000 [0.820000, 1.000000] | 0.655556 [0.521111, 0.756667] |
| 6 | 0.922619 (155/168) | 0.000000 | 0.291667 | 0.913333 [0.740000, 1.000000] | 0.626667 [0.446667, 0.761111] |

## Depth contrasts against L2

| Contrast | ? family-weighted Hit@1 [paired 95% CI] |
|---|---:|
| L3 ? L2 | 0.000000 [0.000000, 0.000000] |
| L4 ? L2 | 0.020000 [0.000000, 0.060000] |
| L6 ? L2 | -0.006667 [-0.020000, 0.000000] |

## Requested subgroup rows and architecture detail

- Per-family Hit@1 at each depth is not present in the reviewed JSON. It lists family names and row counts but no per-family point predictions or scores; family-specific cells cannot be recovered from these pooled results.
- The v5 decoy family (`decoy-transient-witness`) is not among the five families recorded in this probe. No v5-decoy-specific Hit@1 or holdout row is available in this artifact; no subgroup estimate is inferred.
- Residual connections / jumping knowledge: the results JSON records `GATv2`, `scripts/train_a4.py::frame`, and layer counts, but does not record whether residual connections or jumping knowledge were used. This summary does not assert either way.
- Exploratory development only; development data informed A4 selection. These are not confirmatory holdout results.
