# Hotel v4.1 ? FREEZE v1 aggregate results

- Cohort: 25 registered; 7 valid; 1 invalid; 17 not run.
- Interpretation: descriptive, n = 7; the cohort fail-stopped and no cases were replaced.
- Bootstrap: 10,000 case resamples, seed 1305; percentile 95% confidence intervals.
- FREEZE v1 SHA-256: `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`
- Scorer SHA-256: `0ab65f387c419d93e055f3947542a6eb5449b0d91b8671cb8184089ad687b5ab`
- Prediction file SHA-256: `2fa6768cde5c63ade6bfafb18b3c0b2da5ca3413a44aae7d81f502e538bec236`
- This public summary excludes case-level targets, fault labels, ranks, and onset values.

| Method | Hit@1 (95% CI) | Hit@3 (95% CI) | MRR (95% CI) |
|---|---:|---:|---:|
| p1 | 0.429 [0.143, 0.714] | 0.857 [0.571, 1.000] | 0.671 [0.443, 0.857] |
| max_z | 0.286 [0.000, 0.571] | 0.857 [0.571, 1.000] | 0.556 [0.326, 0.786] |
| random | 0.045 [0.045, 0.046] | 0.137 [0.135, 0.138] | 0.168 [0.168, 0.169] |

## Paired P1 differences (95% CI)

| Baseline | Hit@1 | Hit@3 | MRR |
|---|---:|---:|---:|
| max_z | 0.143 [0.000, 0.429] | 0.000 [0.000, 0.000] | 0.115 [0.020, 0.258] |
| random | 0.383 [0.097, 0.670] | 0.721 [0.435, 0.864] | 0.503 [0.274, 0.690] |

This aggregate is a small-sample description. It does not publish case-level labels or records.
