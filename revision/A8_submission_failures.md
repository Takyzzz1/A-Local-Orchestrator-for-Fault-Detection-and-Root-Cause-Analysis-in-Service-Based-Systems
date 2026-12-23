# LogRCA-submission test failures

Commands were run one failed node at a time with `--tb=long -p no:cacheprovider`; raw output is in `revision/logs/`.

| Test node | Outcome / evidenced cause | Missing file or mismatch | Suggested fix (not applied) |
|---|---|---|---|
| `test_incident_catalog_labels_scope_and_tier` | Fails: API returns HTTP 503 | Server-side startup/fixture readiness reason was not included in response or traceback | Inspect app startup health/fixture loading and return the dependency failure in test diagnostics; restore required assets before asserting 200. |
| `test_a4_adapter_reproduces_dev_predictions_and_t3_saved_metrics` | Fails: missing saved ledger input | `runs/rebuild/phase4x/T2_V2_LEDGER.jsonl` | Restore the hash-verified run artefact or mark the test as an explicit missing-fixture skip. |
| `test_llm_a4_tools_share_adapter_outputs_and_evidence` | Fails: actual fault status `abstain`, expected `ok` or `degraded` | No missing asset identified; observed output/expected status mismatch | Update fixture or expectation only after checking the frozen threshold contract and recorded prediction; do not lower threshold to force pass. |
| `test_llm_a4_missing_probe_uses_shared_adapter_gate` | PASS when isolated | — | No change. |
| `test_default_demo_uses_held_out_result_and_edge_controls` | Fails before assertion: missing split manifest | `runs/rcaeval-v2/gnn12-phaseA/SPLITS.json` | Restore the registered split file and verify its hash, or skip with an explicit missing-data reason. |
| `test_selfcheck_matches_published_rounding` | Fails before recomputation: missing split manifest | `runs/rcaeval-v2/gnn12-phaseA/SPLITS.json` | Same as above; preserve published metric values and verify source hashes. |
| `test_sample_evidence_explains_missing_spans_and_logs` | Fails: response lacks `evidence_id` | Sample endpoint returns an error-shaped/partial response; exact server cause not exposed | Diagnose sample fixture and endpoint status first; only assert evidence fields on successful response. |

Seven nodes were requested based on an earlier 10-failure run. Isolated reruns show six failures and one pass; one prior failure was nondeterministic or depended on suite state. No source or submission file was edited.
