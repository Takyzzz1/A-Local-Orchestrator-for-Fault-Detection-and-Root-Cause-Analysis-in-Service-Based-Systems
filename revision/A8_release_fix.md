# A8 release/submission final audit

Backup: `C:\work\backup_release_submission_20261223-170552`; 739 files. MANIFEST SHA-256: `D3CC1F3914E86D12D4F2470E532451BB4EA2F9E5AAF5E8F61C8F6BB5191F06C0`.

## Product test suite (`src/logrca/tests`)

| Tree | Collected | Passed | Failed | Errors | Skipped |
|---|---:|---:|---:|---:|---:|
| LogRCA-release | 35 | 34 | 1 | 0 | 0 |
| LogRCA-submission | 35 | 34 | 1 | 0 | 0 |

The remaining product failure is `test_a4_adapter_reproduces_dev_predictions_and_t3_saved_metrics`. It tries to read development bundles from `results/logrca-t2-v2/sealed/`. Those files were deliberately removed from both clones because the directory is sealed; no label or sealed bundle was opened or committed. The test is left failing rather than copying sealed evaluation inputs or changing expected values. Full final logs: `revision/logs/release_final_clean.txt`, `revision/logs/submission_final_clean.txt`.

## Research suite (`tests/`, release)

Latest run: 68 collected, 45 passed, 1 failed, 22 errors, 0 skipped. The 22 errors are the RCAEval ingestion/phase1/temporal/RF and GNN0/nested-development tests whose test-time fixtures or raw data are absent. `test_cohort_26r.py` needs the separate 26R dataset (`entity-histories.jsonl`, 1,400 rows and label-review data); it was not copied because it is not a shipped public test fixture. The remaining failure in the earlier run was `/llm` UI assets; these were restored and the rerun is 45 passed, 1 failed, 22 errors. No test was skipped or had its expected value changed.

## Additions and commits

Allowed small development modules and fixtures were restored to the two clones and listed with SHA-256 in each `RELEASE_ADDITIONS.md`. Sealed data, holdout/opened files, and kubeconfigs were removed from both clones and omitted from the manifests. Release commits: `a64c80cb`, `c7fc12bf`, `c9d3ea95`, `9a13ea2f`. Submission is not a Git repository; additions are documented, and the pre-change backup remains available.

## Exact thesis wording for §4.9.3

“Bộ kiểm thử sản phẩm gồm 35 test; LogRCA-release và LogRCA-submission cùng đạt 34/35 test. Test A4 còn lại cần các bundle phát triển trong thư mục niêm phong `results/logrca-t2-v2/sealed/`, nên chưa thể xác nhận toàn bộ bộ test sản phẩm đạt.”

Do not claim 99 tests passed. The 99 count referred to a larger research test collection, which is now separately reported as 45 passed, 1 failed, 22 errors.
