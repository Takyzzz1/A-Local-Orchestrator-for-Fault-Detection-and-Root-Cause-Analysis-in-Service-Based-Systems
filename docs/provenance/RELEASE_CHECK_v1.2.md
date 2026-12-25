# Release check: v1.2.0

Base: `01c23a287a1dbaa8fc42e0614450ac7ae2f8edee` (`origin/main` at check time).

| Check | Result |
|---|---|
| Frozen files | 17/17 hashes verified with `python scripts/verify_freeze.py` |
| Product tests | 31 passed; 4 sealed-bundle tests deselected |
| Collection kit tests | 16 passed; 1 skipped because the optional `age` CLI integration is unavailable locally |
| Ruff | Passed with the CI command |
| Relative Markdown links in changed/new Markdown | 23 files checked; no broken relative links |
| Secret-pattern scan of changed/new files | No private-key or credential-assignment hits |
| Prohibited material and path scan of changed/new files | No hits |
| File size and extension check | No changed/new file over 5 MiB; no ZIP, AGE, key, or `.env` file |
| Hotel aggregate sidecars | JSON and Markdown SHA-256 sidecars match; case-level records are excluded |
| Pilot data | Only report, non-label aggregate summary, and hash inventory are included; raw archives and labels are excluded |

The kit changes for age bootstrap and target-namespace netem verification have not been verified on a real campaign. Unknown-onset online replay has no result. The kit suite's skipped test requires an installed `age` executable; mocked fail-fast coverage passed.
