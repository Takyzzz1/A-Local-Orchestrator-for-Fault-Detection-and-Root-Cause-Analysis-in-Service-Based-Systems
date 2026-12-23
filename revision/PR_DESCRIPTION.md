# Pull request description (draft)

## Summary
- Council response drafts A1–A9, thesis patch text, and a 10-row response table are in `revision/`.
- Added a generic collection kit prototype with six passing contract tests. Its telemetry exporter and system adapter are incomplete; it was not used for live collection.
- Restored permitted development modules, fixtures, and small manifests to release/submission with SHA-256 inventories. Protected sealed/holdout material was excluded.

## Validation
- Product suite: release 34/35 passed; submission 34/35 passed. The last A4 test requires development bundles under `results/logrca-t2-v2/sealed/`, intentionally not copied.
- Release research suite: 45 passed, 1 failed, 22 errors, 0 skipped; missing raw/cohort datasets and fixtures remain.
- Original repo status count remained 1567. No push, merge, new Hotel data, A2/A10 run, or Vast rental.
- Docker 28.5.2 is reachable, but only 6.21 GB memory is assigned versus the 16 GiB preflight. No kind workload was run.

## Remaining blockers
- The A4 sealed development bundles must be made available through an approved nonsealed fixture or reviewed access before the final test can pass.
- The generic exporter still needs a raw telemetry to FREEZE feature adapter and a safe dry-run on two systems.
- Hotel partial collection was not preregistered or run: implementation and machine/budget gates did not pass. No amendment or score is claimed.
- Apply thesis text to the source document, which is absent from this worktree, then review before pushing.
