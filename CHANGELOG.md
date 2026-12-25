# Changelog

## 1.2.1 — 2026-12-25

- Repaired damaged UTF-8 text, added a bilingual README, and added encoding validation to CI.
- Moved independent development scripts under `research/scripts/` while preserving runtime imports and frozen paths.
- Added a Workbench screenshot and social preview; updated package and citation metadata.
- Removed UTF-8 BOMs from editable text files. BOMs inside hash-pinned FREEZE v1 files remain unchanged.

## 1.2.0 — 2026-12-25

- Added the Compose N1–N6 collection kit, its preregistration/amendment record, a descriptive pilot report, aggregate summary, and public archive hashes. Pilot telemetry, archives, and labels are not included.
- Added the Hotel v4.1 FREEZE v1 aggregate summary with case-level target and fault fields removed.
- Added collection method and results documentation; clarified that the pilot is descriptive and N3 online detection was not evaluated.
- Added fail-early `age` checking, target-network-namespace qdisc verification, and retained injection diagnostics. These kit changes have **not been verified on a real campaign**.
- Added an explicit unimplemented interface for future unknown-onset replay. It produces no pilot result.

## 1.1.0

- Added external holdout summaries and a warm-call latency/resource benchmark.
- Added reproducibility and data-contract documentation.
- Added an experimental data-collection prototype.
- Clarified product test coverage and the sealed-bundle requirement.

## 1.0.0

- Published FREEZE v1 and the local Workbench.
