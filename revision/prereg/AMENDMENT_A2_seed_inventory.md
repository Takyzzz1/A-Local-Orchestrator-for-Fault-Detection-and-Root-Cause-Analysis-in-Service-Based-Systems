# A2 operational amendment: seed inventory and feasibility

Read-only inventory at 2026-12-23 found seed 1305 in several `gatv2-rw-fusion` output filenames and freeze artifacts, but did not locate a complete authoritative seed manifest for every T1/T2/TP, P0-P3, RF/MLP/GATv2/max_z comparison. Existing log fragments mention three-seed experiments, not a single verified seed set/fold map for all requested tables. Therefore no additional seed run is authorized by this amendment until that inventory is resolved.

Candidate input roots: original repo `C:\Users\12050\OneDrive\Desktop\LogRCA\data\processed\downstream-research-v1` (10 files, manifest SHA-256 `51ab46e19c4419a6bdec8eb098aaeecbf6f4755b8f45638c0b307d0917827dc5`) and expected `data\processed\gnn0-frozen71-v2` (not found at that path). The observed directory cannot be assumed sufficient for every table. The relevant FREEZE v1 checkpoints/config are fixed; do not alter them.

Bootstrap decision: paired resampling unit is the case, stratified within the fixed fold; for every draw sample cases with replacement within each fold and preserve pairing across methods. Use 10,000 replicates, seed 20261223, percentile 95% CI. The previous A2 prereg's unstratified wording is superseded for implementation by this amendment, committed before any A2 run.

Option A (retain three seeds): only if an authoritative manifest identifies the exact three seed outputs and common fold/case predictions; report mean±SD across those three and paired case-bootstrap CIs. No seed output set was confirmed complete in this audit.

Option B (extend to five): first resolve the two input roots and the complete seed/fold manifest; hash inputs and predictions; run exactly two additional seeds on the unchanged folds/config; score all five on the same cases; bootstrap paired cases within fold. Planning estimate: 2–6 CPU-hours depending on the existing training entry point and feature availability, plus verification; this is an engineering estimate, not a measured runtime. Principal risks are missing gnn0 tree, absent per-case predictions, and inability to reproduce identical folds. No A2 execution occurred.
