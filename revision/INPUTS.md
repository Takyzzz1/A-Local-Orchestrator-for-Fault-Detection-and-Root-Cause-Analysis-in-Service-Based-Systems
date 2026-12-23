# Inputs inventory: development features and snapshots

A2/A10 analysis must read only the absolute paths in the original repo. Outputs belong in this worktree. No input data was copied.

## Processed input audit (repo root, read-only)
- `C:\Users\12050\OneDrive\Desktop\LogRCA\data\processed\downstream-research-v1`: exists; 10 files; 25,010,246 bytes. Manifest digest is SHA-256 `51ab46e19c4419a6bdec8eb098aaeecbf6f4755b8f45638c0b307d0917827dc5`, computed over sorted UTF-8 lines `<repo-relative-path> <lowercase-file-SHA256>\n`.
- `C:\Users\12050\OneDrive\Desktop\LogRCA\data\processed\gnn0-frozen71-v2`: absent; no case count, size or directory digest.
- The 10-file downstream tree contains tables, not the complete 735-case aligned temporal feature/case inputs. Case count is therefore not asserted from file count.

## Pipeline paths
`src/logrca/training/incident_research.py`, `frozen_incident.py`, `v2_cross.py` and `v22_joint.py` refer to `data/processed/downstream-research-v1`. `final_models.py` also expects `data/processed/gnn0-frozen71-v2` and loads `nodes.parquet`, `features.npz` and extra feature NPZ. `scripts/prepare_rcaeval_phase1.py` expects a registered `lofo-registration` and `parquet-*/validation.json`; each case resolves to `dataset=<RE*>/system=<...>/case_id=<...>` and reads `data.parquet` for RE1 or `metrics.parquet` for RE2/RE3. `FREEZE.json` declares 735 RCAEval development cases and records hashes for calibration/input artifacts, but not a usable root path for the raw case archive. `src/logrca/prompt_d.py` is an inference adapter over prompt-d fixtures, not the RCAEval training loader.

## Blocker
The requested complete inputs for A2/A10 are not confirmed. The gnn0 processed tree is absent at its referenced path, and the found downstream tree alone is insufficient to establish 735 aligned cases. Do not run A2/A10 until the source paths and expected manifest are resolved. A manifest-level digest cannot be compared with a FREEZE input digest unless their scope/format is the same; no matching tree digest is listed in FREEZE.
