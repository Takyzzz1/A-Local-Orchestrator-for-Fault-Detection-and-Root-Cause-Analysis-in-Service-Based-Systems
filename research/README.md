# Research scripts

The scripts in `research/scripts/` support development experiments and historical analyses. They are not required to install or run the LogRCA Workbench. Paths below retain their previous subdirectory layout so related experiment resources remain grouped.

- **Audits and analysis:** `audit_*` and `analyze_*` inspect datasets, graph structure, telemetry coverage, and saved evaluation artifacts.
- **Data preparation:** `build_*`, `collect_*`, `convert_*`, `export_*`, `prepare_*`, and `package_*` prepare development inputs and fixtures.
- **Training and model fitting:** `train_*`, `fit_*`, and `refit_*` train or refit research models and checkpoints.
- **Calibration:** `calibrate_*` and threshold utilities estimate or inspect operating points for development experiments.
- **Evaluation and reporting:** `evaluate_*`, `run_*`, `score_*`, `report_*`, and `summarize_*` run or summarize research evaluations.
- **Figures:** scripts under `research/scripts/figures/` create figures and visual summaries.

Frozen or product-referenced scripts remain in `scripts/` at their original paths. The `FREEZE.json` verification command remains `python scripts/verify_freeze.py`.

Some research scripts import neighboring research modules. Add `research/scripts/` to `PYTHONPATH` when running them, for example `PYTHONPATH=research/scripts:src:scripts python research/scripts/<script>.py` on Linux/macOS or `$env:PYTHONPATH = 'research/scripts;src;scripts'` in PowerShell.
