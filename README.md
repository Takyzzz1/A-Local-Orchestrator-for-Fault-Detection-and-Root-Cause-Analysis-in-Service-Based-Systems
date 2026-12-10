# A Local Orchestrator for Fault Detection and Root Cause Analysis in Service-Based Systems

**Research software prototype · reproducible evaluation · local-first application**

This repository accompanies a research study of evidence-based fault detection and root-cause analysis (RCA) in service-based systems. It combines a cutoff-aware data contract, an evidence-bearing Dynamic Knowledge Graph (DKG), separately evaluated graph-learning tools, and a deterministic Orchestrator that exposes abstention and compatibility states.

The project is a research prototype. Reported results are limited to the stated cohorts and evaluation splits. The application is not a production incident-response system.

## Run the Workbench

Use Python 3.11 in a virtual environment.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = 'src;scripts'
python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816
```

Open [Workbench](http://127.0.0.1:8816/v3/). Choose the new-data scope, upload [checkout-incident-full.json](demo/checkout-incident-full/checkout-incident-full.json), and select Analyze. The simulated case includes metrics, call relationships, spans and logs. See [the Vietnamese proposal](docs/thesis/De_an_thac_si_LogRCA_v6.pdf) and [the RCAEval download notes](data/README.md).

| Task | Method | Fault-type folds, accuracy / coverage | System folds, accuracy / coverage |
|---|---|---|---|
| T0 Service role | v2-rule | ? | 100% / 58.43% |
| T1 Detection | P1 | 79.78% / 99.83% | 85.88% / 100% |
| T2 Root ranking | P1 | 86.30% / 99.83% | 88.31% / 99.55% |
| TP Impact forecast | Early max_z | 77.90% / 100% | 79.93% / 86.73% |

Results are **development cross-validation**. T3 is exploratory local wording of existing evidence, and T4 is a read-only playbook requiring an operator's confirmation. The RCAEval case catalog does not provide an independent test set for this project. The [FREEZE v1 manifest](experiments/logrca-product-freeze-20261209/FREEZE.json) SHA-256 is `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`.

## Tests

The release candidate passed 99 tests. Small fixtures from the previously evaluated Corpus B sandbox are included for A4 regression tests.

```powershell
python -m pytest -q src tests
```

## Research questions

- **RQ1 — Entity and fault evidence:** How well do GNN0 entity typing and GNN1 fault detection transfer across held-out families?
- **RQ2 — Root cause:** Can GNN2 rank the verified root among eligible candidates from pre-cutoff evidence?
- **RQ3 — Impact and action:** What impact can GNN-P estimate, and what evidence would be required before action recommendations can be evaluated?

## Diagnostic pipeline

`JSON snapshot → Preprocessing (cutoff filter, data contract) → GNN0 + resolver → DKG (evidence-bearing edges) → GNN1 → GNN2 → GNN-P (baseline) → GNN3 (BLOCKED) → Advisor (human confirmation required)`

The Orchestrator encloses this chain and enforces tool contracts, compatibility checks, provenance, and output states. A missing or incompatible input can lead to `abstain`, `degraded`, or `missing_telemetry`; these states are explicit outputs, not successful diagnoses.

## Study design and findings

The paper separates two sandbox corpora and keeps the unit and denominator for each task explicit. Corpus A uses proxy or rule-derived labels; Corpus B contains injector-verified root labels and post-cutoff impact measurements. Development results informed model selection. The held-out Test splits were opened once for reference evaluation and were not used to choose the models.

The historical sandbox comparison used **P0 Independent**, **P2 Joint**, and **P3 Late Fusion**. P1 was outside that comparison and is part of the RCAEval workbench above.

The results are intentionally qualified:

- On v4 holdout, the trivial root rule also reaches Hit@1 **1.000**, so this cohort is a ceiling benchmark.
- On v5 holdout, root Hit@1 for P0, P2, and the cascade is **0.000**, below the conditional prior **0.333**; this is a negative result. The v5 holdout contains one family, so a cluster confidence interval is unavailable.
- v3 is degenerate for root ranking because it has one candidate. The 26R result is near chance (kind accuracy **0.000**, fault AUC **0.564**).
- GNN3 is the **action-recommendation stage, BLOCKED** because verified action and outcome data are unavailable. Advisor output is a playbook-based suggestion requiring human confirmation.

See the complete [English report](docs/paper/final-submission/LogRCA_Report_EN_Final.pdf) and [Vietnamese report](docs/paper/final-submission/LogRCA_Report_VI_Final.pdf), with editable [Markdown sources](docs/paper/final-submission/). The report includes the frozen evaluation provenance and the development-only GNN2 depth probe.

## Application

The local workbench is under `web/logrca-v3/`. It can render the currently loaded DKG in 2D or 3D, show evidence and relation details, and replay development fixtures. Screenshots in the paper document **recorded replay** and local interface behavior; they are not model-performance evidence. The bundled graph renderer and Three.js dependencies are local; the app does not require a CDN.

The captured v4 example contains 7 nodes and 5 edges. The acceptance capture reports 8 FPS under headless SwiftShader; the 300-node / 1,500-edge, 30-FPS target has not been demonstrated and should not be inferred from this small fixture.

Install the Python dependencies, then start the API from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn logrca.api:app --app-dir src --host 127.0.0.1 --port 8788
```

Then open [http://127.0.0.1:8788/v3/](http://127.0.0.1:8788/v3/). Model-dependent paths may report unavailable when their development-only checkpoint or compatible input is absent. Replay mode remains separate from live inference.

## Repository map

- `src/logrca/` — application API, data contracts, inference adapters, and tests.
- `web/logrca-v3/` — local incident workbench and DKG views.
- `web/vendor/three/` — vendored Three.js runtime and license.
- `data/app-fixtures/` — verified replay inputs labeled in-sample or out-of-sample; unopened holdout data and ground-truth labels are not included.
- `docs/paper/final-submission/` — final EN/VI paper sources and exports, figures, and NUMBERS_CHECK.
- `experiments/model-improvement-20261205/` — reviewed development-only depth-probe summary and metrics.

## Reproducibility and boundaries

The reports record the evaluation protocol, cohort provenance, freeze hashes, denominators, and limitations. The development depth probe uses only stored development results; it is not a new experiment. Frozen checkpoints and restricted run bundles are not part of this release. Replay fixtures contain input-only cases previously evaluated under T3 and label their split; ground-truth target labels are excluded.

Run the focused workbench tests with:

```powershell
$env:PYTHONPATH = "src"
python -m pytest src/logrca/tests/test_app_workbench.py -q
```

Build the EN/VI report exports with `python scripts/build_final_reports.py` after installing Pandoc and a supported local browser. Verify any result against the versioned report tables and NUMBERS_CHECK before reuse.

## Citation

Use the metadata in [CITATION.cff](CITATION.cff). The work is a student research project; please cite the paper and identify the reported results as sandbox evidence.
