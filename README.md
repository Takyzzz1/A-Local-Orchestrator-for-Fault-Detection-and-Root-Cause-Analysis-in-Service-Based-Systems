[Tiếng Việt](README.vi.md) | English

# LogRCA

**A local, read-only Workbench for fault detection and root-cause analysis in microservice systems.** It analyzes incident snapshots, telemetry, and service topology, then returns ranked candidates with evidence and can abstain when input is incomplete.

![LogRCA architecture](docs/images/architecture.png)

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![CI](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml/badge.svg)](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml) ![Tests: 31 pass, 4 require sealed bundle](https://img.shields.io/badge/tests-31%20pass%20%7C%204%20sealed-orange) ![FREEZE v1](https://img.shields.io/badge/FREEZE-v1-success)

## Highlights

- Evaluates system and fault-type holdouts on development data with fold-aware splits.
- Combines graph and non-graph signals in the P1 ranking method.
- Supports an abstention path when required telemetry or evidence is missing.
- Runs locally; optional Qwen inference is separate from the frozen ranking path.
- Keeps the product path read-only and reports evidence for human review.
- Includes a prototype kit for repeatable microservice fault collection. It has not produced an official dataset.

## Reported results

| Evaluation | P1 result | Scope |
|---|---:|---|
| RCAEval development, root ranking, fault-type holdout | Hit@1 0.8607 | 11-fold axis |
| RCAEval development, root ranking, system holdout | Hit@1 0.8814 | 3-fold axis |
| GAIA MicroSS external holdout | Hit@1 19.63%; Hit@3 48.81% | 963 cases |
| Hotel v4.1 | Hit@1 3/7; Hit@3 6/7; MRR 0.671 | 7 valid cases; descriptive small sample |

The external system results are substantially below the development results. See [results and sources](docs/results.md) and the limitations below.

## Quick start

Python 3.11 is recommended. Install dependencies and start the local Workbench:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[app]"
$env:PYTHONPATH = 'src;scripts'
python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816
```

Open <http://127.0.0.1:8816/v3/>. Example snapshots are in `demo/`.

To verify the frozen file hashes and run product tests:

```powershell
python scripts/verify_freeze.py
python -m pytest src/logrca/tests -q --import-mode=importlib -p no:cacheprovider -m "not requires_sealed_bundle"
```

31 product tests pass; 4 A4 verification tests require a sealed evaluation bundle that is not published. CI runs `pytest -m "not requires_sealed_bundle"`. The optional Qwen2.5-3B-Instruct Q4_K_M model is [available from Hugging Face](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/blob/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf); verify its SHA-256 as `9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94`. Do not commit model weights.

## Pipeline

| Stage | Role |
|---|---|
| T0 | Validate and normalize incident input |
| T1 | Detect fault signals |
| T2 | Rank root-cause candidates |
| TP | Estimate affected services |
| T4 | Explain evidence and propose checks |
| T3 | Present the result and uncertainty |

See [architecture](docs/architecture.md) for the data flow and state handling.

## Reproducibility

The frozen configuration is [FREEZE v1](experiments/logrca-product-freeze-20261209/FREEZE.json). Run `python scripts/verify_freeze.py` before evaluation. The protocol, split definitions, and development result tables are described in [evaluation protocol](docs/evaluation-protocol.md) and [results](docs/results.md). Raw RCAEval data, external holdout labels, and model weights are not distributed.

A Workbench screenshot is not included because no suitable sanitized screenshot was available in this release snapshot.

## Repository map

```text
src/logrca/       product and Workbench
scripts/          evaluation and utility scripts
experiments/      frozen artifacts, preregistrations, aggregate results
collection/       experimental collection prototype
bench/            latency/resource benchmarks
docs/             methods and reproducibility notes
demo/             example inputs
```

## Limitations

- Performance drops on newly observed systems compared with development evaluation.
- Service graphs can be sparse or incomplete.
- Raw log text is not a primary learned signal in the frozen ranking model.
- External labels are limited; the Hotel evaluation has only seven valid cases.
- The collection kit is a prototype and has not produced official collection results.

## Citation and acknowledgements

See [CITATION.cff](CITATION.cff). Author: Trương Anh Kỳ, FPT University. Acknowledgements: TS. Tr?n Thanh Tr?c and TS. Nguy?n S? Th?n.

## License

MIT. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
