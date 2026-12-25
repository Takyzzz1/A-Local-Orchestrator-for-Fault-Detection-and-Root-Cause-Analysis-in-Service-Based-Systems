[Tiếng Việt](README.vi.md) | English

# A Local Orchestrator for Fault Detection and Root Cause Analysis in Service-Based Systems

**LogRCA is a local, read-only Workbench that turns microservice incident telemetry into evidence-backed fault and root-cause candidates.** It runs on CPU and can abstain when evidence is incomplete.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/) [![MIT License](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE) [![CI](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml/badge.svg)](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml) [![Release v1.2.1](https://img.shields.io/badge/release-v1.2.1-brightgreen)](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/releases/tag/v1.2.1)

![LogRCA architecture](docs/images/architecture.png)

![LogRCA Workbench with a local demo incident](docs/images/workbench.png)

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Results](#results)
- [Quick start](#quick-start)
- [Tests and integrity](#tests-and-integrity)
- [Data collection protocol](#data-collection-protocol)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Citation and acknowledgements](#citation-and-acknowledgements)
- [License](#license)

## What it does

- Reads incident snapshots containing metrics, logs, traces, and service topology.
- Produces ranked fault and root-cause candidates with linked evidence.
- Reports incomplete evidence and can abstain instead of asserting a diagnosis.
- Keeps analysis local; the frozen ranking path runs on CPU.

## How it works

| Stage | Role |
|---|---|
| T0 | Validate and normalize incident input |
| T1 | Detect fault signals |
| T2 | Rank root-cause candidates |
| TP | Estimate affected services |
| T4 | Explain evidence and suggest checks |
| T3 | Present results and uncertainty |

Random-walk features describe graph context alongside service and telemetry signals. GATv2, MLP, and random-forest models contribute to the frozen ranking pipeline. P1 combines calibrated scores with temperature scaling; the Workbench shows supporting evidence and preserves abstention when the input is insufficient.

## Results

| Evaluation | P1 | max_z | Scope |
|---|---:|---:|---|
| RCAEval development, fault-type holdout | Hit@1 0.8607 | not reported | 11 folds |
| RCAEval development, system holdout | Hit@1 0.8814 | not reported | 3 folds |
| GAIA MicroSS external holdout | Hit@1 19.63%; Hit@3 48.81% | Hit@1 13.91%; Hit@3 not reported | 963 cases |
| Hotel v4.1 | Hit@1 3/7; Hit@3 6/7; MRR 0.671 | Hit@1 2/7; Hit@3 6/7; MRR 0.556 | descriptive, n = 7 |
| N1–N6 collection pilot | Hit@1 5/6; Hit@3 6/6 | 4/6; 6/6 (post-hoc) | descriptive, 6 valid non-sham cases |

![Reported root-ranking Hit@1](docs/images/results_hit1.png)

External-system scores are lower than development scores. Hotel and pilot figures are small-sample descriptions, not estimates of general performance. See [results and sources](docs/results.md) for intervals and limitations. The GAIA max_z summary reports Hit@1 only.

## Quick start

Python 3.11 is recommended. From a clean clone, install the `logrca` package and start the local Workbench:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[app]"
$env:PYTHONPATH = 'src;scripts'
python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816
```

Open <http://127.0.0.1:8816/v3/> and load a sample from `demo/`. The optional Qwen2.5-3B-Instruct Q4_K_M model is [available from Hugging Face](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/blob/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf); verify SHA-256 `9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94`. Model weights are not included in this repository.

## Tests and integrity

```powershell
python scripts/verify_freeze.py
python -m pytest src/logrca/tests -q --import-mode=importlib -p no:cacheprovider -m "not requires_sealed_bundle"
python -m pytest collection/kit/tests -q --import-mode=importlib -p no:cacheprovider
```

The public product suite has 31 passing tests. Four A4 verification tests require a sealed evaluation bundle that is not published. CI runs product tests with the `requires_sealed_bundle` marker deselected, runs the collection-kit tests, and verifies all 17 FREEZE v1 hashes.

## Data collection protocol

The Compose kit was piloted across 12 slots. Results are descriptive and include incomplete checks:

| Check | Status | Summary |
|---|---|---|
| N1: sealed labels | FAIL | 11 labels were sealed; one slot stopped before label creation |
| N2: measured effect gates | PARTIAL | 8 slots passed, 3 failed a gate, 1 fail-stopped |
| N3: unknown-onset detection | PARTIAL | Online replay, detection latency, and pre-onset false alarms were not evaluated |
| N4: sham control | PASS | Both sham slots had no P1 alert and an empty trace-affected set |
| N5: trace impact | PARTIAL | The aggregate trace audit is descriptive; see the pilot report |
| N6: archive integrity | PASS | All 12 archives and the manifest chain verified |

For six valid non-sham cases, P1 had Hit@1 5/6 and Hit@3 6/6. Existing snapshot `max_z` values yielded 4/6 and 6/6 after post-hoc rank extraction. See the [pilot report](collection/pilot-n1n6/PILOT_REPORT_N1_N6.md), [method](collection/protocol/METHOD.md), and [archive hash inventory](collection/pilot-n1n6/ARCHIVE_SHA256.txt).

## Repository layout

| Path | Contents |
|---|---|
| `src/logrca/` | Workbench API, analysis, preprocessing, and frozen inference |
| `scripts/` | Product entry points and tools referenced by tests or the frozen pipeline |
| `research/scripts/` | Development experiments not required by the Workbench |
| `bench/` | Inference latency and resource benchmark |
| `collection/` | Collection protocol, prototype kit, and aggregate pilot report |
| `docs/` | Evaluation, results, reproducibility, and provenance notes |
| `demo/` | Safe example incident snapshots |
| `experiments/logrca-product-freeze-20261209/` | FREEZE v1 configuration and checkpoints |

Run `python scripts/verify_freeze.py` before an evaluation. Raw RCAEval data, external holdout labels, pilot telemetry, archives, and model weights are not distributed.

## Limitations

- External-system scores are substantially lower than development scores.
- Service graphs can be sparse or incomplete.
- Hotel v4.1 has seven valid cases and is reported descriptively.
- The N1–N6 pilot has six valid non-sham cases and does not establish general performance.
- Online unknown-onset detection (N3) was not evaluated in the pilot.
- The Compose kit has not been validated on a later campaign; fixes based on the pilot remain marked as unverified on a real campaign.

## Citation and acknowledgements

See [CITATION.cff](CITATION.cff). Author: Trương Anh Kỳ, FPT University. Supervisors: Dr. Trần Thanh Trúc and Dr. Nguyễn Sĩ Thìn, FPT University.

## License

MIT. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
