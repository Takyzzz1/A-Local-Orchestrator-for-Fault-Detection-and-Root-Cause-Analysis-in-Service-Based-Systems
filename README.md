[Tiếng Việt](README.vi.md) | English

# LogRCA

**A local, read-only Workbench for fault detection and root-cause analysis in microservice systems.** It analyzes incident snapshots, telemetry, and service topology, returns ranked candidates with evidence, and can abstain when input is incomplete.

![LogRCA architecture](docs/images/architecture.png)

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![CI](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml/badge.svg)](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml) ![Tests: 31 pass, 4 require sealed bundle](https://img.shields.io/badge/tests-31%20pass%20%7C%204%20sealed-orange) ![FREEZE v1](https://img.shields.io/badge/FREEZE-v1-success)

## Highlights

- Evaluates system and fault-type holdouts on development data with fold-aware splits.
- Combines graph and non-graph signals in the P1 ranking method.
- Supports abstention when required telemetry or evidence is missing.
- Runs locally; optional Qwen inference is separate from the frozen ranking path.
- Includes a Compose-based collection kit and a descriptive 12-slot pilot report.

## Reported results

| Evaluation | P1 | max_z | Scope |
|---|---:|---:|---|
| RCAEval development, fault-type holdout | Hit@1 0.8607 | not reported | 11 folds |
| RCAEval development, system holdout | Hit@1 0.8814 | not reported | 3 folds |
| GAIA MicroSS external holdout | Hit@1 19.63%; Hit@3 48.81% | not reported | 963 cases |
| Hotel v4.1 | Hit@1 3/7; Hit@3 6/7; MRR 0.671 | Hit@1 2/7; Hit@3 6/7; MRR 0.556 | descriptive, n = 7 |
| N1-N6 collection pilot | Hit@1 5/6; Hit@3 6/6 | 4/6; 6/6 (post-hoc) | descriptive, 6 valid non-sham cases |

The external-system results are substantially below development results. See [results and sources](docs/results.md) for confidence intervals and limitations.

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

Verify frozen file hashes and run product tests:

```powershell
python scripts/verify_freeze.py
python -m pytest src/logrca/tests -q --import-mode=importlib -p no:cacheprovider -m "not requires_sealed_bundle"
```

31 product tests pass; 4 verification tests require a sealed evaluation bundle that is not published. CI runs the product tests with the sealed-bundle marker deselected. The optional Qwen2.5-3B-Instruct Q4_K_M model is [available from Hugging Face](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/blob/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf); verify SHA-256 `9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94`. Model weights are not included.

## Data collection protocol (N1-N6)

The Compose kit was piloted once across 12 slots. Status and evidence are reported without a general accuracy claim:

| Check | Status | Summary |
|---|---|---|
| N1: sealed labels | FAIL | 11 labels were sealed; one slot stopped before label creation |
| N2: measured effect gates | PARTIAL | 8 slots passed, 3 failed a gate, 1 fail-stopped |
| N3: unknown-onset detection | PARTIAL | Online replay, detection latency, and pre-onset false alarms were not evaluated |
| N4: sham control | PASS | Both sham slots had no P1 alert and an empty trace-affected set |
| N5: trace impact | PARTIAL | Aggregate trace audit is descriptive; see the pilot report |
| N6: archive integrity | PASS | All 12 archives and the manifest chain verified |

For the six valid non-sham cases, P1 had Hit@1 5/6 and Hit@3 6/6. The existing snapshot `max_z` values give 4/6 and 6/6 after post-hoc rank extraction. See the [pilot report](collection/pilot-n1n6/PILOT_REPORT_N1_N6.md), [method](collection/protocol/METHOD.md), and [hash inventory](collection/pilot-n1n6/ARCHIVE_SHA256.txt).

## Pipeline and reproducibility

| Stage | Role |
|---|---|
| T0 | Validate and normalize incident input |
| T1 | Detect fault signals |
| T2 | Rank root-cause candidates |
| TP | Estimate affected services |
| T4 | Explain evidence and propose checks |
| T3 | Present results and uncertainty |

The frozen configuration is [FREEZE v1](experiments/logrca-product-freeze-20261209/FREEZE.json). Run `python scripts/verify_freeze.py` before evaluation. See the [evaluation protocol](docs/evaluation-protocol.md), [results](docs/results.md), and [reproducibility notes](docs/reproducibility.md). Raw RCAEval data, external holdout labels, pilot telemetry, and model weights are not distributed.

## Limitations

- Performance is lower on external systems than on development evaluations.
- Service graphs can be sparse or incomplete.
- Hotel v4.1 is a descriptive sample with seven valid cases.
- The N1-N6 pilot is descriptive; six valid non-sham cases do not establish general performance.
- N3 online unknown-onset detection was not evaluated.
- The Compose kit has not been validated on a later campaign. Fixes added from pilot findings are explicitly marked as unverified on a real campaign.

## Citation and acknowledgements

See [CITATION.cff](CITATION.cff). Author: Trương Anh Kỳ, FPT University. Acknowledgements: TS. Trần Thanh Trúc and TS. Nguyễn Sĩ Thìn.

## License

MIT. See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
