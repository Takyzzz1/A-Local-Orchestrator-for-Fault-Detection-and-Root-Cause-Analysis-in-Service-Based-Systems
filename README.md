# LogRCA

LogRCA is a local Workbench for investigating microservice incidents. It accepts a JSON snapshot, analyzes available signals and topology, ranks possible root causes, and displays supporting evidence. When input is incomplete or incompatible, the system may abstain instead of presenting a confident conclusion. Operational recommendations require human review.

**Author:** Trương Anh Kỳ
**Supervisors:** TS. Trần Thanh Trúc; TS. Nguyễn Sĩ Thìn

## FREEZE v1 and data

FREEZE v1 is the locked model/configuration version used for the reported evaluations. SHA-256 of `experiments/logrca-product-freeze-20261209/FREEZE.json`:

```text
83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5
```

Model weights are not included in this repository. The optional local Qwen2.5-3B-Instruct Q4_K_M model is available from [Hugging Face - bartowski/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/blob/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf). Verify this SHA-256 after download:

```text
9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94
```

The Workbench has a deterministic path when the optional model/runtime is unavailable. Raw RCAEval data is not distributed here.

## Installation

Use Python and the packages listed in `requirements.txt`. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = 'src;scripts'
```

## Run the Workbench

```powershell
python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816
```

Open <http://127.0.0.1:8816/v3/>. Snapshots in `demo/` illustrate usage and are not benchmark results.

## Tests

Run the product test suite:

```powershell
python -m pytest src/logrca/tests -q --import-mode=importlib -p no:cacheprovider
```

On the release clone, 34/35 product tests pass. The remaining A4 test requires a bundle in a sealed directory, which is not packaged. The full research suite needs raw/cohort inputs that are not shipped.

## Council revisions

Responses, thesis patch text, limitations, and test status are in [`revision/`](revision/). The N1-N6 collection workflow is documented there and in `collection/kit/` as a prototype design; it has not been used to collect official data.

## License

Source code is licensed under MIT. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for third-party dependencies.
