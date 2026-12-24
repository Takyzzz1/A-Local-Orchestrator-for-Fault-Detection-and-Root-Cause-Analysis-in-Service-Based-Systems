# Dependency audit (AST imports across src/, scripts/, collection/, bench/, tests/)

| Dependency | Direct import evidence | Classification |
|---|---|---|
| numpy==2.2.6 | src (21), scripts (177), bench (2), tests (8) | core; FREEZE pin retained |
| pyarrow==21.0.0 | src (39), scripts (73), tests (7) | core; FREEZE pin retained |
| PyYAML==6.0.2 | src (4), scripts (3), collection (1) | core/collection; pin retained |
| torch==2.10.0 | src (48), scripts (173), tests (3) | core; FREEZE pin retained |
| torch-geometric==2.8.0.post1 | src (1), scripts (22), tests (2) | core; FREEZE pin retained |
| psutil==7.0.0 | src (2), scripts (11), bench (2) | core; pin retained |
| scikit-learn==1.6.1 | scripts (196); serialized FREEZE estimators load through joblib | core; FREEZE pin retained |
| scipy | src (2), scripts (57), tests (1) | core numerical routines |
| pandas | src (1), scripts (7) | core adapter compatibility |
| fastapi==0.128.4 | src (9), tests (3) | core API; pin retained |
| jsonschema==4.25.1 | src (1), scripts (1) | core validation; pin retained |
| pytest==9.1.1 | tests (11), src test helpers (3) | optional test extra |
| httpx==0.28.1 | no direct import; used by FastAPI TestClient | optional test extra |
| uvicorn==0.40.0 | CLI entry point, no Python import | optional app extra |
| matplotlib==3.10.0 | scripts (14) | optional bench/research |
| polars==1.41.2 | scripts (7) | optional research |
| cryptography==49.0.0 | scripts (23), tests (1) | optional collection/research |
| networkx, requests, PyMuPDF, Pillow, python-docx | scripts only | optional research |
| joblib | src (1), scripts (11); also scikit-learn dependency | supplied transitively; no duplicate pin |

The AST pass found one pre-existing parse error in `scripts/evaluate_local_llm.py` (unmatched `}` at line 179); it was not changed. No dependency versions recorded in FREEZE v1 were changed.

Install the product core with `python -m pip install -r requirements.txt`; add `.[test]` for tests, `.[app]` to serve the API, and named extras for optional workflows.

### Verification results

In the dedicated environment, `python scripts/verify_freeze.py` verified 17 frozen file hashes. The four tests that require sealed evaluation inputs carry the `requires_sealed_bundle` marker and are excluded from public CI. The remaining 31 product tests pass with `pytest -m "not requires_sealed_bundle"`.

The AST pass spans `src/`, `scripts/`, `collection/`, `bench/`, and `tests/`. It found one pre-existing syntax parse error in `scripts/evaluate_local_llm.py`, so import counts for that file are incomplete.
