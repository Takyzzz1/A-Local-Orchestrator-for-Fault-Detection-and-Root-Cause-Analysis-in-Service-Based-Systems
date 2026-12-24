.PHONY: install test test-all app verify-freeze bench figures clean
install:
	python -m pip install -r requirements.txt

test:
	python -m pytest src/logrca/tests -q --import-mode=importlib -p no:cacheprovider -m "not requires_sealed_bundle"

test-all:
	python -m pytest -q --import-mode=importlib -p no:cacheprovider

app:
	python -m uvicorn logrca.api:app --host 127.0.0.1 --port 8816

verify-freeze:
	python scripts/verify_freeze.py

bench:
	python bench/a7_inference.py

figures:
	python docs/make_figures.py

clean:
	python -c "import shutil,pathlib; [shutil.rmtree(p,ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]; shutil.rmtree('.pytest_cache',ignore_errors=True)"
