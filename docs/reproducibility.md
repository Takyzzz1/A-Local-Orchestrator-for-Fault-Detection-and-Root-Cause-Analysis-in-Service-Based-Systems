# Reproducibility

1. Install Python 3.11 and dependencies from `requirements.txt`.
2. Run `python scripts/verify_freeze.py` to verify hashes recorded by FREEZE v1.
3. Run the public product suite with `python -m pytest src/logrca/tests -q --import-mode=importlib -p no:cacheprovider -m "not requires_sealed_bundle"`. Five A4 replay tests are marked because their frozen input chain includes withheld sealed evaluation data.
4. Run `python bench/a7_inference.py` for the saved-fixture inference benchmark. The recorded warm medians are 87.7 ms (P1) and 198.3 ms (Dense); these figures are hardware-specific.

Raw RCAEval data, external holdout labels, model weights, and the sealed bundle required by one A4 reproduction test are not included. Development result artifacts and split details are in `experiments/`.
