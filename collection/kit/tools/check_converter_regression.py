from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def load_converter(path: Path, name: str, root: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    module.ROOT = root.resolve()
    module.FREEZE = module.ROOT / "experiments/logrca-product-freeze-20261209/FREEZE.json"
    return module


def canonical_hash(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-converter", type=Path, required=True)
    parser.add_argument("--pilot-converter", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.release_root / "src"))
    import csv
    with (args.data / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit("no DEV regression metric rows")
    # The DEV QC fixture covers 210 s. Place tc 120 s into it so both the
    # registered 120 s baseline and 60 s observation window are populated.
    tc = float(rows[0]["time"]) + 120
    reference = load_converter(args.reference_converter, "reference_converter", args.release_root)
    pilot = load_converter(args.pilot_converter, "pilot_converter", args.release_root)
    expected = reference.convert(args.data, "dev-converter-regression", tc)
    actual = pilot.convert(args.data, "dev-converter-regression", tc)
    expected_hash, actual_hash = canonical_hash(expected), canonical_hash(actual)
    result = {"mode": "DEV converter regression; no prediction or scoring",
              "case_id": "dev-converter-regression", "tc_unix_seconds": tc,
              "reference_snapshot_sha256": expected_hash,
              "pilot_snapshot_sha256": actual_hash,
              "exact_match": expected_hash == actual_hash}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if expected_hash == actual_hash else 1


if __name__ == "__main__":
    raise SystemExit(main())
