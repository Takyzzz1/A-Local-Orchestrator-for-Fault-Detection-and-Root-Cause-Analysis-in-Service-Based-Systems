"""Preprocess one normalized-system JSON and emit isolated GNN source feature views."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from logrca.preprocessing.normalized_system import prepare_normalized_system  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="normalized-system-v1 JSON file")
    parser.add_argument("--output", type=Path, help="write preflight report and source feature views")
    args = parser.parse_args()
    raw = args.input.read_bytes()
    document = json.loads(raw)
    result = prepare_normalized_system(document)
    result["input_file"] = args.input.name
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "preflight_complete",
        "input_file": result["input_file"],
        "counts": result["counts"],
        "model_readiness": result["model_readiness"],
        "warnings": result["warnings"],
        "output": str(args.output) if args.output else None,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
