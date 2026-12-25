"""Export raw metrics/spans through the copied FREEZE-v1 converter only."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def load_converter(path: Path):
    spec = importlib.util.spec_from_file_location("hotel_freeze_converter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("converter module cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export(source: Path, output: Path, case_id: str, tc: float,
           converter_path: Path | None = None) -> dict:
    root = Path(__file__).resolve().parents[3]
    module = load_converter(converter_path or root / "references/freeze-v1-hotel/convert_hotel_snapshot.py")
    doc = module.convert(source, case_id, tc)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"path": str(output), "case_id": case_id, "entities": len(doc["entity_ids"]),
            "observed_edges": len(doc["edges"]), "has_trace": doc["has_trace"]}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--case-id", required=True)
    p.add_argument("--tc", required=True, type=float)
    args = p.parse_args()
    print(json.dumps(export(args.source, args.output, args.case_id, args.tc), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
