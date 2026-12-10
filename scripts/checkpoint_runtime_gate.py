"""Read-only checkpoint registry and compatibility gate for UI/runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {
    "GNN0-I-independent-v1": ROOT / "results/gnn012-common-dkg-26-v1/runs/independent-v1/gnn0/checkpoint.pt",
    "GNN1-I-independent-v1": ROOT / "results/gnn012-common-dkg-26-v1/runs/independent-v1/gnn1/checkpoint.pt",
    "GNN2-I-independent-v1": ROOT / "results/gnn012-common-dkg-26-v1/runs/independent-v1/gnn2/checkpoint.pt",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registry() -> dict:
    result = {}
    for model_id, path in CHECKPOINTS.items():
        result[model_id] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/") if path.is_file() else None,
            "sha256": sha256(path) if path.is_file() else None,
            "status": "AVAILABLE" if path.is_file() else "NOT AVAILABLE",
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = registry()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for model_id, entry in report.items():
            print(f"{model_id}: {entry['status']} {entry['sha256'] or '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
