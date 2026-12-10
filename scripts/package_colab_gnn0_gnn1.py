"""Package the latest compatible GNN0/GNN1 development inputs for Colab CLI."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results/gnn0-gnn1-colab-handoff-v4"
ARCHIVE = OUTPUT_DIR / "logrca-training-input-v4.zip"

FILES = [
    "scripts/colab_train_gnn0_gnn1.py",
    "scripts/build_gnn0_graph_from_tensors.py",
    "scripts/train_gnn0_unified_v3.py",
    "scripts/train_gnn1_dynamic_reviewed.py",
    "scripts/evaluate_gnn1_oof_threshold.py",
    "scripts/build_gnn1_joint_telemetry_history.py",
    "scripts/gnn1_precutoff_telemetry.py",
    "configs/gnn12-sandbox-data-protocol-v1.json",
    "results/gnn0-development-v8/config.json",
    "results/gnn1-v16-ai-independent-infrastructure-review-v1/label-review.csv",
    "results/gnn1-v16-ai-independent-infrastructure-review-v1/review-report.json",
    "results/gnn1-v8-joint-telemetry-histories-v16/report.json",
    "results/gnn1-v8-joint-telemetry-histories-v16/class-label-split-coverage.csv",
    "results/gnn1-v8-joint-telemetry-histories-v16/entity-histories.jsonl",
    "data/processed/gnn0-dev-tensors-v8",
    "results/gnn0-v8-static-graph-v2",
    "src/logrca",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite handoff directory: {OUTPUT_DIR}")
    files: list[Path] = []
    for item in FILES:
        path = ROOT / item
        if path.is_dir():
            files.extend(sorted(candidate for candidate in path.rglob("*") if candidate.is_file()))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    files = sorted(set(files))
    inventory = {
        path.relative_to(ROOT).as_posix(): sha256(path)
        for path in files
    }
    manifest = {
        "status": "prepared_for_colab_cli",
        "gnn0_dataset": "gnn0-dev-tensors-v8",
        "gnn0_graph": "gnn0-v8-static-graph-v2",
        "gnn0_labels": "27 entity classes; exact Train/Validation split preserved",
        "gnn1_dataset": "gnn1-v8-joint-telemetry-histories-v16",
        "gnn1_classes": ["Gateway", "Ingress", "Namespace", "NetworkPolicy"],
        "gnn1_review": "AI source-evidence review; external human review remains outstanding",
        "hpa_fullfloor_collection_included": False,
        "test_materialized": False,
        "file_count": len(files),
        "files_sha256": inventory,
    }
    OUTPUT_DIR.mkdir(parents=True)
    (OUTPUT_DIR / "input-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    with zipfile.ZipFile(ARCHIVE, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("handoff-manifest.json", json.dumps(manifest, indent=2) + "\n")
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(json.dumps({
        "status": manifest["status"], "archive": ARCHIVE.relative_to(ROOT).as_posix(),
        "bytes": ARCHIVE.stat().st_size, "files": len(files),
        "test_materialized": False,
    }))


if __name__ == "__main__":
    main()
