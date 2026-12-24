"""Package GNN1 source evidence needed for Colab re-materialization and review checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/gnn0-gnn1-colab-handoff-v4/gnn1-dependencies-v1.zip"
BUNDLES = (
    "gnn12-gateway-accuracy-expansion-v1",
    "gnn12-infra-accuracy-expansion-v1",
    "gnn12-infra-feature-complete-expansion-v1",
    "gnn12-networkpolicy-validation-retry-v1",
)
FILES = (
    "scripts/collect_gnn12_propagation_sandbox.py",
    "scripts/collect_gnn1_deployment_sandbox.py",
    "scripts/collect_gnn12_api_metrics.py",
    "scripts/build_gnn12_sandbox_outcomes_intake.py",
    "results/gnn1-v8-joint-telemetry-histories-v16/label-review.csv",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite dependency bundle: {OUTPUT}")
    paths = [ROOT / item for item in FILES]
    for bundle in BUNDLES:
        paths.extend(path for path in (ROOT / "results" / bundle).rglob("*") if path.is_file())
    paths = sorted(set(paths))
    manifest = {
        "status": "source_evidence_for_training_materialization",
        "test_materialized": False,
        "bundles": list(BUNDLES),
        "files_sha256": {path.relative_to(ROOT).as_posix(): sha256(path) for path in paths},
    }
    with zipfile.ZipFile(OUTPUT, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("dependency-manifest.json", json.dumps(manifest, indent=2) + "\n")
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(json.dumps({
        "status": manifest["status"], "archive": OUTPUT.relative_to(ROOT).as_posix(),
        "files": len(paths), "bytes": OUTPUT.stat().st_size, "test_materialized": False,
    }))


if __name__ == "__main__":
    main()
