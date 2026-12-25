"""Continue GNN1 V16 Colab training after GNN0 has completed in the same session."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import torch


ROOT = Path("/content/logrca-colab-training-v4")
OUTPUT = Path("/content/logrca-colab-results-v4")
TRAIN_RUN = OUTPUT / "gnn1-v16-four-class-colab2"
EVALUATION = OUTPUT / "gnn1-v16-evaluation-colab2"
ARCHIVE = Path("/content/logrca-colab-results-v4.zip")
DEPENDENCIES = Path("/content/gnn1-dependencies-v1.zip")

if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0).upper():
    raise RuntimeError("Expected the existing Colab Tesla T4 runtime")
if not ROOT.is_dir() or not OUTPUT.is_dir():
    raise FileNotFoundError("Expected the GNN0/GNN1 V4 handoff and completed GNN0 output")
if TRAIN_RUN.exists() or EVALUATION.exists():
    raise FileExistsError("Refusing to overwrite the prior GNN1 retry")
if not DEPENDENCIES.is_file():
    raise FileNotFoundError(f"Upload the GNN1 source evidence bundle to {DEPENDENCIES}")

with zipfile.ZipFile(DEPENDENCIES) as archive:
    dependency_manifest = json.loads(archive.read("dependency-manifest.json"))
    if dependency_manifest.get("test_materialized") is not False:
        raise ValueError("GNN1 dependency package must exclude Test")
    for name, expected in dependency_manifest["files_sha256"].items():
        target = (ROOT / name).resolve()
        try:
            target.relative_to(ROOT.resolve())
        except ValueError as error:
            raise ValueError(f"Unsafe dependency package path: {name}") from error
        current = hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
        if current is not None and current != expected:
            raise ValueError(f"Existing GNN1 source file conflicts with dependency package: {name}")
    archive.extractall(ROOT)

environment = os.environ.copy()
environment["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT / "scripts")


def run(command: list[str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=ROOT, env=environment,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-6000:]
        raise RuntimeError(f"Command failed ({result.returncode}): {command}\n{tail}")


scripts = ROOT / "scripts"
dataset = ROOT / "results/gnn1-v8-joint-telemetry-histories-v16"
review = ROOT / "results/gnn1-v16-ai-independent-infrastructure-review-v1/label-review.csv"
run([
    sys.executable, str(scripts / "train_gnn1_dynamic_reviewed.py"),
    "--dataset", str(dataset), "--review", str(review), "--output", str(TRAIN_RUN),
    "--target-class", "Gateway", "--target-class", "Ingress",
    "--target-class", "Namespace", "--target-class", "NetworkPolicy",
    "--epochs", "12", "--joint-probe-telemetry", "observed", "--require-joint-probe",
    "--oof-folds", "5", "--oof-model", "gatv2_gru",
], OUTPUT / "gnn1-training-retry.log")
run([
    sys.executable, str(scripts / "evaluate_gnn1_oof_threshold.py"),
    "--dataset", str(dataset), "--review", str(review), "--run", str(TRAIN_RUN),
    "--output", str(EVALUATION), "--false-alarm-cap", "0.05",
], OUTPUT / "gnn1-evaluation-retry.log")

summary = {
    "status": "completed",
    "gpu": torch.cuda.get_device_name(0),
    "gnn0_run": "completed; see gnn0-v8/summary.json",
    "gnn1_run": "completed; see gnn1-v16-four-class-colab2/report.json",
    "gnn1_evaluation": "gnn1-v16-evaluation-colab2/report.json",
    "test_materialized": False,
    "files_sha256": {},
}
for path in sorted(OUTPUT.rglob("*")):
    if path.is_file() and path.name != "colab-run-manifest.json":
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        summary["files_sha256"][path.relative_to(OUTPUT).as_posix()] = digest
(OUTPUT / "colab-run-manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
if ARCHIVE.exists():
    ARCHIVE.unlink()
shutil.make_archive(str(ARCHIVE.with_suffix("")), "zip", root_dir=OUTPUT)
print(json.dumps({
    "status": summary["status"], "gpu": summary["gpu"],
    "gnn0_summary": str(OUTPUT / "gnn0-v8/summary.json"),
    "gnn1_report": str(TRAIN_RUN / "report.json"),
    "gnn1_evaluation": str(EVALUATION / "report.json"),
    "archive": str(ARCHIVE), "test_materialized": False,
}, ensure_ascii=False))
