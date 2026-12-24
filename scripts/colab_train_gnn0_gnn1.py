"""Run prepared GNN0 V8 and reviewed GNN1 V16 training inputs on a Colab T4."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


ROOT = Path("/content/logrca-colab-training-v4")
PACKAGE = Path("/content/logrca-training-input-v4.zip")
OUTPUT = Path("/content/logrca-colab-results-v4")
ARCHIVE = Path("/content/logrca-colab-results-v4.zip")


def run(command: list[str], log_path: Path, cwd: Path) -> None:
    with log_path.open("w", encoding="utf-8") as stream:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(cwd / "src") + os.pathsep + str(cwd / "scripts")
        result = subprocess.run(
            command, cwd=cwd, env=environment, stdout=stream, stderr=subprocess.STDOUT
        )
    if result.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-6000:]
        raise RuntimeError(f"Command failed ({result.returncode}): {command}\n{tail}")


if not PACKAGE.is_file():
    raise FileNotFoundError(f"Upload the prepared input archive to {PACKAGE}")
if not shutil.which("unzip") and ROOT.exists():
    raise RuntimeError("Refusing to reuse an existing Colab work directory")
if ROOT.exists() or OUTPUT.exists() or ARCHIVE.exists():
    raise FileExistsError("Refusing to overwrite existing Colab training artifacts")

import torch

if not torch.cuda.is_available():
    raise RuntimeError("Colab did not provide CUDA; refusing a CPU fallback")
gpu_name = torch.cuda.get_device_name(0)
if "T4" not in gpu_name.upper():
    raise RuntimeError(f"Expected a Tesla T4 runtime, received {gpu_name}")

ROOT.mkdir(parents=True)
with zipfile.ZipFile(PACKAGE) as archive:
    for item in archive.infolist():
        target = (ROOT / item.filename).resolve()
        try:
            target.relative_to(ROOT.resolve())
        except ValueError as error:
            raise ValueError(f"Unsafe package member: {item.filename}") from error
    archive.extractall(ROOT)

OUTPUT.mkdir()
scripts = ROOT / "scripts"
gnn0_output = OUTPUT / "gnn0-v8"
gnn1_output = OUTPUT / "gnn1-v16-four-class"
run([
    sys.executable, str(scripts / "train_gnn0_unified_v3.py"),
    "--data", str(ROOT / "data/processed/gnn0-dev-tensors-v8"),
    "--graph", str(ROOT / "results/gnn0-v8-static-graph-v2"),
    "--output", str(gnn0_output), "--epochs", "100", "--patience", "12",
    "--seeds", "1305", "1306", "--device", "cuda", "--require-t4",
    "--cohort", "numeric", "--feature-views", "full",
    "--architectures", "gatv2_static_edges", "mlp_feature_only",
    "mlp_gatv2_embedding_fusion",
], OUTPUT / "gnn0-training.log", ROOT)

run([
    sys.executable, str(scripts / "train_gnn1_dynamic_reviewed.py"),
    "--dataset", str(ROOT / "results/gnn1-v8-joint-telemetry-histories-v16"),
    "--review", str(ROOT / "results/gnn1-v16-ai-independent-infrastructure-review-v1/label-review.csv"),
    "--output", str(gnn1_output), "--target-class", "Gateway",
    "--target-class", "Ingress", "--target-class", "Namespace",
    "--target-class", "NetworkPolicy", "--epochs", "12",
    "--joint-probe-telemetry", "observed", "--require-joint-probe",
    "--oof-folds", "5", "--oof-model", "gatv2_gru",
], OUTPUT / "gnn1-training.log", ROOT)

run([
    sys.executable, str(scripts / "evaluate_gnn1_oof_threshold.py"),
    "--dataset", str(ROOT / "results/gnn1-v8-joint-telemetry-histories-v16"),
    "--review", str(ROOT / "results/gnn1-v16-ai-independent-infrastructure-review-v1/label-review.csv"),
    "--run", str(gnn1_output), "--output", str(OUTPUT / "gnn1-v16-evaluation"),
    "--false-alarm-cap", "0.05",
], OUTPUT / "gnn1-evaluation.log", ROOT)

manifest = {
    "status": "completed",
    "gpu": gpu_name,
    "gnn0_dataset": "gnn0-dev-tensors-v8",
    "gnn0_cohort": "numeric",
    "gnn1_dataset": "gnn1-v8-joint-telemetry-histories-v16",
    "gnn1_classes": ["Gateway", "Ingress", "Namespace", "NetworkPolicy"],
    "gnn1_probe_requirement": "exact, fresh and pre-cutoff",
    "test_materialized": False,
    "files": {},
}
for path in sorted(OUTPUT.rglob("*")):
    if path.is_file() and path.name != "manifest.json":
        manifest["files"][path.relative_to(OUTPUT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
(OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
shutil.make_archive(str(ARCHIVE.with_suffix("")), "zip", root_dir=OUTPUT)
print(json.dumps({
    "status": manifest["status"], "gpu": gpu_name,
    "gnn0_output": str(gnn0_output), "gnn1_output": str(gnn1_output),
    "result_archive": str(ARCHIVE), "test_materialized": False,
}, ensure_ascii=False))
