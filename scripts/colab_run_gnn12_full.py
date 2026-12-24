"""Run the qualified GNN1 cohort on a Colab GPU and package the results."""
from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import shutil
import sys
import zipfile

import torch


PACKAGE = Path("/content/gnn12-full-cohort-v1-colab-v3.zip")
ROOT = Path("/content/gnn12-full-cohort-v1-run3")
RESULTS = ROOT / "results" / "gnn12-full-cohort-v1"
RESULT_ARCHIVE = Path("/content/gnn12-full-cohort-v1-results.zip")


def extract_package() -> None:
    root = ROOT.resolve()
    with zipfile.ZipFile(PACKAGE) as archive:
        for item in archive.infolist():
            target = (ROOT / item.filename).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Unsafe package member: {item.filename}") from exc
        archive.extractall(ROOT)


if not torch.cuda.is_available():
    raise RuntimeError("Colab did not provide a GPU; refusing to run a slow CPU fallback")
gpu_name = torch.cuda.get_device_name(0)
if "T4" not in gpu_name.upper():
    raise RuntimeError(f"Expected a free Tesla T4 runtime, received {gpu_name}")
if ROOT.exists():
    raise FileExistsError(f"Refusing to overwrite Colab workspace: {ROOT}")

extract_package()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
trainer_path = ROOT / "scripts" / "train_gnn12_full_cohort_v1.py"
spec = importlib.util.spec_from_file_location("train_gnn12_full_cohort_v1", trainer_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Unable to load training script: {trainer_path}")
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)

summary = trainer.run(
    data=ROOT / "data" / "processed" / "gnn12-full-cohort-v1",
    output=RESULTS,
)
if summary["device"] != "cuda" or summary["gpu_name"] != gpu_name:
    raise RuntimeError(f"Training device mismatch: expected {gpu_name}, got {summary['gpu_name']}")

if RESULT_ARCHIVE.exists():
    RESULT_ARCHIVE.unlink()
shutil.make_archive(str(RESULT_ARCHIVE.with_suffix("")), "zip", root_dir=RESULTS)
print(json.dumps({
    "status": summary["status"],
    "gpu_name": gpu_name,
    "result_archive": str(RESULT_ARCHIVE),
    "test_access": summary["test_access"],
}, ensure_ascii=False))
