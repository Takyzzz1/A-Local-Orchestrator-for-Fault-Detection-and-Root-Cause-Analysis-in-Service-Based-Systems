"""Compare structural object shape plus cutoff-safe telemetry for GNN0 classes."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import torch

from train_gnn0_dkg_structural_adapter import FOLDS, SEEDS, EPOCHS, fit, load_shapes, score
from train_gnn0_dkg_telemetry_adapter import FEATURES as TELEMETRY_FEATURES, row_features

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
DEFAULT_OUTPUT = DEFAULT_DATASET / "runs/gnn0-structural-telemetry-adapter-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Immutable output exists: {args.output}")
    rows, report = load_shapes(args.dataset)
    train_rows = [row for row in rows if row["split"] == "train"]
    vocabulary = sorted({name for row in train_rows for name in row["structural_paths"]})
    feature_names = [f"spec_path:{name}" for name in vocabulary] + [
        "structural_observed_window_fraction", "mean_spec_object_count", "mean_spec_array_count",
        "mean_spec_scalar_count",
    ]
    structural = []
    telemetry = []
    for row in rows:
        path_set = set(row["structural_paths"])
        structural.append([float(name in path_set) for name in vocabulary] +
                          [row["structural_observed_windows"] / 3.0, *row["structural_counts"]])
        telemetry.append(row_features(row))
    feature_names += [name for window in range(3) for feature in TELEMETRY_FEATURES
                      for name in (f"log1p_{feature}@window{window}", f"{feature}_observed@window{window}")]
    x = torch.tensor([a + b for a, b in zip(structural, telemetry)], dtype=torch.float32)
    classes = sorted(report["classes"])
    class_to_id = {name: index for index, name in enumerate(classes)}
    y = torch.tensor([class_to_id[row["target_entity_class"]] for row in rows], dtype=torch.long)
    train_idx = torch.tensor([i for i, row in enumerate(rows) if row["split"] == "train"])
    val_idx = torch.tensor([i for i, row in enumerate(rows) if row["split"] == "validation"])
    train_groups = sorted({rows[i]["group_id"] for i in train_idx.tolist()})
    output_metrics = {"train_group_oof": [], "validation": []}
    args.output.mkdir(parents=True)
    checkpoints = []
    for seed in SEEDS:
        shuffled = train_groups.copy()
        random.Random(seed).shuffle(shuffled)
        folds = {group: index % FOLDS for index, group in enumerate(shuffled)}
        oof = [None] * len(rows)
        for fold in range(FOLDS):
            held_groups = {group for group in train_groups if folds[group] == fold}
            held = torch.tensor([i for i in train_idx.tolist() if rows[i]["group_id"] in held_groups])
            fit_idx = torch.tensor([i for i in train_idx.tolist() if rows[i]["group_id"] not in held_groups])
            model, logits = fit(x, y, fit_idx, held, len(classes), seed * 10 + fold)
            for index, logit in zip(held.tolist(), logits):
                oof[index] = logit.tolist()
            path = args.output / f"seed{seed}-oof-fold{fold}.pt"
            torch.save({"state_dict": model.state_dict(), "class_names": classes, "feature_names": feature_names,
                        "mode": "structure_plus_telemetry", "fold": fold, "seed": seed,
                        "history_sha256": report["history_sha256"]}, path)
            checkpoints.append({"file": path.name, "sha256": sha(path)})
        model, val_logits = fit(x, y, train_idx, val_idx, len(classes), seed * 10 + 9)
        path = args.output / f"seed{seed}-train-only-validation.pt"
        torch.save({"state_dict": model.state_dict(), "class_names": classes, "feature_names": feature_names,
                    "mode": "structure_plus_telemetry", "seed": seed,
                    "history_sha256": report["history_sha256"]}, path)
        checkpoints.append({"file": path.name, "sha256": sha(path)})
        oof_idx = torch.tensor(train_idx.tolist())
        output_metrics["train_group_oof"].append({"seed": seed,
            **score(y[oof_idx], torch.tensor([oof[i] for i in oof_idx.tolist()]), len(classes))})
        output_metrics["validation"].append({"seed": seed, **score(y[val_idx], val_logits, len(classes))})
    result = {
        "artifact": "GNN0 DKG structure plus telemetry adapter",
        "status": "development_proxy_adapter",
        "dataset": args.dataset.relative_to(ROOT).as_posix() if args.dataset.is_relative_to(ROOT) else str(args.dataset),
        "history_sha256": report["history_sha256"],
        "records": {"train": len(train_idx), "validation": len(val_idx), "classes": len(classes),
                    "structural_vocabulary_size": len(vocabulary), "feature_width": len(feature_names)},
        "feature_policy": "Train-vocabulary structural spec paths + counts; three-window log1p telemetry and masks; excludes kind, labels, names, UID and outcomes",
        "validation_policy": "fixed Train/Validation groups; Train OOF; Validation fit on Train only",
        "validation_metrics_by_seed": output_metrics["validation"],
        "train_group_oof_metrics_by_seed": output_metrics["train_group_oof"],
        "mean_validation_accuracy": sum(row["accuracy"] for row in output_metrics["validation"]) / len(SEEDS),
        "mean_validation_macro_f1": sum(row["macro_f1_present_classes"] for row in output_metrics["validation"]) / len(SEEDS),
        "checkpoints": checkpoints,
        "test_materialized": False,
        "limitations": ["This remains a DKG-specific MLP adapter, not the frozen GNN0 V8 checkpoint.",
                        "Telemetry collection masks can encode scenario and must be compared with the mask-only control.",
                        "Labels identify entity class only; this run does not certify fault or root-cause labels."],
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "feature_width": len(feature_names),
                      "mean_validation_accuracy": result["mean_validation_accuracy"],
                      "mean_validation_macro_f1": result["mean_validation_macro_f1"],
                      "structurally_observed_histories": sum(row["structural_observed_windows"] > 0 for row in rows),
                      "histories": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
