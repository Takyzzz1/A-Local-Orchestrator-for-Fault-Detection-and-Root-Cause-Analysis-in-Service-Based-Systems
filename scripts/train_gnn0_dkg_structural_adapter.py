"""Train a structure-only GNN0 DKG adapter from exact source object shapes.

Uses spec key paths and shape counts only; excludes kind, names, labels, UID,
scenario/intervention/outcome values and telemetry-channel masks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
DEFAULT_OUTPUT = DEFAULT_DATASET / "runs/gnn0-structural-adapter-v1"
SEEDS = (1305, 1306, 1307)
FOLDS = 3
EPOCHS = 60


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pointer_get(value: Any, pointer: str) -> Any:
    current = value
    for token in pointer.lstrip("/").split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        current = current[int(token)] if isinstance(current, list) else current[token]
    return current


def structural_shape(obj: dict[str, Any]) -> tuple[set[str], tuple[int, int, int]]:
    paths: set[str] = set()
    counts = [0, 0, 0]  # objects, arrays, scalar leaves

    def walk(value: Any, path: str, depth: int = 0) -> None:
        if depth > 12:
            return
        if isinstance(value, dict):
            counts[0] += 1
            for key, child in value.items():
                if not isinstance(key, str):
                    continue
                child_path = f"{path}.{key}" if path else key
                paths.add(child_path)
                walk(child, child_path, depth + 1)
        elif isinstance(value, list):
            counts[1] += 1
            for child in value:
                walk(child, path + "[]", depth + 1)
        else:
            counts[2] += 1

    spec = obj.get("spec")
    if isinstance(spec, dict):
        walk(spec, "spec")
    return paths, tuple(counts)


def load_shapes(dataset: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    report = json.loads((dataset / "report.json").read_bytes())
    raw = (dataset / "entity-histories.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["history_sha256"] or report["test_materialized"] is not False:
        raise ValueError("Shared history checksum or split contract failed")
    histories = [json.loads(line) for line in raw.splitlines() if line.strip()]
    results = (ROOT / "results").resolve()
    manifest_cache: dict[str, dict[str, Any]] = {}
    trace_cache: dict[tuple[str, str], dict[str, Any]] = {}
    output = []
    for history in histories:
        bundle_name, filename = history["source_bundle"], history["source_file"]
        bundle = (results / bundle_name).resolve()
        if bundle.parent != results:
            raise ValueError("Source bundle escaped results directory")
        if bundle_name not in manifest_cache:
            manifest_blob = (bundle / "manifest.json").read_bytes()
            expected = report["source_manifests_sha256"][bundle_name]
            if hashlib.sha256(manifest_blob).hexdigest() != expected:
                raise ValueError(f"Source manifest changed: {bundle_name}")
            manifest_cache[bundle_name] = json.loads(manifest_blob)
        manifest = manifest_cache[bundle_name]
        key = (bundle_name, filename)
        if key not in trace_cache:
            trace_path = (bundle / filename).resolve()
            if trace_path.parent != bundle or manifest["files"].get(filename) != history["source_sha256"]:
                raise ValueError(f"Source record lineage differs: {bundle_name}/{filename}")
            trace_blob = trace_path.read_bytes()
            if hashlib.sha256(trace_blob).hexdigest() != history["source_sha256"]:
                raise ValueError(f"Source record hash changed: {bundle_name}/{filename}")
            trace_cache[key] = json.loads(trace_blob)
        trace = trace_cache[key]
        windows = history.get("windows", [])
        if len(windows) != 3:
            raise ValueError("Expected three source windows per DKG history")
        all_paths: set[str] = set()
        total_counts = [0, 0, 0]
        observed_windows = 0
        for window in windows:
            frame = pointer_get(trace, window["source_pointer"])
            objects = frame.get("objects", []) if isinstance(frame, dict) else []
            matches = [obj for obj in objects if isinstance(obj, dict) and obj.get("uid") == history["target_entity_id"]]
            if len(matches) > 1:
                raise ValueError("Duplicate exact UID in one source frame")
            if not matches:
                continue
            observed_windows += 1
            paths, counts = structural_shape(matches[0])
            all_paths.update(paths)
            for index, count in enumerate(counts):
                total_counts[index] += count
        output.append({**history, "structural_paths": sorted(all_paths),
                       "structural_counts": [value / observed_windows if observed_windows else 0.0 for value in total_counts],
                       "structural_observed_windows": observed_windows})
    return output, report


class Classifier(nn.Module):
    def __init__(self, width: int, classes: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 128), nn.ELU(), nn.Dropout(0.25),
                                 nn.Linear(128, 64), nn.ELU(), nn.Dropout(0.20),
                                 nn.Linear(64, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def score(y: torch.Tensor, logits: torch.Tensor, classes: int) -> dict[str, Any]:
    pred = logits.argmax(1)
    cm = torch.zeros((classes, classes), dtype=torch.int64)
    for actual, guess in zip(y.tolist(), pred.tolist()):
        cm[actual, guess] += 1
    tp = cm.diag().float()
    precision = torch.nan_to_num(tp / cm.sum(0).float())
    recall = torch.nan_to_num(tp / cm.sum(1).float())
    f1 = torch.nan_to_num(2 * precision * recall / (precision + recall))
    present = cm.sum(1) > 0
    return {"rows": len(y), "accuracy": float((pred == y).float().mean()),
            "macro_precision_present_classes": float(precision[present].mean()),
            "macro_recall_present_classes": float(recall[present].mean()),
            "macro_f1_present_classes": float(f1[present].mean()),
            "class_support": cm.sum(1).tolist(), "confusion_matrix": cm.tolist()}


def fit(x: torch.Tensor, y: torch.Tensor, train: torch.Tensor, predict: torch.Tensor,
        class_count: int, seed: int) -> tuple[Classifier, torch.Tensor]:
    torch.manual_seed(seed)
    random.seed(seed)
    model = Classifier(x.shape[1], class_count)
    counts = torch.bincount(y[train], minlength=class_count).float()
    weights = torch.where(counts > 0, counts.clamp_min(1).rsqrt(), 0.0)
    weights = weights / weights[weights > 0].mean()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        order = train[torch.randperm(len(train), generator=generator)]
        for batch in order.split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch], weight=weights)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model, model(x[predict]).cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Immutable output exists: {args.output}")
    rows, source_report = load_shapes(args.dataset)
    train_rows = [row for row in rows if row["split"] == "train"]
    vocabulary = sorted({path for row in train_rows for path in row["structural_paths"]})
    if not vocabulary:
        raise ValueError("No Train structural spec paths were found")
    classes = sorted(source_report["classes"])
    class_to_id = {name: index for index, name in enumerate(classes)}
    feature_names = [f"spec_path:{name}" for name in vocabulary] + [
        "structural_observed_window_fraction", "mean_spec_object_count", "mean_spec_array_count",
        "mean_spec_scalar_count",
    ]
    x_rows = []
    for row in rows:
        path_set = set(row["structural_paths"])
        x_rows.append([float(name in path_set) for name in vocabulary] +
                      [row["structural_observed_windows"] / 3.0, *row["structural_counts"]])
    x = torch.tensor(x_rows, dtype=torch.float32)
    y = torch.tensor([class_to_id[row["target_entity_class"]] for row in rows], dtype=torch.long)
    train_idx = torch.tensor([i for i, row in enumerate(rows) if row["split"] == "train"])
    val_idx = torch.tensor([i for i, row in enumerate(rows) if row["split"] == "validation"])
    groups = sorted({rows[index]["group_id"] for index in train_idx.tolist()})
    split_entities: dict[str, set[str]] = {"train": set(), "validation": set()}
    for row in rows:
        split_entities[row["split"]].add(row["target_entity_id"])
    if split_entities["train"] & split_entities["validation"]:
        raise ValueError("Entity UID crosses the frozen Train/Validation split")
    group_counts = Counter(row["structural_observed_windows"] for row in rows)

    args.output.mkdir(parents=True)
    metrics = {"train_group_oof": [], "validation": []}
    checkpoints = []
    for seed in SEEDS:
        shuffled = groups.copy()
        random.Random(seed).shuffle(shuffled)
        fold_by_group = {group: fold for index, group in enumerate(shuffled) for fold in [index % FOLDS]}
        train_oof_logits: list[list[float] | None] = [None] * len(rows)
        for fold in range(FOLDS):
            held_groups = {group for group in groups if fold_by_group[group] == fold}
            held = torch.tensor([i for i in train_idx.tolist() if rows[i]["group_id"] in held_groups])
            fit_idx = torch.tensor([i for i in train_idx.tolist() if rows[i]["group_id"] not in held_groups])
            if {rows[i]["group_id"] for i in held.tolist()} & {rows[i]["group_id"] for i in fit_idx.tolist()}:
                raise ValueError("Group leakage in OOF training")
            model, logits = fit(x, y, fit_idx, held, len(classes), seed * 10 + fold)
            for index, logit in zip(held.tolist(), logits):
                train_oof_logits[index] = logit.tolist()
            checkpoint = args.output / f"seed{seed}-oof-fold{fold}.pt"
            torch.save({"state_dict": model.state_dict(), "class_names": classes, "feature_names": feature_names,
                        "seed": seed, "fold": fold, "train_groups": sorted(set(groups) - held_groups),
                        "history_sha256": source_report["history_sha256"]}, checkpoint)
            checkpoints.append({"file": checkpoint.name, "sha256": sha(checkpoint)})
        model, val_logits = fit(x, y, train_idx, val_idx, len(classes), seed * 10 + 9)
        val_checkpoint = args.output / f"seed{seed}-train-only-validation.pt"
        torch.save({"state_dict": model.state_dict(), "class_names": classes, "feature_names": feature_names,
                    "seed": seed, "history_sha256": source_report["history_sha256"]}, val_checkpoint)
        checkpoints.append({"file": val_checkpoint.name, "sha256": sha(val_checkpoint)})
        oof_idx = torch.tensor(train_idx.tolist())
        oof_logits_tensor = torch.tensor([train_oof_logits[i] for i in oof_idx.tolist()])
        metrics["train_group_oof"].append({"seed": seed, **score(y[oof_idx], oof_logits_tensor, len(classes))})
        metrics["validation"].append({"seed": seed, **score(y[val_idx], val_logits, len(classes))})

    predicted_rows = []
    for i, row in enumerate(rows):
        for seed in SEEDS:
            # Preserve per-seed Validation logits; Train rows get the corresponding OOF logits.
            metric = metrics
            predicted_rows.append({"seed": seed, "split": row["split"], "group_id": row["group_id"],
                                   "entity_id": row["target_entity_id"], "entity_class": row["target_entity_class"],
                                   "prediction_time": row["prediction_time"],
                                   "structural_observed_windows": row["structural_observed_windows"]})
    with (args.output / "feature-coverage.json").open("w", encoding="utf-8") as stream:
        json.dump({"train_vocabulary_size": len(vocabulary), "structurally_observed_windows_by_history_count": dict(group_counts),
                   "vocabulary": vocabulary}, stream, indent=2)
    run_report = {
        "artifact": "GNN0 DKG structure-only adapter",
        "status": "development_proxy_adapter",
        "dataset": args.dataset.relative_to(ROOT).as_posix() if args.dataset.is_relative_to(ROOT) else str(args.dataset),
        "history_sha256": source_report["history_sha256"],
        "records": {"train": len(train_idx), "validation": len(val_idx), "classes": len(classes),
                    "unique_train_groups": len(groups), "structural_vocabulary_size": len(vocabulary)},
        "features": "presence of source spec key paths and aggregate schema-shape counts only; no kind, name, UID, labels, source metadata values, intervention/outcome or telemetry mask",
        "validation_policy": "frozen group split; train vocabulary only; Train OOF by group; Validation fit on Train only",
        "coverage": {str(k): v for k, v in sorted(group_counts.items())},
        "train_group_oof_metrics_by_seed": metrics["train_group_oof"],
        "validation_metrics_by_seed": metrics["validation"],
        "mean_validation_accuracy": sum(row["accuracy"] for row in metrics["validation"]) / len(SEEDS),
        "mean_validation_macro_f1": sum(row["macro_f1_present_classes"] for row in metrics["validation"]) / len(SEEDS),
        "checkpoints": checkpoints,
        "test_materialized": False,
        "label_basis": "source DKG target_entity_class; class type only, not fault/root ground truth",
        "limitations": ["This structure-only adapter is not the frozen GNN0 V8 checkpoint.",
                        "Validation and root labels remain development evidence; use source-confirmed type when available.",
                        "Classes with unsupported source schemas must abstain; do not backfill with class-name features."],
    }
    (args.output / "report.json").write_text(json.dumps(run_report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "lineage.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["split", "group_id", "target_entity_id", "target_entity_class", "prediction_time", "structural_observed_windows"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)
    print(json.dumps({"output": str(args.output), "classes": len(classes), "feature_count": len(feature_names),
                      "structural_coverage_counts": dict(group_counts),
                      "mean_validation_accuracy": run_report["mean_validation_accuracy"],
                      "mean_validation_macro_f1": run_report["mean_validation_macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
