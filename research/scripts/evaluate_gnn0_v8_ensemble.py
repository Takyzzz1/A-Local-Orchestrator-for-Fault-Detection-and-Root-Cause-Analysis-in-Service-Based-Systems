"""Evaluate an equal-weight ensemble of the three frozen GNN0 V8 weighted checkpoints."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from logrca.training.gnn0_mlp import (  # noqa: E402
    FEATURE_STATES, _MLP, _class_metrics, _group_bootstrap_intervals, _sha256_file,
)


def matrix(table, field):
    values = table[field].combine_chunks()
    return values.values.to_numpy(zero_copy_only=False).reshape(len(values), values.type.list_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    parent = ROOT / "results"
    baseline = parent / "gnn0-development-v8"
    config = json.loads((baseline / "config.json").read_bytes())
    classes = config["class_selection"]["selected_classes"]
    data = ROOT / "data/processed/gnn0-dev-tensors-v8"
    baseline_metrics = json.loads((baseline / "metrics.json").read_bytes())
    input_hashes = {name: _sha256_file(data / name) for name in (
        "dataset_manifest.json", "features.parquet", "targets.parquet", "groups.parquet",
    )}
    if any(digest != baseline_metrics["source_checksums"][name] for name, digest in input_hashes.items()):
        raise ValueError("Frozen GNN0 tensor inputs changed")
    filters = [("split", "=", "validation")]
    features = pq.read_table(data / "features.parquet", filters=filters)
    targets = pq.read_table(data / "targets.parquet", filters=filters)
    groups = pq.read_table(data / "groups.parquet", filters=filters)
    ids = features["entity_id"].to_pylist()
    if ids != targets["entity_id"].to_pylist() or ids != groups["entity_id"].to_pylist():
        raise ValueError("Validation features and labels are misaligned")
    labels = np.asarray(targets["class_name"].to_pylist())
    masks = matrix(features, "feature_value_mask").astype(bool)
    counts = matrix(features, "feature_state_counts")
    values = matrix(features, "feature_values")
    keep = np.isin(labels, classes) & (masks.any(axis=1) | (counts.sum(axis=1) > 0))
    masks, counts, values = masks[keep], counts[keep], values[keep]
    y = np.array([classes.index(name) for name in labels[keep]])
    states = counts.reshape(len(counts), -1, len(FEATURE_STATES)).astype(np.float32)
    totals = states.sum(axis=2, keepdims=True)
    proportions = np.divide(states, totals, out=np.zeros_like(states), where=totals > 0)
    probabilities, individual = [], {}
    for suffix in ("", "-seed1306", "-seed1307"):
        location = parent / ("gnn0-development-v8" + suffix)
        info = json.loads((location / "metrics.json").read_bytes())
        run = next(row for row in info["runs"] if row["run_name"] == "class_weighted_cross_entropy")
        path = location / run["checkpoint"]
        digest = _sha256_file(path)
        manifest = json.loads((location / "run_manifest.json").read_bytes())
        if digest != manifest["artifacts_sha256"]["checkpoints"][path.name]:
            raise ValueError("Checkpoint checksum differs")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["class_names"] != classes:
            raise ValueError("Frozen checkpoint class order differs")
        scaler = checkpoint["preprocessing"]
        normal = np.where(masks, (values - scaler["mean"]) / scaler["scale"], 0).astype(np.float32)
        x = torch.from_numpy(np.column_stack((normal, masks, proportions.reshape(len(states), -1))))
        model = _MLP(checkpoint["input_dimension"], len(classes)).eval()
        model.load_state_dict(checkpoint["model_state_dict"])
        with torch.inference_mode():
            scores = model(x).softmax(dim=1).numpy()
        summary, _ = _class_metrics(y, scores.argmax(axis=1), len(classes))
        if abs(summary["macro_f1"] - run["validation_metrics"]["macro_f1"]) > 1e-8:
            raise ValueError("Frozen checkpoint did not reproduce its Validation macro-F1")
        individual[str(info["seed"])] = {"checkpoint_sha256": digest, "macro_f1": summary["macro_f1"]}
        probabilities.append(scores)
    prediction = np.mean(probabilities, axis=0).argmax(axis=1)
    ensemble, confusion = _class_metrics(y, prediction, len(classes))
    interval, group_count = _group_bootstrap_intervals(
        y, prediction, np.asarray(groups["group_id"].to_pylist())[keep], len(classes), 1305,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(json.dumps({
        "validation_rows": len(y), "test_materialized": False, "strategy": "equal probability average",
        "classes": classes, "individual": individual, "ensemble": ensemble,
        "source_checksums": input_hashes, "validation_groups": group_count, "group_bootstrap_95_ci": interval,
        "confusion_matrix": confusion.tolist(),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Validation ensemble macro-F1: {ensemble['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
