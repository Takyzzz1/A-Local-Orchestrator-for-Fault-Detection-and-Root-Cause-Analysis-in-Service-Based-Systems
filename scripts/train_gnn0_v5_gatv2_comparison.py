from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from logrca.preprocessing.gnn0_tensorize import verify_training_bundle_outputs
from logrca.training.gnn0_mlp import _group_bootstrap_intervals
from train_gnn0_unified_v3 import (
    TrainingData,
    _fixed_matrix,
    class_coverage,
    classes_with_split_support,
    train_run,
)

TENSOR_BUNDLE_NAME = "gnn0-dev-tensors-v5"
REFERENCE_TRAINING_NAME = "gnn0-development-v5"
OUTPUT_DIR_NAME = "gnn0-gatv2-comparison-v5"
SEED = 1305
MAX_EPOCHS = 100
PATIENCE = 15
TRAIN_FEATURED_MINIMUM = 20
VALIDATION_FEATURED_MINIMUM = 15
TRAIN_GROUP_MINIMUM = 20
VALIDATION_GROUP_MINIMUM = 10


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def self_loop_edges(node_count: int) -> np.ndarray:
    if node_count < 0:
        raise ValueError("node_count must be non-negative")
    nodes = np.arange(node_count, dtype=np.int64)
    return np.vstack((nodes, nodes))


def _load_training_data(
    tensor_path: Path,
    training_config_path: Path,
) -> tuple[TrainingData, dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    tensor_metrics = verify_training_bundle_outputs(
        tensor_path, "LogRCA-GNN0-development-tensors-v5"
    )
    if tensor_metrics["counts"]["graph_edges_used_for_training"] != 0:
        raise ValueError("V5 tensor unexpectedly declares graph edges used for training")
    config = json.loads(training_config_path.read_text(encoding="utf-8"))
    reference_metrics = json.loads(
        (training_config_path.parent / "metrics.json").read_text(encoding="utf-8")
    )
    if config.get("dataset") != TENSOR_BUNDLE_NAME:
        raise ValueError("reference MLP run uses a different tensor bundle")
    selection = config["class_selection"]
    expected_floors = {
        "train_featured_entities_minimum": TRAIN_FEATURED_MINIMUM,
        "validation_featured_entities_minimum": VALIDATION_FEATURED_MINIMUM,
        "train_groups_minimum": TRAIN_GROUP_MINIMUM,
        "validation_groups_minimum": VALIDATION_GROUP_MINIMUM,
    }
    if any(selection.get(key) != value for key, value in expected_floors.items()):
        raise ValueError("reference MLP run uses different class eligibility floors")
    selected_classes = selection["selected_classes"]
    if not selected_classes or len(selected_classes) != len(set(selected_classes)):
        raise ValueError("reference MLP class cohort is empty or contains duplicates")

    feature_names = json.loads(
        (tensor_path / "feature-spec.json").read_text(encoding="utf-8")
    )["feature_names"]
    feature_table = pq.read_table(
        tensor_path / "features.parquet",
        columns=[
            "entity_id",
            "split",
            "feature_values",
            "feature_value_mask",
            "feature_state_counts",
        ],
    )
    target_table = pq.read_table(
        tensor_path / "targets.parquet",
        columns=["entity_id", "split", "class_id", "class_name"],
    )
    group_table = pq.read_table(
        tensor_path / "groups.parquet",
        columns=["entity_id", "split", "group_id"],
    )
    entity_ids = np.asarray(feature_table["entity_id"].to_pylist())
    splits = np.asarray(feature_table["split"].to_pylist())
    class_ids = target_table["class_id"].to_numpy().astype(np.int32)
    source_class_names = np.asarray(target_table["class_name"].to_pylist())
    groups = np.asarray(group_table["group_id"].to_pylist())
    if not (
        np.array_equal(entity_ids, target_table["entity_id"].to_pylist())
        and np.array_equal(entity_ids, group_table["entity_id"].to_pylist())
        and np.array_equal(splits, target_table["split"].to_pylist())
        and np.array_equal(splits, group_table["split"].to_pylist())
    ):
        raise ValueError("V5 feature, target, and group rows are not aligned")
    if set(splits.tolist()) != {"train", "validation"}:
        raise ValueError("GATv2 comparison accepts Train/Validation rows only")

    values = _fixed_matrix(
        feature_table["feature_values"], len(entity_ids), np.dtype(np.float32)
    )
    masks = _fixed_matrix(
        feature_table["feature_value_mask"], len(entity_ids), np.dtype(np.bool_)
    )
    states = _fixed_matrix(
        feature_table["feature_state_counts"], len(entity_ids), np.dtype(np.uint32)
    )
    feature_available = masks.any(axis=1) | (
        states.reshape(len(states), -1, 4)[:, :, 1:].sum(axis=(1, 2)) > 0
    )
    numeric_available = masks.any(axis=1)
    selected_class_mask = np.isin(source_class_names, selected_classes)
    available_selected = selected_class_mask & feature_available
    label_index = {name: index for index, name in enumerate(selected_classes)}
    labels = np.asarray(
        [label_index.get(name, -1) for name in source_class_names], dtype=np.int64
    )
    selected_rows = (labels >= 0) & feature_available
    train_rows = selected_rows & (splits == "train")
    validation_rows = selected_rows & (splits == "validation")
    if (
        int(train_rows.sum()) != reference_metrics["train_rows"]
        or int(validation_rows.sum()) != reference_metrics["validation_rows"]
        or reference_metrics["classes"] != selected_classes
    ):
        raise ValueError("V5 selected rows differ from the reference MLP cohort")
    for name in selected_classes:
        class_rows = source_class_names == name
        train_class = class_rows & available_selected & (splits == "train")
        validation_class = class_rows & available_selected & (splits == "validation")
        if (
            int(train_class.sum()) < TRAIN_FEATURED_MINIMUM
            or int(validation_class.sum()) < VALIDATION_FEATURED_MINIMUM
            or len(set(groups[train_class].tolist())) < TRAIN_GROUP_MINIMUM
            or len(set(groups[validation_class].tolist()))
            < VALIDATION_GROUP_MINIMUM
        ):
            raise ValueError(f"V5 class no longer meets its frozen support floor: {name}")
    if set(groups[splits == "train"]) & set(groups[splits == "validation"]):
        raise ValueError("V5 Train and Validation groups overlap")

    official_ids = sorted(set(class_ids.tolist()))
    strict_ids = [
        class_id
        for class_id in official_ids
        if source_class_names[np.flatnonzero(class_ids == class_id)[0]]
        in selected_classes
    ]
    numeric_ids = classes_with_split_support(
        class_ids, splits, numeric_available
    )
    feature_ids = classes_with_split_support(
        class_ids, splits, feature_available
    )
    coverage = class_coverage(
        class_ids,
        source_class_names,
        splits,
        groups,
        feature_available,
        numeric_available,
        strict_ids,
        numeric_ids,
        feature_ids,
    )
    feature_spec = json.loads(
        (tensor_path / "feature-spec.json").read_text(encoding="utf-8")
    )
    tensor_manifest = json.loads(
        (tensor_path / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    graph_report = {
        "edge_policy": (
            "V5 relation candidates were not admitted as adjacency; self-loops only."
        ),
        "validated_static_edges_by_split": {"train": 0, "validation": 0},
        "connectivity_by_split": {
            split: {
                "nodes": int(np.count_nonzero(splits == split)),
                "edges": 0,
                "isolated_nodes": int(np.count_nonzero(splits == split)),
                "connected_components": int(np.count_nonzero(splits == split)),
                "largest_component_nodes": 1,
            }
            for split in ("train", "validation")
        },
        "test_access": tensor_metrics["test_access"],
    }
    data: TrainingData = {
        "entity_ids": entity_ids,
        "splits": splits,
        "groups": groups,
        "values": values,
        "masks": masks,
        "states": states,
        "available": feature_available,
        "labels": labels,
        "selected": selected_rows,
        "class_names": list(selected_classes),
        "strict_support_shortfalls": {},
        "class_coverage": coverage,
        "strict_class_names": list(selected_classes),
        "cohort": "frozen-v5-mlp-class-cohort",
        "group_split_overlap": 0,
        "data_manifest_sha256": _sha256_file(tensor_path / "dataset_manifest.json"),
        "graph_manifest_sha256": "",
        "graph_report": graph_report,
    }
    edges = {
        split: self_loop_edges(int(np.count_nonzero(splits == split)))
        for split in ("train", "validation")
    }
    if values.shape[1] != len(feature_names) * 2 or feature_spec.get(
        "feature_names"
    ) != feature_names:
        raise ValueError("V5 feature width differs from its feature specification")
    return data, edges, tensor_manifest, tensor_metrics


def run(
    project_root: Path = ROOT,
    output_dir_name: str = OUTPUT_DIR_NAME,
    epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> dict[str, Any]:
    tensor_path = project_root / "data" / "processed" / TENSOR_BUNDLE_NAME
    reference_path = project_root / "results" / REFERENCE_TRAINING_NAME
    output_path = project_root / "results" / output_dir_name
    staging_path = output_path.with_name(output_path.name + ".staging")
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(
            f"refusing to overwrite GATv2 comparison output: {output_path}"
        )
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive")

    data, edges, tensor_manifest, tensor_metrics = _load_training_data(
        tensor_path, reference_path / "config.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path.mkdir()
    try:
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        results = train_run(
            data,
            edges,
            staging_path,
            (SEED,),
            epochs,
            patience,
            "cpu",
            "full",
            ("gatv2_static_edges", "mlp_feature_only"),
        )
        for run_result in results.values():
            if not isinstance(run_result, dict):
                raise TypeError("GATv2 training returned an invalid run record")
            logits_path = staging_path / str(
                run_result["validation_raw_logits_file"]
            )
            logits = pq.read_table(
                logits_path,
                columns=[
                    "group_id",
                    "label_index",
                    "predicted_index",
                ],
            ).to_pydict()
            intervals, group_count = _group_bootstrap_intervals(
                np.asarray(logits["label_index"], dtype=np.int64),
                np.asarray(logits["predicted_index"], dtype=np.int64),
                np.asarray(logits["group_id"]),
                len(data["class_names"]),
                SEED,
            )
            run_result["validation"]["group_bootstrap_95_ci"] = intervals
            run_result["validation"]["validation_groups"] = group_count
        summary_path = staging_path / "summary.json"
        summary_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        protocol = {
            "dataset_id": "LogRCA-GNN0-GATv2-comparison-v5",
            "tensor_bundle": TENSOR_BUNDLE_NAME,
            "reference_mlp_result": REFERENCE_TRAINING_NAME,
            "source_dataset_id": tensor_metrics["source_dataset_id"],
            "train_rows": tensor_metrics["counts"]["train_entities"],
            "validation_rows": tensor_metrics["counts"]["validation_entities"],
            "selected_classes": data["class_names"],
            "selected_train_rows": int(
                np.count_nonzero(data["selected"] & (data["splits"] == "train"))
            ),
            "selected_validation_rows": int(
                np.count_nonzero(
                    data["selected"] & (data["splits"] == "validation")
                )
            ),
            "test_rows": 0,
            "test_access": "none; V5 tensor contains Train and Validation only",
            "seed": SEED,
            "epochs": epochs,
            "early_stopping_patience": patience,
            "feature_view": "Train-fitted values, masks, and state counts",
            "feature_width": int(data["values"].shape[1]),
            "comparison": (
                "GATv2 and MLP use the same V5 tensor, frozen 19-class cohort, "
                "split, encoding, seed, loss objectives, and Validation selection; "
                "the encoder architecture differs."
            ),
            "adjacency": (
                "Self-loops only. No relation candidate was used; cross-entity "
                "message passing and graph-gain claims are not evaluated."
            ),
            "candidate_relations_in_tensor": tensor_metrics["counts"]["graph_edges"],
            "relation_edges_used_for_training": 0,
            "training_configuration": {
                "optimizer": "AdamW",
                "learning_rate": 0.003,
                "weight_decay": 0.01,
                "losses": ["cross_entropy", "class_weighted"],
                "batching": "full Train graph per optimizer step",
            },
            "tensor_manifest_sha256": _sha256_file(
                tensor_path / "dataset_manifest.json"
            ),
            "tensor_output_sha256": tensor_manifest["output_sha256"],
        }
        protocol_path = staging_path / "protocol.json"
        protocol_path.write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        reference_manifest = json.loads(
            (reference_path / "run_manifest.json").read_text(encoding="utf-8")
        )
        input_manifest = {
            "tensor_dataset_manifest_sha256": _sha256_file(
                tensor_path / "dataset_manifest.json"
            ),
            "tensor_output_sha256": tensor_manifest["output_sha256"],
            "reference_mlp_run_manifest_sha256": _sha256_file(
                reference_path / "run_manifest.json"
            ),
            "reference_mlp_artifacts_sha256": reference_manifest["artifacts_sha256"],
        }
        artifact_hashes = {
            path.name: _sha256_file(path)
            for path in sorted(staging_path.iterdir())
            if path.is_file()
        }
        output_manifest = {
            "dataset_id": protocol["dataset_id"],
            "inputs": input_manifest,
            "artifacts_sha256": artifact_hashes,
        }
        (staging_path / "manifest.json").write_text(
            json.dumps(output_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for filename, expected_hash in artifact_hashes.items():
            if _sha256_file(staging_path / filename) != expected_hash:
                raise ValueError(f"GATv2 comparison output checksum mismatch: {filename}")
        os.replace(staging_path, output_path)
    except Exception:
        shutil.rmtree(staging_path, ignore_errors=True)
        raise
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare GATv2 and MLP on the identical verified V5 cohort."
    )
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--output-dir", default=OUTPUT_DIR_NAME)
    args = parser.parse_args()
    print(
        json.dumps(
            run(output_dir_name=args.output_dir, epochs=args.epochs, patience=args.patience),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
