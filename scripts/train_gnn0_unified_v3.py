"""Shared GNN0 training utilities and V5 development runner."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/processed/gnn0-dev-tensors-v5"
DEFAULT_GRAPH = ROOT / "results/gnn0-unified-v3-graph-v4"
DEFAULT_OUTPUT = ROOT / "results/gnn0-unified-v5-training-v1"
SEEDS = (1305, 1306)
FEATURE_VIEWS = ("full", "values_only", "availability_only")
ARCHITECTURES = (
    "gatv2_static_edges",
    "mlp_feature_only",
    "mlp_gatv2_embedding_fusion",
)


class TrainingData(TypedDict):
    entity_ids: np.ndarray
    splits: np.ndarray
    groups: np.ndarray
    values: np.ndarray
    masks: np.ndarray
    states: np.ndarray
    available: np.ndarray
    labels: np.ndarray
    selected: np.ndarray
    class_names: list[str]
    strict_support_shortfalls: dict[str, dict[str, int]]
    class_coverage: list[dict[str, Any]]
    strict_class_names: list[str]
    cohort: str
    data_manifest_sha256: str
    graph_manifest_sha256: str
    graph_report: dict[str, Any]


class GATv2(nn.Module):
    def __init__(self, width: int, classes: int, heads: int = 2, channels: int = 16) -> None:
        super().__init__()
        self.heads = heads
        self.channels = channels
        hidden = heads * channels
        self.left = nn.Linear(width, hidden)
        self.right = nn.Linear(width, hidden)
        self.attention = nn.Parameter(torch.empty(heads, channels))
        nn.init.xavier_uniform_(self.attention)
        self.normalization = nn.LayerNorm(hidden)
        self.classifier = nn.Linear(hidden, classes)

    def encode(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        source, target = edge_index
        left = self.left(features).view(-1, self.heads, self.channels)
        right = self.right(features).view_as(left)
        scores = (
            F.leaky_relu(left[source] + right[target], 0.2) * self.attention
        ).sum(-1)
        destination = target[:, None].expand_as(scores)
        max_score = scores.new_full((len(features), self.heads), -torch.inf)
        max_score.scatter_reduce_(0, destination, scores.detach(), reduce="amax")
        exponentials = (scores - max_score[target]).exp()
        denominator = torch.zeros_like(max_score).scatter_add_(
            0, destination, exponentials
        )
        attention = F.dropout(
            exponentials / denominator[target], 0.1, self.training
        )
        messages = attention[..., None] * left[source]
        aggregated = torch.zeros_like(left).index_add_(0, target, messages)
        hidden = F.elu(
            self.normalization((aggregated + right).flatten(1))
        )
        return F.dropout(hidden, 0.2, self.training)

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(features, edge_index))


class FeatureMLP(nn.Module):
    def __init__(self, width: int, classes: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 64),
            nn.LayerNorm(64),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(64, classes),
        )

    def encode(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        del edge_index
        return self.layers[:-1](features)

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.layers[-1](self.encode(features, edge_index))


class MLPGraphEmbeddingFusion(nn.Module):
    """Fuse matched MLP and GATv2 representations for one GNN0 task only."""

    def __init__(self, width: int, classes: int) -> None:
        super().__init__()
        self.mlp = FeatureMLP(width, classes)
        self.gatv2 = GATv2(width, classes)
        self.fusion = nn.Sequential(
            nn.Linear(64 + self.gatv2.heads * self.gatv2.channels, 64),
            nn.LayerNorm(64),
            nn.ELU(),
            nn.Dropout(0.2),
        )
        self.classifier = nn.Linear(64, classes)

    def encode(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.fusion(
            torch.cat(
                (self.mlp.encode(features, edge_index), self.gatv2.encode(features, edge_index)),
                dim=1,
            )
        )

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(features, edge_index))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fixed_matrix(
    column: pa.ChunkedArray, row_count: int, dtype: np.dtype
) -> np.ndarray:
    fixed = column.combine_chunks()
    width = fixed.type.list_size
    values = fixed.values.to_numpy(zero_copy_only=False)
    return np.asarray(values, dtype=dtype).reshape(row_count, width)


def encode_features(
    values: np.ndarray,
    masks: np.ndarray,
    state_counts: np.ndarray,
    train_rows: np.ndarray,
    feature_view: str = "full",
) -> tuple[np.ndarray, dict[str, Any]]:
    if feature_view not in FEATURE_VIEWS:
        raise ValueError(f"Unsupported feature view: {feature_view}")
    if values.shape != masks.shape or values.shape[0] != len(train_rows):
        raise ValueError("Feature values, masks, and split rows are misaligned")
    if state_counts.shape[0] != len(train_rows) or state_counts.shape[1] % 4:
        raise ValueError("Feature state counts have an invalid shape")
    if np.any(masks & ~np.isfinite(values)):
        raise ValueError("Observed feature values must be finite")

    value_width = values.shape[1]
    center = np.zeros(value_width, dtype=np.float32)
    scale = np.ones(value_width, dtype=np.float32)
    for column in range(value_width):
        observed = values[train_rows, column][masks[train_rows, column]]
        if observed.size:
            center[column] = observed.mean()
            scale[column] = max(float(observed.std()), 0.05)
    normalized_values = np.zeros(values.shape, dtype=np.float32)
    transformed_values = np.clip((values - center) / scale, -10, 10)
    normalized_values[masks] = transformed_values[masks]

    log_states = np.log1p(state_counts).astype(np.float32)
    state_center = log_states[train_rows].mean(axis=0)
    state_scale = np.maximum(log_states[train_rows].std(axis=0), 0.05)
    normalized_states = np.clip((log_states - state_center) / state_scale, -10, 10)
    availability_features = np.concatenate(
        (masks.astype(np.float32), normalized_states), axis=1
    )
    if feature_view == "full":
        encoded = np.concatenate((normalized_values, availability_features), axis=1)
    elif feature_view == "values_only":
        encoded = normalized_values
    else:
        encoded = availability_features
    normalization = {
        "feature_view": feature_view,
        "value_center": center.tolist(),
        "value_scale": scale.tolist(),
        "state_center": state_center.tolist(),
        "state_scale": state_scale.tolist(),
    }
    return encoded, normalization


def eligible_classes(
    class_ids: np.ndarray,
    class_names: np.ndarray,
    splits: np.ndarray,
    groups: np.ndarray,
    available: np.ndarray,
) -> tuple[list[int], dict[str, dict[str, int]]]:
    id_to_name: dict[int, str] = {}
    for class_id, class_name in zip(class_ids, class_names):
        previous = id_to_name.setdefault(int(class_id), str(class_name))
        if previous != class_name:
            raise ValueError("A class ID maps to multiple class names")

    selected: list[int] = []
    excluded: dict[str, dict[str, int]] = {}
    for class_id in sorted(id_to_name):
        support: dict[str, int] = {}
        group_support: dict[str, int] = {}
        for split in ("train", "validation"):
            rows = (
                (class_ids == class_id)
                & (splits == split)
                & available
            )
            support[split] = int(rows.sum())
            group_support[split] = len(set(groups[rows].tolist()))
        if (
            support["train"] >= 3
            and support["validation"] >= 2
            and group_support["train"] >= 2
            and group_support["validation"] >= 2
        ):
            selected.append(class_id)
        else:
            excluded[id_to_name[class_id]] = {
                "train_feature_backed_entities": support["train"],
                "validation_feature_backed_entities": support["validation"],
                "train_groups": group_support["train"],
                "validation_groups": group_support["validation"],
            }
    if len(selected) < 2:
        raise ValueError("Fewer than two classes meet development support floors")
    return selected, excluded


def classes_with_split_support(
    class_ids: np.ndarray,
    splits: np.ndarray,
    available: np.ndarray,
) -> list[int]:
    return [
        int(class_id)
        for class_id in sorted(np.unique(class_ids).tolist())
        if np.any((class_ids == class_id) & (splits == "train") & available)
        and np.any((class_ids == class_id) & (splits == "validation") & available)
    ]


def class_coverage(
    class_ids: np.ndarray,
    class_names: np.ndarray,
    splits: np.ndarray,
    groups: np.ndarray,
    feature_available: np.ndarray,
    numeric_available: np.ndarray,
    strict_ids: list[int],
    numeric_ids: list[int],
    feature_ids: list[int],
) -> list[dict[str, Any]]:
    rows = []
    id_to_name: dict[int, str] = {}
    for class_id, class_name in zip(class_ids, class_names):
        previous = id_to_name.setdefault(int(class_id), str(class_name))
        if previous != class_name:
            raise ValueError("A class ID maps to multiple class names")
    for class_id, class_name in sorted(id_to_name.items()):
        record: dict[str, Any] = {
            "class_id": class_id,
            "class_name": class_name,
            "strictly_qualified": class_id in strict_ids,
            "numeric_supported_both_splits": class_id in numeric_ids,
            "feature_supported_both_splits": class_id in feature_ids,
        }
        for split in ("train", "validation"):
            labeled = (class_ids == class_id) & (splits == split)
            featured = labeled & feature_available
            numeric = labeled & numeric_available
            record[f"{split}_labeled_entities"] = int(labeled.sum())
            record[f"{split}_feature_backed_entities"] = int(featured.sum())
            record[f"{split}_feature_backed_groups"] = len(
                set(groups[featured].tolist())
            )
            record[f"{split}_numeric_entities"] = int(numeric.sum())
            record[f"{split}_numeric_groups"] = len(set(groups[numeric].tolist()))
        rows.append(record)
    return rows


def split_edges(graph_dir: Path, split: str, expected_nodes: np.ndarray) -> np.ndarray:
    path = graph_dir / f"{split}-adjacency.npz"
    with np.load(path, allow_pickle=False) as archive:
        node_indices = archive["node_indices"]
        edge_index = archive["edge_index"]
    if not np.array_equal(node_indices, expected_nodes):
        raise ValueError(f"{split} adjacency node order differs from tensor rows")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"{split} edge index must have shape (2, edge_count)")
    if edge_index.size and edge_index.min() < 0:
        raise ValueError(f"{split} adjacency contains a negative endpoint")
    mapping_size = max(
        int(expected_nodes.max()) + 1 if expected_nodes.size else 0,
        int(edge_index.max()) + 1 if edge_index.size else 0,
    )
    global_to_local = np.full(mapping_size, -1, dtype=np.int64)
    global_to_local[expected_nodes] = np.arange(len(expected_nodes))
    local_edges = global_to_local[edge_index]
    if np.any(local_edges < 0):
        raise ValueError(f"{split} adjacency contains an endpoint outside its split")
    pairs = np.unique(np.sort(local_edges.T, axis=1), axis=0)
    loops = np.arange(len(expected_nodes), dtype=np.int64)
    directed = np.column_stack(
        (
            np.concatenate((pairs[:, 0], pairs[:, 1], loops)),
            np.concatenate((pairs[:, 1], pairs[:, 0], loops)),
        )
    )
    return directed.T.copy()


def classification_metrics(
    truth: np.ndarray, prediction: np.ndarray, class_names: list[str]
) -> dict[str, object]:
    count = len(class_names)
    matrix = np.zeros((count, count), dtype=np.int64)
    np.add.at(matrix, (truth, prediction), 1)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    recall = np.divide(true_positive, support, out=np.zeros(count), where=support > 0)
    precision = np.divide(
        true_positive, predicted, out=np.zeros(count), where=predicted > 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(count),
        where=(precision + recall) > 0,
    )
    return {
        "accuracy": float(true_positive.sum() / max(1, support.sum())),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index, name in enumerate(class_names)
        },
        "confusion_matrix": matrix.tolist(),
    }


def edge_supervision_coverage(
    data: TrainingData, edges: dict[str, np.ndarray]
) -> dict[str, dict[str, int]]:
    coverage = {}
    for split in ("train", "validation"):
        global_rows = np.flatnonzero(data["splits"] == split)
        selected = data["selected"][global_rows]
        pairs = edges[split].T
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        incident = np.unique(pairs) if pairs.size else np.empty(0, dtype=np.int64)
        touching = (
            int(np.count_nonzero(selected[pairs].any(axis=1)))
            if pairs.size
            else 0
        )
        coverage[split] = {
            "eligible_target_nodes": int(selected.sum()),
            "eligible_target_nodes_incident_to_static_edges": int(
                selected[incident].sum()
            ),
            "static_edge_pairs_touching_eligible_targets": touching,
        }
    return coverage


def export_validation_logits(
    *,
    model: nn.Module,
    stage: dict[str, torch.Tensor | np.ndarray],
    data: TrainingData,
    validation_rows: np.ndarray,
    class_names: list[str],
    output: Path,
    stem: str,
) -> str:
    """Persist pre-softmax logits for audit, never as a fusion-fitting table.

    The table contains only original Validation rows. It is an evaluation export;
    a later fusion trainer must use grouped Train OOF logits for fitting.
    """
    selected = stage["selected"]
    if not isinstance(selected, torch.Tensor):
        raise TypeError("Validation selection mask must be a tensor")
    features = stage["features"]
    edges = stage["edges"]
    labels = stage["labels"]
    if not all(isinstance(value, torch.Tensor) for value in (features, edges, labels)):
        raise TypeError("Validation stage tensors are required for logits export")
    model.eval()
    with torch.no_grad():
        logits = model(features, edges)[selected].detach().cpu().numpy().astype(np.float32)
        label_index = labels[selected].detach().cpu().numpy().astype(np.int32)
    row_indices = validation_rows[selected.detach().cpu().numpy()]
    if logits.shape != (len(row_indices), len(class_names)):
        raise ValueError("Validation logits do not match selected rows or class order")
    table = pa.table(
        {
            "entity_id": pa.array(data["entity_ids"][row_indices].tolist()),
            "split": pa.array(["validation"] * len(row_indices)),
            "group_id": pa.array(data["groups"][row_indices].tolist()),
            "label_index": pa.array(label_index),
            "predicted_index": pa.array(logits.argmax(axis=1).astype(np.int32)),
            "raw_logits": pa.array(logits.tolist(), type=pa.list_(pa.float32(), len(class_names))),
        }
    )
    path = output / f"{stem}-validation-logits.parquet"
    pq.write_table(table, path, compression="zstd")
    return path.name


def load_inputs(
    data_dir: Path, graph_dir: Path, cohort: str = "qualified"
) -> tuple[TrainingData, dict[str, np.ndarray]]:
    if cohort not in {"qualified", "numeric", "feature-backed"}:
        raise ValueError(f"Unsupported training cohort: {cohort}")
    data_manifest = json.loads(
        (data_dir / "dataset_manifest.json").read_text(encoding="utf-8-sig")
    )
    for name in (
        "features.parquet",
        "targets.parquet",
        "groups.parquet",
        "feature-spec.json",
    ):
        expected = data_manifest["output_sha256"].get(name)
        if not expected or sha256(data_dir / name) != expected:
            raise ValueError(f"Tensor checksum mismatch: {name}")

    graph_manifest = json.loads(
        (graph_dir / "manifest.json").read_text(encoding="utf-8-sig")
    )
    for name, expected in graph_manifest["sha256"].items():
        if not (graph_dir / name).is_file() or sha256(graph_dir / name) != expected:
            raise ValueError(f"Graph checksum mismatch: {name}")
    graph_report = json.loads(
        (graph_dir / "graph-report.json").read_text(encoding="utf-8-sig")
    )
    data_version = data_manifest.get("dataset_id", "").rsplit("-v", 1)[-1]
    expected_test_access = f"none; tensor V{data_version} contains Train and Validation only"
    if graph_report.get("test_access") != expected_test_access:
        raise ValueError("Graph artifact does not declare the locked Train/Validation scope")
    if graph_report.get("source_tensor_manifest_sha256") != sha256(
        data_dir / "dataset_manifest.json"
    ):
        raise ValueError("Graph artifact was built from a different tensor manifest")

    feature_table = pq.read_table(
        data_dir / "features.parquet",
        columns=["entity_id", "split", "feature_values", "feature_value_mask", "feature_state_counts"],
    )
    target_table = pq.read_table(data_dir / "targets.parquet")
    group_table = pq.read_table(data_dir / "groups.parquet")
    entity_ids = np.asarray(feature_table["entity_id"].to_pylist())
    splits = np.asarray(feature_table["split"].to_pylist())
    target_ids = np.asarray(target_table["entity_id"].to_pylist())
    target_splits = np.asarray(target_table["split"].to_pylist())
    group_ids = np.asarray(group_table["entity_id"].to_pylist())
    group_splits = np.asarray(group_table["split"].to_pylist())
    if not (
        np.array_equal(entity_ids, target_ids)
        and np.array_equal(entity_ids, group_ids)
        and np.array_equal(splits, target_splits)
        and np.array_equal(splits, group_splits)
    ):
        raise ValueError("Tensor feature, target, and group rows do not align")
    if set(splits.tolist()) != {"train", "validation"}:
        raise ValueError("Expected Train and Validation only; Test access is forbidden")

    values = _fixed_matrix(
        feature_table["feature_values"], len(entity_ids), np.dtype(np.float32)
    )
    masks = _fixed_matrix(
        feature_table["feature_value_mask"], len(entity_ids), np.dtype(np.bool_)
    )
    states = _fixed_matrix(
        feature_table["feature_state_counts"], len(entity_ids), np.dtype(np.uint32)
    )
    group_values = np.asarray(group_table["group_id"].to_pylist())
    train_groups = set(group_values[splits == "train"].tolist())
    validation_groups = set(group_values[splits == "validation"].tolist())
    if train_groups & validation_groups:
        raise ValueError("A group appears in both Train and Validation")
    source_class_ids = target_table["class_id"].to_numpy().astype(np.int32)
    source_class_names = np.asarray(target_table["class_name"].to_pylist())
    observed_state_counts = states.reshape(len(states), -1, 4)[:, :, 1:].sum(axis=(1, 2))
    feature_available = masks.any(axis=1) | (observed_state_counts > 0)
    numeric_available = masks.any(axis=1)
    strict_ids, strict_support_shortfalls = eligible_classes(
        source_class_ids, source_class_names, splits, group_values, numeric_available
    )
    numeric_ids = classes_with_split_support(
        source_class_ids, splits, numeric_available
    )
    feature_ids = classes_with_split_support(
        source_class_ids, splits, feature_available
    )
    selected_ids = {
        "qualified": strict_ids,
        "numeric": numeric_ids,
        "feature-backed": feature_ids,
    }[cohort]
    class_names_by_id = {
        int(class_id): str(class_name)
        for class_id, class_name in zip(source_class_ids, source_class_names)
    }
    class_names = [class_names_by_id[class_id] for class_id in selected_ids]
    class_index = {class_id: index for index, class_id in enumerate(selected_ids)}
    labels = np.asarray(
        [class_index.get(int(class_id), -1) for class_id in source_class_ids],
        dtype=np.int64,
    )
    row_availability = (
        feature_available if cohort == "feature-backed" else numeric_available
    )
    selected = (labels >= 0) & row_availability
    coverage = class_coverage(
        source_class_ids,
        source_class_names,
        splits,
        group_values,
        feature_available,
        numeric_available,
        strict_ids,
        numeric_ids,
        feature_ids,
    )

    data: TrainingData = {
        "entity_ids": entity_ids,
        "splits": splits,
        "groups": group_values,
        "values": values,
        "masks": masks,
        "states": states,
        "available": feature_available,
        "labels": labels,
        "selected": selected,
        "class_names": class_names,
        "strict_support_shortfalls": strict_support_shortfalls,
        "class_coverage": coverage,
        "strict_class_names": [class_names_by_id[class_id] for class_id in strict_ids],
        "cohort": cohort,
        "group_split_overlap": 0,
        "data_manifest_sha256": sha256(data_dir / "dataset_manifest.json"),
        "graph_manifest_sha256": sha256(graph_dir / "manifest.json"),
        "graph_report": graph_report,
    }
    edges = {}
    for split in ("train", "validation"):
        node_indices = np.flatnonzero(splits == split)
        edges[split] = split_edges(graph_dir, split, node_indices)
    return data, edges


def train_run(
    data: TrainingData,
    edges: dict[str, np.ndarray],
    output: Path,
    seeds: tuple[int, ...],
    epochs: int,
    patience: int,
    device_name: str,
    feature_view: str = "full",
    architecture_names: tuple[str, ...] = ARCHITECTURES,
) -> dict[str, object]:
    device = torch.device(device_name)
    splits = data["splits"]
    train_rows = np.flatnonzero(splits == "train")
    validation_rows = np.flatnonzero(splits == "validation")
    features, normalization = encode_features(
        data["values"],
        data["masks"],
        data["states"],
        splits == "train",
        feature_view,
    )
    class_names = data["class_names"]
    labels = data["labels"]
    selected = data["selected"]
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    stages = {}
    for split, rows in (("train", train_rows), ("validation", validation_rows)):
        local_mask = selected[rows]
        stages[split] = {
            "rows": rows,
            "features": torch.as_tensor(features[rows], device=device),
            "labels": y[rows],
            "selected": torch.as_tensor(local_mask, dtype=torch.bool, device=device),
            "edges": torch.as_tensor(edges[split], dtype=torch.long, device=device),
        }
    train_stage, valid_stage = stages["train"], stages["validation"]
    train_y = train_stage["labels"][train_stage["selected"]]
    class_support = torch.bincount(train_y, minlength=len(class_names)).float()
    weights = class_support.clamp(max=4096).rsqrt()
    weights = weights / weights.mean()
    objectives = {
        "cross_entropy": nn.CrossEntropyLoss(),
        "class_weighted": nn.CrossEntropyLoss(weight=weights),
    }
    results: dict[str, object] = {}
    architectures = {
        "gatv2_static_edges": GATv2,
        "mlp_feature_only": FeatureMLP,
        "mlp_gatv2_embedding_fusion": MLPGraphEmbeddingFusion,
    }
    if not architecture_names or len(set(architecture_names)) != len(architecture_names):
        raise ValueError("Provide one or more distinct architectures")
    if set(architecture_names) - set(architectures):
        raise ValueError("Unsupported architecture requested")

    for seed in seeds:
        for variant in architecture_names:
            architecture = architectures[variant]
            for objective, criterion in objectives.items():
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = architecture(features.shape[1], len(class_names)).to(device)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=0.003, weight_decay=0.01
                )
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="max", factor=0.5, patience=4
                )
                history = []
                best_score = -1.0
                best_epoch = 0
                best_state = None
                best_optimizer = None
                best_scheduler = None
                for epoch in range(1, epochs + 1):
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(train_stage["features"], train_stage["edges"])
                    loss = criterion(
                        logits[train_stage["selected"]],
                        train_stage["labels"][train_stage["selected"]],
                    )
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f"Non-finite training loss: {variant}/{objective}, seed {seed}"
                        )
                    loss.backward()
                    optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        validation_logits = model(
                            valid_stage["features"], valid_stage["edges"]
                        )[valid_stage["selected"]]
                        validation_labels = valid_stage["labels"][
                            valid_stage["selected"]
                        ]
                        predictions = validation_logits.argmax(1)
                        evaluated = classification_metrics(
                            validation_labels.cpu().numpy(),
                            predictions.cpu().numpy(),
                            class_names,
                        )
                        validation_loss = criterion(
                            validation_logits, validation_labels
                        )
                    score = float(evaluated["macro_f1"])
                    history.append(
                        {
                            "epoch": epoch,
                            "optimizer_steps": epoch,
                            "train_loss": float(loss.detach().cpu()),
                            "validation_loss": float(validation_loss.detach().cpu()),
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            **evaluated,
                        }
                    )
                    scheduler.step(score)
                    if score > best_score:
                        best_score = score
                        best_epoch = epoch
                        best_state = copy.deepcopy(model.state_dict())
                        best_optimizer = copy.deepcopy(optimizer.state_dict())
                        best_scheduler = copy.deepcopy(scheduler.state_dict())
                    if epoch - best_epoch >= patience:
                        break

                if best_state is None or best_optimizer is None or best_scheduler is None:
                    raise RuntimeError(
                        f"No best checkpoint was produced: {variant}/{objective}, seed {seed}"
                    )
                run_variant = (
                    variant
                    if feature_view == "full"
                    else f"{variant}-{feature_view}"
                )
                stem = f"{run_variant}-{objective}-seed{seed}"
                torch.save(
                    {
                        "model": best_state,
                        "optimizer": best_optimizer,
                        "scheduler": best_scheduler,
                        "epoch": best_epoch,
                        "optimizer_steps": len(history),
                        "classes": class_names,
                        "architecture": variant,
                        "feature_view": feature_view,
                        "loss_objective": objective,
                        "class_weights": weights.detach().cpu(),
                        "input_width": features.shape[1],
                        "normalization": normalization,
                        "seed": seed,
                        "train_edge_count": int(data["graph_report"]["validated_static_edges_by_split"]["train"]),
                        "validation_edge_count": int(data["graph_report"]["validated_static_edges_by_split"]["validation"]),
                        "raw_logits_contract": {
                            "kind": "pre_softmax",
                            "class_order": class_names,
                            "validation_export_only": True,
                            "fusion_fit_requirement": "grouped Train OOF logits; never fit fusion weights on this Validation export",
                        },
                    },
                    output / f"{stem}.pt",
                )
                model.load_state_dict(best_state)
                logits_file = export_validation_logits(
                    model=model,
                    stage=valid_stage,
                    data=data,
                    validation_rows=validation_rows,
                    class_names=class_names,
                    output=output,
                    stem=stem,
                )
                (output / f"{stem}-history.json").write_text(
                    json.dumps(history, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                results[stem] = {
                    "best_epoch": best_epoch,
                    "optimizer_steps": len(history),
                    "loss_objective": objective,
                    "validation_raw_logits_file": logits_file,
                    "validation_raw_logits_class_order": class_names,
                    "validation": history[best_epoch - 1],
                }
                print(
                    f"{stem}: {len(history)} optimizer steps; "
                    f"Validation Macro F1={best_score:.4f}",
                    flush=True,
                )
    return results


def run(
    data_dir: Path,
    graph_dir: Path,
    output: Path,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = 100,
    patience: int = 12,
    device_name: str = "cuda",
    require_t4: bool = False,
    cohort: str = "numeric",
    feature_views: tuple[str, ...] = ("full",),
    architecture_names: tuple[str, ...] = ARCHITECTURES,
) -> None:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output}")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide one or more distinct training seeds")
    if epochs < 1 or patience < 1:
        raise ValueError("Epochs and early-stopping patience must be positive")
    if not feature_views or len(set(feature_views)) != len(feature_views):
        raise ValueError("Provide one or more distinct feature views")
    if set(feature_views) - set(FEATURE_VIEWS):
        raise ValueError("Unsupported feature view requested")
    if not architecture_names or len(set(architecture_names)) != len(architecture_names):
        raise ValueError("Provide one or more distinct architectures")
    if set(architecture_names) - set(ARCHITECTURES):
        raise ValueError("Unsupported architecture requested")
    if device_name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; this training run requires a GPU")
        gpu_name = torch.cuda.get_device_name(0)
        if require_t4 and "t4" not in gpu_name.lower():
            raise RuntimeError(f"Colab T4 required; detected {gpu_name}")
    else:
        gpu_name = "CPU"
        if require_t4:
            raise RuntimeError("Colab T4 required; CPU training is disabled")

    data, edges = load_inputs(data_dir, graph_dir, cohort)
    output.mkdir(parents=True, exist_ok=False)
    train_mask = (data["splits"] == "train") & data["selected"]
    train_support = np.bincount(
        data["labels"][train_mask], minlength=len(data["class_names"])
    )
    class_weights = np.minimum(train_support, 4096).astype(np.float64) ** -0.5
    class_weights /= class_weights.mean()
    edge_coverage = edge_supervision_coverage(data, edges)
    graph_message_passing_available = any(
        values["eligible_target_nodes_incident_to_static_edges"] > 0
        for values in edge_coverage.values()
    )
    protocol = {
        "artifact": "LogRCA Unified V3 GNN0 development training",
        "status": (
            "development_only"
            if set(data["class_names"]).issubset(data["strict_class_names"])
            else "weak_development_only"
        ),
        "cohort": data["cohort"],
        "device": gpu_name,
        "seeds": list(seeds),
        "max_epochs": epochs,
        "early_stopping_patience": patience,
        "classes": data["class_names"],
        "strictly_qualified_classes": data["strict_class_names"],
        "strict_support_shortfalls": data["strict_support_shortfalls"],
        "class_coverage_file": "class-coverage.csv",
        "class_weights": {
            name: float(class_weights[index])
            for index, name in enumerate(data["class_names"])
        },
        "loss_comparison": {
            "cross_entropy": "standard CrossEntropyLoss",
            "class_weighted": "normalized inverse-square-root class support capped at 4096",
        },
        "training_sampling": "all unique numeric/feature-backed Train rows; no oversampling",
        "coverage_summary": {
            "labeled_classes": len(data["class_coverage"]),
            "feature_supported_both_splits": sum(
                row["feature_supported_both_splits"]
                for row in data["class_coverage"]
            ),
            "numeric_supported_both_splits": sum(
                row["numeric_supported_both_splits"]
                for row in data["class_coverage"]
            ),
            "strictly_qualified_classes": len(data["strict_class_names"]),
            "selected_cohort_classes": len(data["class_names"]),
            "train_validation_group_overlap": data["group_split_overlap"],
        },
        "group_evaluation_warning": (
            "Classes outside strictly_qualified_classes have fewer than two independent "
            "Train or Validation groups or fail the numeric-support floor; their metrics "
            "are weak-development evidence only."
        ),
        "label_provenance_note": (
            "Labels are inherited unchanged from Unified V3; no labels were generated. "
            "The audited cohort is predominantly rule-derived, not independently adjudicated."
        ),
        "train_entities": int(np.count_nonzero(data["splits"] == "train")),
        "validation_entities": int(np.count_nonzero(data["splits"] == "validation")),
        "train_labeled_feature_backed": int(
            np.count_nonzero(data["selected"] & (data["splits"] == "train"))
        ),
        "validation_labeled_feature_backed": int(
            np.count_nonzero(data["selected"] & (data["splits"] == "validation"))
        ),
        "validation_checkpoint_selection": True,
        "test_access": "none; Train/Validation tensors contain no Test rows",
        "graph_policy": data["graph_report"]["edge_policy"],
        "runtime_graph_claim": False,
        "validated_static_edges": data["graph_report"]["validated_static_edges_by_split"],
        "graph_coverage": data["graph_report"]["connectivity_by_split"],
        "edge_supervision_coverage": edge_coverage,
        "model_comparison": {
            "architectures": {
                "gatv2_static_edges": "validated static declarations + self loops",
                "mlp_feature_only": "same split and features; no message passing",
                "mlp_gatv2_embedding_fusion": (
                    "matched MLP and GATv2 encoders; concatenate hidden representations "
                    "inside the GNN0 task and classify with one GNN0 head"
                ),
            },
            "losses": ["standard_cross_entropy", "class_weighted_cross_entropy"],
            "initialization": "matched random initialization for each seed and architecture",
        },
        "graph_message_passing_available": graph_message_passing_available,
        "graph_message_passing_warning": (
            None
            if graph_message_passing_available
            else "No selected target node touches a validated static edge; GATv2 runs "
            "reduce to self-loop feature transforms and cannot establish graph benefit."
        ),
        "feature_policy": (
            "Train-only normalization; numeric values, explicit masks, and log1p "
            "observation-state counts"
        ),
        "feature_views": {
            "full": "normalized numeric values, explicit value masks, and normalized log1p state counts",
            "values_only": "normalized numeric values only; missing entries remain zero-imputed",
            "availability_only": "explicit value masks and normalized log1p state counts, without numeric values",
        },
        "feature_ablation_interpretation": {
            "availability_only": "Diagnostic only; predictive availability patterns indicate shortcut risk, not proof of label leakage.",
            "values_only": "Missing values remain zero-imputed, so this view does not remove every implicit availability signal.",
            "validation": "The same Validation cohort selects checkpoints across views; comparisons are exploratory, not independent confirmation.",
        },
        "selected_feature_views": list(feature_views),
        "selected_architectures": list(architecture_names),
        "raw_logits_export": {
            "kind": "pre_softmax",
            "scope": "selected Validation rows only, one file per trained checkpoint",
            "class_order": "stored in each checkpoint and logits file record order",
            "fusion_guard": (
                "Validation logits are audit/evaluation outputs. A learned logit-fusion "
                "head must be fit only on grouped Train OOF logits."
            ),
        },
        "data_manifest_sha256": data["data_manifest_sha256"],
        "graph_manifest_sha256": data["graph_manifest_sha256"],
    }
    with (output / "class-coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        fieldnames = list(data["class_coverage"][0])
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data["class_coverage"])
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    results: dict[str, object] = {}
    for feature_view in feature_views:
        results.update(
            train_run(
                data,
                edges,
                output,
                seeds,
                epochs,
                patience,
                device_name,
                feature_view,
                architecture_names,
            )
        )
    (output / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    hashes = {
        path.name: sha256(path)
        for path in sorted(output.iterdir())
        if path.is_file()
    }
    (output / "manifest.json").write_text(
        json.dumps({"sha256": hashes}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--require-t4", action="store_true")
    parser.add_argument(
        "--cohort",
        choices=("qualified", "numeric", "feature-backed"),
        default="numeric",
    )
    parser.add_argument(
        "--feature-views",
        nargs="+",
        choices=FEATURE_VIEWS,
        default=["full"],
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        choices=ARCHITECTURES,
        default=list(ARCHITECTURES),
    )
    args = parser.parse_args()
    run(
        args.data,
        args.graph,
        args.output,
        tuple(args.seeds),
        args.epochs,
        args.patience,
        args.device,
        args.require_t4,
        args.cohort,
        tuple(args.feature_views),
        tuple(args.architectures),
    )


if __name__ == "__main__":
    main()
