from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from logrca.preprocessing.gnn0_tensorize import (
    FEATURE_STATES,
    OUTPUT_DIR_NAME_V5 as TENSOR_BUNDLE_NAME_V5,
    OUTPUT_DIR_NAME_V6 as TENSOR_BUNDLE_NAME_V6,
    OUTPUT_DIR_NAME_V7 as TENSOR_BUNDLE_NAME_V7,
    OUTPUT_DIR_NAME_V8 as TENSOR_BUNDLE_NAME_V8,
    verify_training_bundle_outputs,
)

TENSOR_BUNDLE_NAME = TENSOR_BUNDLE_NAME_V8

SEED = 1305
MIN_TRAIN_FEATURED_ENTITIES = 20
MIN_VALIDATION_FEATURED_ENTITIES = 15
MIN_TRAIN_GROUPS = 20
MIN_VALIDATION_GROUPS = 10
BOOTSTRAP_REPLICATES = 1_000
HIDDEN_DIMENSION = 64
DROPOUT = 0.3
BATCH_SIZE = 2_048
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _class_metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    class_count: int,
) -> tuple[dict[str, Any], np.ndarray]:
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(confusion, (truth, prediction), 1)
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(class_count, dtype=np.float64),
        where=support > 0,
    )
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros(class_count, dtype=np.float64),
        where=predicted > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(class_count, dtype=np.float64),
        where=(precision + recall) > 0,
    )
    metrics = {
        "accuracy": float(true_positive.sum() / max(1, support.sum())),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            str(index): {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
                "predicted": int(predicted[index]),
            }
            for index in range(class_count)
        },
        "confusion_matrix": confusion.tolist(),
    }
    return metrics, confusion


def _metrics_from_confusion(confusion: np.ndarray) -> dict[str, float]:
    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(len(support), dtype=np.float64),
        where=support > 0,
    )
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros(len(predicted), dtype=np.float64),
        where=predicted > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(support), dtype=np.float64),
        where=(precision + recall) > 0,
    )
    return {
        "accuracy": float(true_positive.sum() / max(1, support.sum())),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        **{
            f"class_{index}_recall": float(recall[index])
            for index in range(len(recall))
        },
    }


def _filter_classes_by_group_support(
    class_names: list[str],
    class_names_by_row: np.ndarray,
    feature_backed: np.ndarray,
    splits: np.ndarray,
    groups: np.ndarray,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    supported = []
    excluded = {}
    for name in class_names:
        class_rows = (class_names_by_row == name) & feature_backed
        class_train = class_rows & (splits == "train")
        class_validation = class_rows & (splits == "validation")
        train_group_count = len(set(groups[class_train].tolist()))
        validation_group_count = len(set(groups[class_validation].tolist()))
        if (
            train_group_count < MIN_TRAIN_GROUPS
            or validation_group_count < MIN_VALIDATION_GROUPS
        ):
            excluded[name] = {
                "reason": "below independent-group support floor",
                "train_entities": int(class_train.sum()),
                "validation_entities": int(class_validation.sum()),
                "train_groups": train_group_count,
                "validation_groups": validation_group_count,
            }
        else:
            supported.append(name)
    return supported, excluded


def _group_bootstrap_intervals(
    truth: np.ndarray,
    prediction: np.ndarray,
    groups: np.ndarray,
    class_count: int,
    seed: int,
) -> tuple[dict[str, dict[str, float]], int]:
    unique_groups, group_indices = np.unique(groups, return_inverse=True)
    if len(unique_groups) < 2:
        raise ValueError("group bootstrap requires at least two validation groups")
    group_confusions = np.zeros(
        (len(unique_groups), class_count, class_count), dtype=np.int64
    )
    np.add.at(group_confusions, (group_indices, truth, prediction), 1)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(BOOTSTRAP_REPLICATES):
        selected = rng.integers(0, len(unique_groups), size=len(unique_groups))
        metrics = _metrics_from_confusion(group_confusions[selected].sum(axis=0))
        for name, value in metrics.items():
            if np.isfinite(value):
                samples.setdefault(name, []).append(value)
    intervals = {
        name: {
            "lower_95": float(np.percentile(values, 2.5)),
            "upper_95": float(np.percentile(values, 97.5)),
        }
        for name, values in samples.items()
    }
    return intervals, len(unique_groups)


def _encode_features(
    values: np.ndarray,
    masks: np.ndarray,
    state_counts: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    if not np.any(train_mask):
        raise ValueError("no Train rows available to fit feature preprocessing")
    valid = masks.astype(bool)
    count = valid[train_mask].sum(axis=0).astype(np.float64)
    train_values = values[train_mask]
    train_valid = valid[train_mask]
    sums = np.where(train_valid, train_values, 0.0).sum(axis=0, dtype=np.float64)
    means = np.divide(sums, count, out=np.zeros_like(sums), where=count > 0)
    squared = np.where(
        train_valid,
        (train_values - means) ** 2,
        0.0,
    ).sum(axis=0, dtype=np.float64)
    scales = np.sqrt(
        np.divide(squared, count, out=np.ones_like(squared), where=count > 0)
    )
    scales[scales < 1e-8] = 1.0
    normalized_values = np.zeros_like(values, dtype=np.float32)
    normalized_values[valid] = (
        (values[valid] - np.broadcast_to(means, values.shape)[valid])
        / np.broadcast_to(scales, values.shape)[valid]
    ).astype(np.float32)

    states = state_counts.reshape(
        len(state_counts), -1, len(FEATURE_STATES)
    ).astype(np.float32)
    totals = states.sum(axis=2, keepdims=True)
    proportions = np.divide(
        states,
        totals,
        out=np.zeros_like(states),
        where=totals > 0,
    ).reshape(len(states), -1)
    encoded = np.concatenate(
        (normalized_values, valid.astype(np.float32), proportions), axis=1
    )
    if not np.isfinite(encoded).all():
        raise ValueError("preprocessed GNN0 features contain a non-finite value")
    scaler = {
        "mean": means.astype(float).tolist(),
        "scale": scales.astype(float).tolist(),
        "fit_rows": int(train_mask.sum()),
        "fit_scope": "selected Train entities only",
    }
    return encoded, scaler


class _MLP(nn.Module):
    def __init__(self, input_dimension: int, class_count: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dimension, HIDDEN_DIMENSION),
            nn.LayerNorm(HIDDEN_DIMENSION),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIMENSION, HIDDEN_DIMENSION),
            nn.LayerNorm(HIDDEN_DIMENSION),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIMENSION, class_count),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


def _train_one(
    run_name: str,
    weighted: bool,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    validation_x: torch.Tensor,
    validation_y: torch.Tensor,
    class_names: list[str],
    class_weights: torch.Tensor,
    preprocessing: dict[str, Any],
    feature_names: list[str],
    checkpoint_path: Path,
    seed: int,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = _MLP(train_x.shape[1], len(class_names))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    loss_weights = class_weights if weighted else None
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    best_key = (-1.0, -1.0, -1.0)
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] | None = None
    best_validation_loss = float("inf")
    best_optimizer_steps = 0
    patience = 0
    optimizer_steps = 0
    history: list[dict[str, float | int]] = []
    model.train()
    for epoch in range(1, MAX_EPOCHS + 1):
        permutation = torch.randperm(len(train_y), generator=generator)
        running_loss = 0.0
        batch_count = 0
        model.train()
        for indices in permutation.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x[indices])
            loss = F.cross_entropy(logits, train_y[indices], weight=loss_weights)
            loss.backward()
            optimizer.step()
            optimizer_steps += 1
            running_loss += float(loss.detach()) * len(indices)
            batch_count += len(indices)

        model.eval()
        with torch.no_grad():
            validation_logits = torch.cat(
                [
                    model(validation_x[start : start + BATCH_SIZE])
                    for start in range(0, len(validation_y), BATCH_SIZE)
                ],
                dim=0,
            )
            validation_loss = float(
                F.cross_entropy(
                    validation_logits,
                    validation_y,
                    weight=loss_weights,
                )
            )
            predictions = validation_logits.argmax(dim=1).cpu().numpy()
        truth = validation_y.cpu().numpy()
        point_metrics, _ = _class_metrics(truth, predictions, len(class_names))
        recalls = [
            point_metrics["per_class"][str(index)]["recall"]
            for index in range(len(class_names))
        ]
        score_key = (
            point_metrics["macro_f1"],
            point_metrics["macro_recall"],
            min(recalls),
        )
        history.append(
            {
                "epoch": epoch,
                "optimizer_steps": optimizer_steps,
                "train_loss": running_loss / max(1, batch_count),
                "validation_loss": validation_loss,
                "validation_macro_precision": point_metrics["macro_precision"],
                "validation_macro_recall": point_metrics["macro_recall"],
                "validation_macro_f1": point_metrics["macro_f1"],
                "validation_accuracy": point_metrics["accuracy"],
                "minimum_class_recall": min(recalls),
            }
        )
        if score_key > best_key:
            best_key = score_key
            best_epoch = epoch
            best_metrics = point_metrics
            best_validation_loss = validation_loss
            best_optimizer_steps = optimizer_steps
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            torch.save(
                {
                    "model_state_dict": best_state,
                    "input_dimension": train_x.shape[1],
                    "class_names": class_names,
                    "feature_names": feature_names,
                    "preprocessing": preprocessing,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "selection_metric": "validation_macro_f1, then macro_recall, then minimum class recall",
                },
                checkpoint_path,
            )
            patience = 0
        else:
            patience += 1
        if patience >= EARLY_STOPPING_PATIENCE:
            break
    if best_state is None or best_metrics is None:
        raise RuntimeError(f"{run_name} did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    return {
        "run_name": run_name,
        "loss": "class_weighted_cross_entropy" if weighted else "cross_entropy",
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "hidden_dimension": HIDDEN_DIMENSION,
        "dropout": DROPOUT,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "optimizer_steps": optimizer_steps,
        "optimizer_steps_at_best_checkpoint": best_optimizer_steps,
        "best_train_loss": history[best_epoch - 1]["train_loss"],
        "best_validation_loss": best_validation_loss,
        "validation_metrics": best_metrics,
        "history": history,
        "checkpoint": str(checkpoint_path),
    }


def _save_validation_logits(
    path: Path,
    entity_ids: np.ndarray,
    group_ids: np.ndarray,
    true_class_indices: np.ndarray,
    class_names: list[str],
    logits: np.ndarray,
) -> dict[str, Any]:
    if logits.ndim != 2 or logits.shape != (len(entity_ids), len(class_names)):
        raise ValueError("validation logits do not match entity or class dimensions")
    if len(group_ids) != len(entity_ids) or len(true_class_indices) != len(entity_ids):
        raise ValueError("validation logits metadata row counts do not match")
    np.savez_compressed(
        path,
        entity_ids=np.asarray(entity_ids, dtype=str),
        group_ids=np.asarray(group_ids, dtype=str),
        true_class_indices=np.asarray(true_class_indices, dtype=np.int64),
        class_names=np.asarray(class_names, dtype=str),
        logits=np.asarray(logits, dtype=np.float32),
    )
    return {
        "path": path.name,
        "sha256": _sha256_file(path),
        "shape": list(logits.shape),
        "semantics": "pre-softmax logits for Validation rows only",
    }


def train_development(
    project_root: Path,
    tensor_bundle_name: str = TENSOR_BUNDLE_NAME,
    *,
    seed: int = SEED,
    output_dir_name: str | None = None,
    class_weight_power: float = 0.5,
    weighted_only: bool = False,
) -> dict[str, Any]:
    if not 0 < class_weight_power <= 1:
        raise ValueError("class_weight_power must be in (0, 1]")
    if (weighted_only or class_weight_power != 0.5) and output_dir_name is None:
        raise ValueError("GNN0 experiments require a separate output directory")
    if output_dir_name is not None and (
        not output_dir_name
        or Path(output_dir_name).name != output_dir_name
        or output_dir_name in {".", ".."}
    ):
        raise ValueError("output_dir_name must be a single directory name")
    tensor_bundle_specs = {
        TENSOR_BUNDLE_NAME_V5: (
            "LogRCA-GNN0-development-tensors-v5",
            "gnn0-development-v5",
            "unified-v5",
            "LogRCA-GNN0-development-MLP-v3",
        ),
        TENSOR_BUNDLE_NAME_V6: (
            "LogRCA-GNN0-development-tensors-v6",
            "gnn0-development-v6",
            "unified-v6",
            "LogRCA-GNN0-development-MLP-v4",
        ),
        TENSOR_BUNDLE_NAME_V7: (
            "LogRCA-GNN0-development-tensors-v7",
            "gnn0-development-v7",
            "unified-v7",
            "LogRCA-GNN0-development-MLP-v5",
        ),
        TENSOR_BUNDLE_NAME_V8: (
            "LogRCA-GNN0-development-tensors-v8",
            "gnn0-development-v8",
            "unified-v8",
            "LogRCA-GNN0-development-MLP-v6",
        ),
    }
    if tensor_bundle_name not in tensor_bundle_specs:
        raise ValueError(f"unsupported GNN0 tensor bundle: {tensor_bundle_name}")
    (
        expected_dataset_id,
        result_dir_name,
        source_dataset_name,
        training_dataset_id,
    ) = tensor_bundle_specs[tensor_bundle_name]
    tensor_path = project_root / "data" / "processed" / tensor_bundle_name
    metrics = verify_training_bundle_outputs(tensor_path, expected_dataset_id)
    if metrics["dataset_id"] != expected_dataset_id:
        raise ValueError(
            f"training requires the verified tensor bundle {expected_dataset_id}"
        )
    if metrics["counts"]["graph_edges_used_for_training"] != 0:
        raise ValueError("this MLP experiment must not consume graph relations")

    class_support = metrics["class_coverage"]
    class_mapping = json.loads(
        (project_root / "configs" / "class-mapping.json").read_text(encoding="utf-8")
    )
    official_ids = {
        name: int(class_id)
        for class_id, name in class_mapping["class_ids"].items()
    }
    class_names = sorted(
        (
            name
            for name, support in class_support.items()
            if support["train_featured_entities"] >= MIN_TRAIN_FEATURED_ENTITIES
            and support["validation_featured_entities"]
            >= MIN_VALIDATION_FEATURED_ENTITIES
        ),
        key=official_ids.__getitem__,
    )
    excluded_classes = {
        name: {
            "reason": "below feature-backed entity support floor",
            "train_featured_entities": support.get(
                "train_featured_entities", 0
            ),
            "validation_featured_entities": support.get(
                "validation_featured_entities", 0
            ),
        }
        for name, support in class_support.items()
        if name in official_ids and name not in class_names
    }
    if len(class_names) < 2:
        raise ValueError("too few classes meet the Train/Validation support floor")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    feature_names = json.loads(
        (tensor_path / "feature-spec.json").read_text(encoding="utf-8")
    )["feature_names"]

    features_table = pq.read_table(tensor_path / "features.parquet")
    targets_table = pq.read_table(tensor_path / "targets.parquet")
    groups_table = pq.read_table(tensor_path / "groups.parquet")
    feature_ids = features_table.column("entity_id").to_pylist()
    target_ids = targets_table.column("entity_id").to_pylist()
    group_ids = groups_table.column("entity_id").to_pylist()
    if feature_ids != target_ids or feature_ids != group_ids:
        raise ValueError("tensor feature, target and group order does not match")
    row_count = len(feature_ids)
    feature_values_array = (
        features_table.column("feature_values").combine_chunks()
    )
    feature_masks_array = (
        features_table.column("feature_value_mask").combine_chunks()
    )
    state_counts_array = (
        features_table.column("feature_state_counts").combine_chunks()
    )
    value_width = feature_values_array.type.list_size
    state_width = state_counts_array.type.list_size
    values = np.asarray(
        feature_values_array.values.to_numpy(zero_copy_only=False),
        dtype=np.float32,
    ).reshape(row_count, value_width)
    masks = np.asarray(
        feature_masks_array.values.to_numpy(zero_copy_only=False),
        dtype=np.bool_,
    ).reshape(row_count, value_width)
    state_counts = np.asarray(
        state_counts_array.values.to_numpy(zero_copy_only=False),
        dtype=np.uint32,
    ).reshape(row_count, state_width)
    class_names_by_row = np.asarray(
        targets_table.column("class_name").to_pylist(), dtype=object
    )
    splits = np.asarray(features_table.column("split").to_pylist(), dtype=object)
    group_values = np.asarray(groups_table.column("group_id").to_pylist(), dtype=object)
    feature_backed = masks.any(axis=1) | (state_counts.sum(axis=1) > 0)
    class_names, group_excluded_classes = _filter_classes_by_group_support(
        class_names,
        class_names_by_row,
        feature_backed,
        splits,
        group_values,
    )
    excluded_classes.update(group_excluded_classes)
    if len(class_names) < 2:
        raise ValueError(
            "fewer than two classes meet the independent-group support floor"
        )
    selected_rows = np.isin(class_names_by_row, class_names) & feature_backed
    selected_splits = splits[selected_rows]
    selected_names = class_names_by_row[selected_rows]
    selected_groups = group_values[selected_rows]
    selected_values = values[selected_rows]
    selected_masks = masks[selected_rows]
    selected_states = state_counts[selected_rows]
    train_mask = selected_splits == "train"
    validation_mask = selected_splits == "validation"
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("selected development classes lack Train or Validation rows")
    train_groups = set(selected_groups[train_mask].tolist())
    validation_groups = set(selected_groups[validation_mask].tolist())
    if train_groups & validation_groups:
        raise ValueError("selected training groups overlap Validation groups")

    group_support = {}
    for name in class_names:
        class_rows = selected_names == name
        group_support[name] = {
            "train_entities": int(np.count_nonzero(class_rows & train_mask)),
            "validation_entities": int(np.count_nonzero(class_rows & validation_mask)),
            "train_groups": int(
                len(set(selected_groups[class_rows & train_mask].tolist()))
            ),
            "validation_groups": int(
                len(set(selected_groups[class_rows & validation_mask].tolist()))
            ),
        }
        if (
            group_support[name]["train_groups"] < MIN_TRAIN_GROUPS
            or group_support[name]["validation_groups"] < MIN_VALIDATION_GROUPS
        ):
            raise ValueError(
                f"class {name} has too few independent groups for the configured floor"
            )

    encoded, scaler = _encode_features(
        selected_values,
        selected_masks,
        selected_states,
        train_mask,
    )
    class_index = {name: index for index, name in enumerate(class_names)}
    labels = np.asarray(
        [class_index[name] for name in selected_names], dtype=np.int64
    )
    train_x = torch.from_numpy(encoded[train_mask].copy())
    validation_x = torch.from_numpy(encoded[validation_mask].copy())
    train_y = torch.from_numpy(labels[train_mask].copy())
    validation_y = torch.from_numpy(labels[validation_mask].copy())
    train_counts = np.bincount(train_y.numpy(), minlength=len(class_names))
    inverse_weights = (train_counts.sum() / train_counts) ** class_weight_power
    inverse_weights /= inverse_weights.mean()
    class_weights = torch.tensor(inverse_weights, dtype=torch.float32)

    results_root = project_root / "results"
    output_path = results_root / (output_dir_name or result_dir_name)
    staging_path = output_path.with_name(output_path.name + ".staging")
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(
            f"refusing to overwrite training result: {output_path if output_path.exists() else staging_path}"
        )
    staging_path.mkdir(parents=True)
    checkpoint_dir = staging_path / "checkpoints"
    checkpoint_dir.mkdir()
    try:
        config = {
            "dataset": tensor_bundle_name,
            "source_dataset": source_dataset_name,
            "input_integrity": {
                "tensor_output_sha256_verified": True,
                "source_files_scanned_during_training": False,
                "source_checksums_revalidated": False,
            },
            "seed": seed,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "class_selection": {
                "train_featured_entities_minimum": MIN_TRAIN_FEATURED_ENTITIES,
                "validation_featured_entities_minimum": (
                    MIN_VALIDATION_FEATURED_ENTITIES
                ),
                "train_groups_minimum": MIN_TRAIN_GROUPS,
                "validation_groups_minimum": MIN_VALIDATION_GROUPS,
                "selected_classes": class_names,
                "class_support": group_support,
                "excluded_classes": excluded_classes,
            },
            "input_features": {
                "feature_value_width": value_width,
                "state_count_width": state_width,
                "encoded_dimension": int(encoded.shape[1]),
                "encoding": (
                    "Train-fitted standardized numeric means/stddevs, explicit "
                    "value masks, and per-field normalized observation states"
                ),
                "forbidden_identity_and_label_fields": True,
            },
            "runs": {
                "cross_entropy": {
                    "weighted": False,
                    "optimizer": "AdamW",
                    "learning_rate": LEARNING_RATE,
                    "batch_size": BATCH_SIZE,
                },
                "class_weighted_cross_entropy": {
                    "weighted": True,
                    "weight_rule": f"inverse Train class frequency to power {class_weight_power:g}, normalized to mean 1",
                    "optimizer": "AdamW",
                    "learning_rate": LEARNING_RATE,
                    "batch_size": BATCH_SIZE,
                },
            },
            "validation_policy": (
                "Best checkpoint selected by Validation Macro F1, then Macro "
                "Recall, then minimum per-class Recall; Test was not loaded."
            ),
            "hardware": {
                "device": "cpu",
                "cuda_available": torch.cuda.is_available(),
                "torch_version": torch.__version__,
                "torch_threads": torch.get_num_threads(),
            },
        }
        if weighted_only:
            del config["runs"]["cross_entropy"]
        (staging_path / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        run_results = []
        for run_name, settings in config["runs"].items():
            run = _train_one(
                run_name,
                settings["weighted"],
                train_x,
                train_y,
                validation_x,
                validation_y,
                class_names,
                class_weights,
                scaler,
                feature_names,
                checkpoint_dir / f"{run_name}-best.pt",
                seed,
            )
            run["checkpoint"] = f"checkpoints/{run_name}-best.pt"
            checkpoint = torch.load(
                checkpoint_dir / f"{run_name}-best.pt",
                map_location="cpu",
                weights_only=True,
            )
            model = _MLP(encoded.shape[1], len(class_names))
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            with torch.no_grad():
                logits = torch.cat(
                    [
                        model(validation_x[start : start + BATCH_SIZE])
                        for start in range(0, len(validation_y), BATCH_SIZE)
                    ],
                    dim=0,
                )
            predictions = logits.argmax(dim=1).numpy()
            truth = validation_y.numpy()
            validation_metrics, _ = _class_metrics(
                truth, predictions, len(class_names)
            )
            validation_group_values = selected_groups[validation_mask]
            intervals, independent_group_count = _group_bootstrap_intervals(
                truth,
                predictions,
                validation_group_values,
                len(class_names),
                seed,
            )
            validation_metrics["group_bootstrap_95_ci"] = intervals
            validation_metrics["group_bootstrap_95_ci_by_class"] = {
                name: intervals.get(f"class_{index}_recall")
                for index, name in enumerate(class_names)
            }
            validation_metrics["per_class"] = {
                name: validation_metrics["per_class"][str(index)]
                for index, name in enumerate(class_names)
            }
            validation_metrics["validation_independent_groups"] = (
                independent_group_count
            )
            validation_metrics["validation_independent_groups_by_class"] = {
                name: group_support[name]["validation_groups"]
                for name in class_names
            }
            run["validation_metrics"] = validation_metrics
            run["validation_logits"] = _save_validation_logits(
                staging_path / f"{run_name}-validation-logits.npz",
                np.asarray(feature_ids, dtype=str)[selected_rows][validation_mask],
                selected_groups[validation_mask],
                truth,
                class_names,
                logits.numpy(),
            )
            run["checkpoint_sha256"] = _sha256_file(
                checkpoint_dir / f"{run_name}-best.pt"
            )
            run_results.append(run)
            (staging_path / f"{run_name}-history.json").write_text(
                json.dumps(run["history"], indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )
        majority_class = int(np.bincount(train_y.numpy()).argmax())
        majority_prediction = np.full(
            len(validation_y), majority_class, dtype=np.int64
        )
        majority_metrics, _ = _class_metrics(
            validation_y.numpy(),
            majority_prediction,
            len(class_names),
        )
        majority_ci, majority_group_count = _group_bootstrap_intervals(
            validation_y.numpy(),
            majority_prediction,
            selected_groups[validation_mask],
            len(class_names),
            seed,
        )
        majority_metrics["group_bootstrap_95_ci"] = majority_ci
        majority_metrics["validation_independent_groups"] = majority_group_count
        result = {
            "dataset_id": training_dataset_id,
            "source_dataset_id": metrics["source_dataset_id"],
            "seed": seed,
            "commit_hash": _git_head(project_root),
            "optimizer_steps_total": sum(
                run["optimizer_steps"] for run in run_results
            ),
            "train_rows": len(train_y),
            "validation_rows": len(validation_y),
            "test_rows": 0,
            "classes": class_names,
            "class_support": group_support,
            "excluded_classes": excluded_classes,
            "train_fitted_scaler": scaler,
            "majority_class_baseline": {
                "class_name": class_names[majority_class],
                "validation_metrics": majority_metrics,
            },
            "runs": run_results,
            "uncertainty": (
                "Validation intervals use 1,000 bootstrap resamples of independent "
                "validation groups; no Test metrics were computed."
            ),
            "graph_model_status": (
                "not trained: temporal candidate edges require an aligned snapshot; "
                "the 0 model-adjacency count is intentional"
            ),
            "source_checksums": {
                filename: _sha256_file(tensor_path / filename)
                for filename in (
                    "dataset_manifest.json",
                    "features.parquet",
                    "targets.parquet",
                    "groups.parquet",
                    "feature-spec.json",
                    "graph-edges.parquet",
                )
            },
        }
        (staging_path / "metrics.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        artifact_checksums = {
            path.name: _sha256_file(path)
            for path in staging_path.iterdir()
            if path.is_file() and path.name != "metrics.json"
        }
        artifact_checksums["checkpoints"] = {
            path.name: _sha256_file(path) for path in checkpoint_dir.iterdir()
        }
        run_manifest = {
            "dataset_id": result["dataset_id"],
            "source_checksums": result["source_checksums"],
            "metrics_sha256": _sha256_file(staging_path / "metrics.json"),
            "artifacts_sha256": artifact_checksums,
        }
        (staging_path / "run_manifest.json").write_text(
            json.dumps(run_manifest, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging_path, output_path)
    except Exception:
        shutil.rmtree(staging_path, ignore_errors=True)
        raise
    return result
