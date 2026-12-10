from __future__ import annotations

from array import array
import gc
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from logrca.adapters.unified_dataset import _load_class_ids
from logrca.schema import SCHEMA_VERSION

INPUT_DIR_NAME = "unified-v2"
OUTPUT_DIR_NAME = "gnn0-dev-tensors-v1"
INPUT_DIR_NAME_V2 = "unified-v3"
INPUT_DIR_NAME_V4 = "unified-v4"
INPUT_DIR_NAME_V5 = "unified-v5"
INPUT_DIR_NAME_V6 = "unified-v6"
INPUT_DIR_NAME_V7 = "unified-v7"
INPUT_DIR_NAME_V8 = "unified-v8"
OUTPUT_DIR_NAME_V2 = "gnn0-dev-tensors-v2"
OUTPUT_DIR_NAME_V3 = "gnn0-dev-tensors-v3"
OUTPUT_DIR_NAME_V4 = "gnn0-dev-tensors-v4"
OUTPUT_DIR_NAME_V5 = "gnn0-dev-tensors-v5"
OUTPUT_DIR_NAME_V6 = "gnn0-dev-tensors-v6"
OUTPUT_DIR_NAME_V7 = "gnn0-dev-tensors-v7"
OUTPUT_DIR_NAME_V8 = "gnn0-dev-tensors-v8"
UNIFIED_DATASET_IDS = {
    INPUT_DIR_NAME: "LogRCA-unified-v2-development",
    INPUT_DIR_NAME_V2: "LogRCA-unified-v3-development",
    INPUT_DIR_NAME_V4: "LogRCA-unified-v4-development",
    INPUT_DIR_NAME_V5: "LogRCA-unified-v5-development",
    INPUT_DIR_NAME_V6: "LogRCA-unified-v6-development",
    INPUT_DIR_NAME_V7: "LogRCA-unified-v7-development",
    INPUT_DIR_NAME_V8: "LogRCA-unified-v8-development",
}
OUTPUT_FILES = (
    "features.parquet",
    "targets.parquet",
    "groups.parquet",
    "graph-edges.parquet",
    "feature-spec.json",
    "metrics.json",
)
FEATURE_STATES = ("missing", "observed", "observed_no_error", "observed_error")
FEATURE_STATE_INDEX = {name: index for index, name in enumerate(FEATURE_STATES)}
DEVELOPMENT_SPLITS = ("train", "validation")
STATIC_NUMERIC_ATTRIBUTES = {"capacity_cpu", "capacity_memory"}
MAX_FEATURE_FIELDS = 64
FORBIDDEN_FEATURE_TOKENS = {
    "action",
    "class",
    "entity_type",
    "fault_type",
    "incident",
    "kind",
    "label",
    "name",
    "root_cause",
    "id",
    "source_id",
    "span_id",
    "target",
    "trace_id",
    "uid",
    "uuid",
}

TARGET_SCHEMA = pa.schema(
    [
        ("entity_id", pa.string()),
        ("split", pa.string()),
        ("class_id", pa.int32()),
        ("class_name", pa.string()),
    ]
)
GROUP_SCHEMA = pa.schema(
    [
        ("entity_id", pa.string()),
        ("group_id", pa.string()),
        ("split", pa.string()),
    ]
)
EDGE_SCHEMA = pa.schema(
    [
        ("source_index", pa.int32()),
        ("target_index", pa.int32()),
        ("split", pa.string()),
    ]
)
EDGE_CANDIDATE_SCHEMA = pa.schema(
    [
        ("source_index", pa.int32()),
        ("target_index", pa.int32()),
        ("source_entity_id", pa.string()),
        ("target_entity_id", pa.string()),
        ("relation_id", pa.string()),
        ("relation_type", pa.string()),
        ("valid_from_unix_seconds", pa.int64()),
        ("valid_to_unix_seconds", pa.int64()),
        ("evidence_ids", pa.list_(pa.string())),
        ("split", pa.string()),
        ("edge_status", pa.string()),
        ("both_endpoints_feature_backed", pa.bool_()),
    ]
)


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


def _safe_feature_name(name: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not normalized:
        return False
    tokens = set(normalized.split("_"))
    forbidden_names = {
        "action_type",
        "class_id",
        "class_name",
        "entity_type",
        "fault_type",
        "incident_id",
        "root_cause",
        "source_id",
        "span_id",
        "target_id",
        "target_type",
        "trace_id",
    }
    return normalized not in forbidden_names and not tokens.intersection(
        FORBIDDEN_FEATURE_TOKENS
    )


def _number(value: Any, context: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"non-numeric tensor feature in {context}: {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"non-finite tensor feature in {context}: {value!r}")
    return number


def _filtered_batches(
    path: Path,
    columns: list[str],
    filter_expression: ds.Expression,
    batch_size: int,
) -> Iterator[pa.RecordBatch]:
    scanner = ds.dataset(path, format="parquet").scanner(
        columns=columns,
        filter=filter_expression,
        batch_size=batch_size,
        use_threads=False,
    )
    yield from scanner.to_batches()


def _development_entity_filter(column: str, entity_ids: set[str]) -> ds.Expression:
    return ds.field(column).isin(sorted(entity_ids))


def _hash_filtered_parquet(
    path: Path,
    columns: list[str],
    filter_expression: ds.Expression,
    batch_size: int,
) -> str:
    digest = hashlib.sha256()
    for batch in _filtered_batches(path, columns, filter_expression, batch_size):
        sink = pa.BufferOutputStream()
        with ipc.new_stream(sink, batch.schema) as writer:
            writer.write_batch(batch)
        digest.update(sink.getvalue().to_pybytes())
    return digest.hexdigest()


def _state_index(state: str) -> int:
    try:
        return FEATURE_STATE_INDEX[state]
    except KeyError as error:
        raise ValueError(f"unsupported observation state: {state}") from error


def _read_split_maps(
    dataset_path: Path,
) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    split_by_entity: dict[str, tuple[str, str]] = {}
    group_split: dict[str, str] = {}
    split_path = dataset_path / "splits.parquet"
    split_filter = ds.field("split").isin(list(DEVELOPMENT_SPLITS))
    for batch in _filtered_batches(
        split_path,
        ["capture_id", "group_id", "split"],
        split_filter,
        50_000,
    ):
        for row in batch.to_pylist():
            entity_id = row["capture_id"]
            if entity_id in split_by_entity:
                raise ValueError(f"duplicate split assignment for {entity_id}")
            previous = group_split.setdefault(row["group_id"], row["split"])
            if previous != row["split"]:
                raise ValueError("a group crosses Train/Validation")
            split_by_entity[entity_id] = (row["split"], row["group_id"])
    return split_by_entity, group_split


def _read_targets(
    dataset_path: Path,
    split_by_entity: dict[str, tuple[str, str]],
    class_ids: dict[str, int],
) -> dict[str, tuple[int, str, str, str, int]]:
    targets: dict[str, tuple[int, str, str, str, int]] = {}
    target_filter = (
        _development_entity_filter(
            "target_entity_id", set(split_by_entity)
        )
        & (ds.field("target_type") == "entity_type")
    )
    for batch in _filtered_batches(
        dataset_path / "labels.parquet",
        ["target_type", "target_entity_id", "value"],
        target_filter,
        50_000,
    ):
        for row in batch.to_pylist():
            entity_id = row["target_entity_id"]
            split_and_group = split_by_entity.get(entity_id)
            if split_and_group is None:
                raise ValueError("entity label references an absent split row")
            split, group_id = split_and_group
            class_name = row["value"]
            if class_name not in class_ids:
                raise ValueError(f"label is outside the official ontology: {class_name}")
            if entity_id in targets:
                raise ValueError(f"entity has multiple entity-type labels: {entity_id}")
            targets[entity_id] = (
                len(targets),
                split,
                group_id,
                class_name,
                class_ids[class_name],
            )
    return targets


def _discover_static_features(
    dataset_path: Path,
    targets: dict[str, tuple[int, str, str, str, int]],
    train_feature_names: set[str],
    validation_feature_names: set[str],
    feature_frequency: Counter[str],
) -> list[tuple[int, str, float]]:
    values: list[tuple[int, str, float]] = []
    entity_filter = _development_entity_filter("entity_id", set(targets))
    for batch in _filtered_batches(
        dataset_path / "entities.parquet",
        ["entity_id", "attributes"],
        entity_filter,
        20_000,
    ):
        for row in batch.to_pylist():
            target = targets.get(row["entity_id"])
            if target is None:
                continue
            row_index, split, _, _, _ = target
            for key, raw_value in row["attributes"] or []:
                if key not in STATIC_NUMERIC_ATTRIBUTES:
                    continue
                feature_name = f"entity_attribute.{key}"
                value = _number(raw_value, feature_name)
                if value is None:
                    continue
                if split == "train":
                    train_feature_names.add(feature_name)
                    feature_frequency[feature_name] += 1
                else:
                    validation_feature_names.add(feature_name)
                values.append((row_index, feature_name, value))
    return values


def _discover_observation_features(
    dataset_path: Path,
    targets: dict[str, tuple[int, str, str, str, int]],
    train_feature_names: set[str],
    validation_feature_names: set[str],
    feature_frequency: Counter[str],
) -> Counter[str]:
    rejected_feature_counts: Counter[str] = Counter()
    observation_filter = _development_entity_filter("entity_id", set(targets))
    for batch in _filtered_batches(
        dataset_path / "observations.parquet",
        ["entity_id", "values", "observation_mask"],
        observation_filter,
        5_000,
    ):
        for row in batch.to_pylist():
            target = targets.get(row["entity_id"])
            if target is None:
                continue
            _, split, _, _, _ = target
            values = dict(row["values"] or [])
            masks = dict(row["observation_mask"] or [])
            for name in set(values) | set(masks):
                feature_name = f"observation.{name}"
                if not _safe_feature_name(name):
                    rejected_feature_counts[name] += 1
                elif split == "train":
                    train_feature_names.add(feature_name)
                    feature_frequency[feature_name] += 1
                else:
                    validation_feature_names.add(feature_name)
    return rejected_feature_counts


class _DenseFeatureAccumulator:
    def __init__(self, entity_count: int, feature_count: int) -> None:
        self.feature_count = feature_count
        self.cell_count = entity_count * feature_count
        self.value_counts = array("I", [0]) * self.cell_count
        self.value_sums = array("d", [0.0]) * self.cell_count
        self.value_squared_sums = array("d", [0.0]) * self.cell_count
        self.state_counts = [
            array("I", [0]) * self.cell_count for _ in FEATURE_STATES
        ]
        self.observation_counts = array("I", [0]) * entity_count

    def add_value(
        self, entity_index: int, feature_index: int, value: float
    ) -> None:
        cell = entity_index * self.feature_count + feature_index
        self.value_counts[cell] += 1
        self.value_sums[cell] += value
        self.value_squared_sums[cell] += value * value

    def add_state(
        self, entity_index: int, feature_index: int, state_index: int
    ) -> None:
        cell = entity_index * self.feature_count + feature_index
        self.state_counts[state_index][cell] += 1


def _add_static_features(
    values: list[tuple[int, str, float]],
    feature_names: list[str],
    accumulator: _DenseFeatureAccumulator,
) -> None:
    feature_index = {
        feature_name: index for index, feature_name in enumerate(feature_names)
    }
    for entity_index, name, value in values:
        index = feature_index.get(name)
        if index is None:
            continue
        accumulator.add_state(
            entity_index, index, FEATURE_STATE_INDEX["observed"]
        )
        accumulator.add_value(entity_index, index, value)


def _aggregate_dense_observations(
    dataset_path: Path,
    targets: dict[str, tuple[int, str, str, str, int]],
    feature_names: list[str],
    accumulator: _DenseFeatureAccumulator,
) -> None:
    feature_index = {
        feature_name: index for index, feature_name in enumerate(feature_names)
    }
    observation_filter = _development_entity_filter("entity_id", set(targets))
    for batch in _filtered_batches(
        dataset_path / "observations.parquet",
        ["entity_id", "values", "observation_mask"],
        observation_filter,
        5_000,
    ):
        for row in batch.to_pylist():
            target = targets.get(row["entity_id"])
            if target is None:
                continue
            entity_index, _, _, _, _ = target
            accumulator.observation_counts[entity_index] += 1
            values = dict(row["values"] or [])
            masks = dict(row["observation_mask"] or [])
            for name in set(values) | set(masks):
                field_index = feature_index.get(f"observation.{name}")
                if field_index is None:
                    continue
                value = _number(values.get(name), name)
                raw_state = masks.get(
                    name, "observed" if name in values else "missing"
                )
                state_index = _state_index(raw_state)
                if value is not None and state_index == FEATURE_STATE_INDEX["missing"]:
                    raise ValueError(
                        f"feature value conflicts with missing mask: {name}"
                    )
                accumulator.add_state(entity_index, field_index, state_index)
                if value is not None:
                    accumulator.add_value(entity_index, field_index, value)


def _has_observed_feature(
    entity_index: int,
    feature_names: list[str],
    accumulator: _DenseFeatureAccumulator,
) -> bool:
    for feature_index, feature_name in enumerate(feature_names):
        cell = entity_index * accumulator.feature_count + feature_index
        if accumulator.value_counts[cell]:
            return True
        if any(
            accumulator.state_counts[state][cell]
            for state in range(1, len(FEATURE_STATES))
        ):
            return True
    return False


def _feature_row(
    entity_id: str,
    target: tuple[int, str, str, str, int],
    feature_names: list[str],
    accumulator: _DenseFeatureAccumulator,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    entity_index, split, group_id, class_name, class_id = target
    feature_values: list[float | None] = []
    feature_value_mask: list[bool] = []
    state_counts: list[int] = []
    for feature_index, feature_name in enumerate(feature_names):
        cell = entity_index * accumulator.feature_count + feature_index
        count = accumulator.value_counts[cell]
        total = accumulator.value_sums[cell]
        total_squared = accumulator.value_squared_sums[cell]
        counts = [
            accumulator.state_counts[index][cell]
            for index in range(len(FEATURE_STATES))
        ]
        if feature_name.startswith("observation."):
            recorded_states = sum(counts)
            implicit_missing = (
                accumulator.observation_counts[entity_index] - recorded_states
            )
            if implicit_missing < 0:
                raise ValueError("observation mask count exceeds observation count")
            counts[FEATURE_STATE_INDEX["missing"]] += implicit_missing
        if count:
            mean = total / count
            variance = max(0.0, total_squared / count - mean * mean)
            feature_values.extend((mean, math.sqrt(variance)))
            feature_value_mask.extend((True, True))
        else:
            feature_values.extend((math.nan, math.nan))
            feature_value_mask.extend((False, False))
        state_counts.extend(counts)
    feature_row = {
        "entity_id": entity_id,
        "split": split,
        "feature_values": feature_values,
        "feature_value_mask": feature_value_mask,
        "feature_state_counts": state_counts,
    }
    target_row = {
        "entity_id": entity_id,
        "split": split,
        "class_id": class_id,
        "class_name": class_name,
    }
    group_row = {
        "entity_id": entity_id,
        "group_id": group_id,
        "split": split,
    }
    return feature_row, target_row, group_row


def _write_parquet(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _write_feature_table(
    path: Path,
    entity_ids: list[str],
    splits: list[str],
    feature_values: array,
    feature_value_mask: array,
    feature_state_counts: array,
    feature_count: int,
) -> None:
    value_width = feature_count * 2
    state_width = feature_count * len(FEATURE_STATES)
    values = pa.FixedSizeListArray.from_arrays(
        pa.array(feature_values, type=pa.float32()), list_size=value_width
    )
    mask_values = pa.array(feature_value_mask, type=pa.uint8()).cast(pa.bool_())
    masks = pa.FixedSizeListArray.from_arrays(
        mask_values, list_size=value_width
    )
    states = pa.FixedSizeListArray.from_arrays(
        pa.array(feature_state_counts, type=pa.uint32()), list_size=state_width
    )
    schema = pa.schema(
        [
            ("entity_id", pa.string()),
            ("split", pa.string()),
            ("feature_values", pa.list_(pa.float32(), value_width)),
            ("feature_value_mask", pa.list_(pa.bool_(), value_width)),
            (
                "feature_state_counts",
                pa.list_(pa.uint32(), state_width),
            ),
        ]
    )
    table = pa.Table.from_arrays(
        [
            pa.array(entity_ids, type=pa.string()),
            pa.array(splits, type=pa.string()),
            values,
            masks,
            states,
        ],
        schema=schema,
    )
    pq.write_table(table, path, compression="zstd")


def _connected_components(
    node_indices: list[int], edge_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    parent = {node: node for node in node_indices}
    degree = dict.fromkeys(node_indices, 0)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for edge in edge_rows:
        source = edge["source_index"]
        target = edge["target_index"]
        degree[source] += 1
        degree[target] += 1
        source_root = find(source)
        target_root = find(target)
        if source_root != target_root:
            parent[target_root] = source_root
    components = Counter(find(node) for node in node_indices)
    return {
        "nodes": len(node_indices),
        "edges": len(edge_rows),
        "isolated_nodes": sum(value == 0 for value in degree.values()),
        "connected_components": len(components),
        "largest_component_nodes": max(components.values(), default=0),
    }


def _source_hashes(
    dataset_path: Path,
    source_dir_name: str,
    development_entity_ids: set[str],
) -> dict[str, str]:
    entity_filter = _development_entity_filter(
        "entity_id", development_entity_ids
    )
    label_filter = (
        _development_entity_filter(
            "target_entity_id", development_entity_ids
        )
        & (ds.field("target_type") == "entity_type")
    )
    relation_filter = (
        _development_entity_filter(
            "source_entity_id", development_entity_ids
        )
        & _development_entity_filter(
            "target_entity_id", development_entity_ids
        )
    )
    return {
        f"data/processed/{source_dir_name}/splits.parquet#train-validation": (
            _hash_filtered_parquet(
                dataset_path / "splits.parquet",
                ["capture_id", "group_id", "split"],
                ds.field("split").isin(list(DEVELOPMENT_SPLITS)),
                50_000,
            )
        ),
        f"data/processed/{source_dir_name}/labels.parquet#entity-type-train-validation": (
            _hash_filtered_parquet(
                dataset_path / "labels.parquet",
                ["target_type", "target_entity_id", "value"],
                label_filter,
                50_000,
            )
        ),
        f"data/processed/{source_dir_name}/entities.parquet#train-validation": (
            _hash_filtered_parquet(
                dataset_path / "entities.parquet",
                ["entity_id", "attributes"],
                entity_filter,
                20_000,
            )
        ),
        f"data/processed/{source_dir_name}/observations.parquet#train-validation": (
            _hash_filtered_parquet(
                dataset_path / "observations.parquet",
                ["entity_id", "values", "observation_mask"],
                entity_filter,
                5_000,
            )
        ),
        f"data/processed/{source_dir_name}/relations.parquet#train-validation-endpoints": (
            _hash_filtered_parquet(
                dataset_path / "relations.parquet",
                [
                    "relation_id",
                    "source_entity_id",
                    "target_entity_id",
                    "relation_type",
                    "valid_from_unix_seconds",
                    "valid_to_unix_seconds",
                    "evidence_ids",
                ],
                relation_filter,
                20_000,
            )
        ),
    }


def _assert_source_dataset(
    dataset_path: Path,
    expected_dataset_id: str = "LogRCA-unified-v2-development",
) -> dict[str, Any]:
    manifest = json.loads(
        (dataset_path / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("dataset_id") != expected_dataset_id:
        raise ValueError(
            f"GNN0 tensorizer requires the verified {expected_dataset_id} dataset"
        )
    class_ids, ontology_hash = _load_class_ids(dataset_path.resolve().parents[2])
    if manifest.get("ontology_sha256") != ontology_hash:
        raise ValueError("source dataset uses a different ontology")
    required_columns = {
        "entities.parquet": {"entity_id", "attributes"},
        "observations.parquet": {
            "entity_id",
            "values",
            "observation_mask",
        },
        "relations.parquet": {
            "relation_id",
            "source_entity_id",
            "target_entity_id",
            "relation_type",
            "valid_from_unix_seconds",
            "valid_to_unix_seconds",
            "evidence_ids",
        },
        "labels.parquet": {"target_type", "target_entity_id", "value"},
        "splits.parquet": {"capture_id", "group_id", "split"},
    }
    for filename, expected_columns in required_columns.items():
        path = dataset_path / filename
        if not path.is_file():
            raise FileNotFoundError(f"source dataset is missing {filename}")
        actual_columns = set(pq.ParquetFile(path).schema_arrow.names)
        if not expected_columns.issubset(actual_columns):
            raise ValueError(f"source dataset schema mismatch: {filename}")
    return manifest


def _populate_dataset(
    project_root: Path,
    staging_path: Path,
    source_dir_name: str = INPUT_DIR_NAME,
    tensor_v2: bool = False,
    tensor_version: int = 1,
) -> None:
    source_path = project_root / "data" / "processed" / source_dir_name
    class_ids, ontology_hash = _load_class_ids(project_root)
    source_dataset_id = UNIFIED_DATASET_IDS[source_dir_name]
    _assert_source_dataset(source_path, source_dataset_id)
    split_by_entity, _ = _read_split_maps(source_path)
    source_hashes = _source_hashes(
        source_path, source_dir_name, set(split_by_entity)
    )
    source_manifest_sha256 = _sha256_file(
        source_path / "dataset_manifest.json"
    )
    targets = _read_targets(source_path, split_by_entity, class_ids)
    train_feature_names: set[str] = set()
    validation_feature_names: set[str] = set()
    feature_frequency: Counter[str] = Counter()
    static_values = _discover_static_features(
        source_path,
        targets,
        train_feature_names,
        validation_feature_names,
        feature_frequency,
    )
    rejected_feature_counts = _discover_observation_features(
        source_path,
        targets,
        train_feature_names,
        validation_feature_names,
        feature_frequency,
    )
    feature_names = sorted(
        train_feature_names,
        key=lambda name: (-feature_frequency[name], name),
    )[:MAX_FEATURE_FIELDS]
    feature_names.sort()
    accumulator = _DenseFeatureAccumulator(len(targets), len(feature_names))
    _add_static_features(static_values, feature_names, accumulator)
    _aggregate_dense_observations(
        source_path, targets, feature_names, accumulator
    )
    del static_values
    gc.collect()

    train_counts: Counter[str] = Counter()
    validation_counts: Counter[str] = Counter()
    featureless_by_split: Counter[str] = Counter()
    feature_backed_entity_ids: set[str] = set()
    for entity_id, target in targets.items():
        entity_index, split, _, class_name, _ = target
        if not _has_observed_feature(entity_index, feature_names, accumulator):
            featureless_by_split[split] += 1
            continue
        feature_backed_entity_ids.add(entity_id)
        counts = train_counts if split == "train" else validation_counts
        counts[class_name] += 1

    eligible_classes = {
        name
        for name, count in train_counts.items()
        if count > 0 and validation_counts[name] > 0
    }
    labeled_class_names = {target[3] for target in targets.values()}
    if tensor_v2:
        feature_entity_ids = sorted(targets)
    else:
        feature_entity_ids = [
            entity_id
            for entity_id, target in targets.items()
            if target[3] in eligible_classes
            and entity_id in feature_backed_entity_ids
        ]
    feature_entity_ids.sort()
    feature_splits: list[str] = []
    target_rows = []
    group_rows = []
    row_index = {
        entity_id: index for index, entity_id in enumerate(feature_entity_ids)
    }
    value_width = len(feature_names) * 2
    state_width = len(feature_names) * len(FEATURE_STATES)
    values = array("f", [math.nan]) * (len(feature_entity_ids) * value_width)
    value_mask = array("B", [0]) * (len(feature_entity_ids) * value_width)
    states = array("I", [0]) * (len(feature_entity_ids) * state_width)
    for row_index_value, entity_id in enumerate(feature_entity_ids):
        target = targets[entity_id]
        entity_index, split, group_id, class_name, class_id = target
        feature_splits.append(split)
        target_rows.append(
            {
                "entity_id": entity_id,
                "split": split,
                "class_id": class_id,
                "class_name": class_name,
            }
        )
        group_rows.append(
            {"entity_id": entity_id, "group_id": group_id, "split": split}
        )
        for feature_index, feature_name in enumerate(feature_names):
            source_cell = entity_index * len(feature_names) + feature_index
            value_cell = row_index_value * value_width + feature_index * 2
            state_cell = row_index_value * state_width + feature_index * len(
                FEATURE_STATES
            )
            count = accumulator.value_counts[source_cell]
            if count:
                total = accumulator.value_sums[source_cell]
                total_squared = accumulator.value_squared_sums[source_cell]
                mean = total / count
                variance = max(0.0, total_squared / count - mean * mean)
                values[value_cell] = mean
                values[value_cell + 1] = math.sqrt(variance)
                value_mask[value_cell] = 1
                value_mask[value_cell + 1] = 1
            state_counts = [
                accumulator.state_counts[state][source_cell]
                for state in range(len(FEATURE_STATES))
            ]
            if feature_name.startswith("observation."):
                recorded_states = sum(state_counts)
                implicit_missing = (
                    accumulator.observation_counts[entity_index] - recorded_states
                )
                if implicit_missing < 0:
                    raise ValueError(
                        "observation mask count exceeds observation count"
                    )
                state_counts[FEATURE_STATE_INDEX["missing"]] += implicit_missing
            for state, count_value in enumerate(state_counts):
                states[state_cell + state] = count_value
    feature_backed_counts = Counter(
        targets[entity_id][1] for entity_id in feature_backed_entity_ids
    )
    del targets, accumulator
    gc.collect()

    edge_rows: list[dict[str, Any]] = []
    excluded_scheduled_on = 0
    excluded_missing_feature_endpoints = 0
    excluded_unlabeled_relation_candidates = 0
    relation_candidate_status_counts: Counter[tuple[str, str]] = Counter()
    relation_path = source_path / "relations.parquet"
    relation_columns = (
        [
            "relation_id",
            "source_entity_id",
            "target_entity_id",
            "relation_type",
            "valid_from_unix_seconds",
            "valid_to_unix_seconds",
            "evidence_ids",
        ]
        if tensor_v2
        else ["source_entity_id", "target_entity_id", "relation_type"]
    )
    development_relation_filter = (
        _development_entity_filter(
            "source_entity_id", set(split_by_entity)
        )
        & _development_entity_filter(
            "target_entity_id", set(split_by_entity)
        )
    )
    for batch in _filtered_batches(
        relation_path,
        relation_columns,
        development_relation_filter,
        20_000,
    ):
        for row in batch.to_pylist():
            source_split = split_by_entity.get(row["source_entity_id"], ("", ""))[0]
            target_split = split_by_entity.get(row["target_entity_id"], ("", ""))[0]
            if tensor_v2:
                if (
                    source_split not in DEVELOPMENT_SPLITS
                    or target_split not in DEVELOPMENT_SPLITS
                ):
                    excluded_unlabeled_relation_candidates += 1
                    continue
            elif (
                source_split not in DEVELOPMENT_SPLITS
                or target_split not in DEVELOPMENT_SPLITS
            ):
                continue
            if source_split != target_split:
                raise ValueError("source relation crosses Train/Validation")
            source_index = row_index.get(row["source_entity_id"])
            target_index = row_index.get(row["target_entity_id"])
            if source_index is None or target_index is None:
                if tensor_v2:
                    excluded_unlabeled_relation_candidates += 1
                else:
                    excluded_missing_feature_endpoints += 1
                continue
            if feature_splits[source_index] != feature_splits[target_index]:
                raise ValueError("tensorized graph edge crosses Train/Validation")
            if tensor_v2:
                relation_type = row["relation_type"]
                if relation_type == "declares" and row["valid_from_unix_seconds"] is None:
                    edge_status = "declarative_static_candidate"
                elif row["valid_from_unix_seconds"] is not None:
                    edge_status = "temporal_snapshot_required"
                else:
                    edge_status = "validity_unverified"
                relation_candidate_status_counts[
                    (feature_splits[source_index], edge_status)
                ] += 1
                edge_rows.append(
                    {
                        "source_index": source_index,
                        "target_index": target_index,
                        "source_entity_id": row["source_entity_id"],
                        "target_entity_id": row["target_entity_id"],
                        "relation_id": row["relation_id"],
                        "relation_type": relation_type,
                        "valid_from_unix_seconds": row[
                            "valid_from_unix_seconds"
                        ],
                        "valid_to_unix_seconds": row[
                            "valid_to_unix_seconds"
                        ],
                        "evidence_ids": row["evidence_ids"],
                        "split": feature_splits[source_index],
                        "edge_status": edge_status,
                        "both_endpoints_feature_backed": (
                            row["source_entity_id"] in feature_backed_entity_ids
                            and row["target_entity_id"] in feature_backed_entity_ids
                        ),
                    }
                )
            elif row["relation_type"] == "scheduled_on":
                excluded_scheduled_on += 1
            else:
                edge_rows.append(
                    {
                        "source_index": source_index,
                        "target_index": target_index,
                        "split": feature_splits[source_index],
                    }
                )
    feature_spec = {
        "feature_names": feature_names,
        "excluded_train_features_due_to_dimension_cap": sorted(
            train_feature_names - set(feature_names)
        ),
        "maximum_train_feature_fields": MAX_FEATURE_FIELDS,
        "value_columns_per_feature": ["mean", "population_stddev"],
        "state_order": list(FEATURE_STATES),
        "state_counts_per_feature": len(FEATURE_STATES),
        "static_numeric_attributes_allowlist": sorted(STATIC_NUMERIC_ATTRIBUTES),
        "excluded_feature_names": sorted(rejected_feature_counts),
        "feature_source_policy": (
            "Numeric observation values and the allowlisted numeric Host capacity "
            "attributes only. Entity labels, IDs, names, provenance, source IDs, "
            "payload text and representation are not input features."
        ),
        "graph_edge_policy": (
            (
                "graph-edges.parquet is a same-split Train/Validation relation "
                "candidate ledger, not a model adjacency. It preserves relation "
                "type, time and evidence for audit; relation metadata is not a "
                "learned feature. Temporal edges require an aligned snapshot, and "
                "no candidate edge is marked training-eligible."
            )
            if tensor_v2
            else
            "Use only same-split Train/Validation edges whose endpoints are retained; "
            "relation types are not encoded and scheduled_on is excluded as a "
            "potential Task/Host label shortcut."
        ),
    }
    feature_spec_path = staging_path / "feature-spec.json"
    feature_spec_path.write_text(
        json.dumps(feature_spec, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    _write_feature_table(
        staging_path / "features.parquet",
        feature_entity_ids,
        feature_splits,
        values,
        value_mask,
        states,
        len(feature_names),
    )
    _write_parquet(staging_path / "targets.parquet", target_rows, TARGET_SCHEMA)
    _write_parquet(staging_path / "groups.parquet", group_rows, GROUP_SCHEMA)
    _write_parquet(
        staging_path / "graph-edges.parquet",
        edge_rows,
        EDGE_CANDIDATE_SCHEMA if tensor_v2 else EDGE_SCHEMA,
    )

    class_coverage = {
        name: {
            "train_featured_entities": train_counts[name],
            "validation_featured_entities": validation_counts[name],
            "eligible_for_development": name in eligible_classes,
        }
        for name in sorted(
            labeled_class_names,
            key=class_ids.__getitem__,
        )
    }
    dataset_id = f"LogRCA-GNN0-development-tensors-v{tensor_version}"
    metrics = {
        "dataset_id": dataset_id,
        "source_dataset_id": source_dataset_id,
        "seed": 1305,
        "test_access": "no Test feature or label rows were tensorized",
        "source_dataset_manifest_sha256": source_manifest_sha256,
        "source_scan_policy": (
            "Train/Validation-only Arrow predicates; source hashes cover only "
            "the filtered development projections."
        ),
        "counts": {
            "ontology_classes": len(class_ids),
            "labeled_classes_before_feature_filter": len(labeled_class_names),
            "development_eligible_classes": len(eligible_classes),
            "train_entities": sum(split == "train" for split in feature_splits),
            "validation_entities": sum(
                split == "validation" for split in feature_splits
            ),
            "train_feature_backed_entities": feature_backed_counts["train"],
            "validation_feature_backed_entities": feature_backed_counts[
                "validation"
            ],
            "featureless_labeled_entities": dict(featureless_by_split),
            "feature_dimensions": len(feature_names) * 2,
            "numeric_source_fields": len(feature_names),
            "train_fields_not_seen_in_validation": len(
                train_feature_names - validation_feature_names
            ),
            "validation_only_fields_excluded": len(
                validation_feature_names - train_feature_names
            ),
            "excluded_feature_field_occurrences": dict(rejected_feature_counts),
            "scheduled_on_edges_excluded": excluded_scheduled_on,
            "edges_excluded_for_missing_feature_endpoints": (
                excluded_missing_feature_endpoints
            ),
            "graph_edges": len(edge_rows),
            "candidate_unlabeled_relations_excluded": (
                excluded_unlabeled_relation_candidates
            ),
            "candidate_relation_status_counts": {
                f"{split}:{status}": count
                for (split, status), count in sorted(
                    relation_candidate_status_counts.items()
                )
            },
            "graph_edges_used_for_training": 0 if tensor_v2 else len(edge_rows),
            (
                "candidate_topology_connectivity_by_split"
                if tensor_v2
                else "graph_connectivity_by_split"
            ): {
                split: _connected_components(
                    [
                        index
                        for index, row_split in enumerate(feature_splits)
                        if row_split == split
                    ],
                    [
                        edge
                        for edge in edge_rows
                        if edge["split"] == split
                    ],
                )
                for split in ("train", "validation")
            },
        },
        "class_coverage": class_coverage,
        "grouped_count_uncertainty": (
            "not applicable to deterministic tensorization counts; no model "
            "performance estimate or confidence interval was produced"
        ),
        "source_checksums": source_hashes,
    }
    (staging_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    output_hashes = {
        name: _sha256_file(staging_path / name) for name in OUTPUT_FILES
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": metrics["dataset_id"],
        "source_dataset": source_dir_name,
        "source_dataset_manifest_sha256": source_manifest_sha256,
        "ontology_sha256": ontology_hash,
        "seed": 1305,
        "git_head": _git_head(project_root),
        "generator": {
            "command": [
                "python",
                "main.py",
                (
                    "build-gnn0-tensors"
                    if tensor_version == 1
                    else f"build-gnn0-tensors-v{tensor_version}"
                ),
            ],
            "python_version": platform.python_version(),
            "pyarrow_version": pa.__version__,
            "adapter_sha256": _sha256_file(Path(__file__)),
        },
        "split_policy": (
            (
                f"Preserve {source_dir_name} group splits; include all labeled Train and "
                "Validation entities, including featureless nodes for topology audit. "
                "Arrow source scans materialize only Train/Validation rows."
            )
            if tensor_v2
            else
            "Preserve unified-v2 group splits; include only Train and Validation "
            "labels with at least one finite, observed feature. Arrow source scans "
            "materialize only Train/Validation rows; Test rows are not read."
        ),
        "source_scan_policy": (
            "Source Parquet filters are applied before row materialization; source "
            "checksums hash only Train/Validation projections."
        ),
        "source_checksums": source_hashes,
        "output_sha256": output_hashes,
    }
    (staging_path / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    del split_by_entity, validation_feature_names, train_feature_names
    del feature_entity_ids, feature_splits, target_rows, group_rows, row_index
    del values, value_mask, states, edge_rows
    gc.collect()
    verify_dataset(staging_path)


def build_dataset(
    project_root: Path,
    output_dir_name: str = OUTPUT_DIR_NAME,
) -> Path:
    tensor_versions = {
        OUTPUT_DIR_NAME: 1,
        OUTPUT_DIR_NAME_V2: 2,
        OUTPUT_DIR_NAME_V3: 3,
        OUTPUT_DIR_NAME_V4: 4,
        OUTPUT_DIR_NAME_V5: 5,
        OUTPUT_DIR_NAME_V6: 6,
        OUTPUT_DIR_NAME_V7: 7,
        OUTPUT_DIR_NAME_V8: 8,
    }
    if output_dir_name not in tensor_versions:
        raise ValueError(f"unsupported immutable GNN0 tensor bundle: {output_dir_name}")
    tensor_version = tensor_versions[output_dir_name]
    tensor_v2 = tensor_version >= 2
    source_dir_name = {
        1: INPUT_DIR_NAME,
        2: INPUT_DIR_NAME_V2,
        3: INPUT_DIR_NAME_V2,
        4: INPUT_DIR_NAME_V4,
        5: INPUT_DIR_NAME_V5,
        6: INPUT_DIR_NAME_V6,
        7: INPUT_DIR_NAME_V7,
        8: INPUT_DIR_NAME_V8,
    }[tensor_version]
    output_path = project_root / "data" / "processed" / output_dir_name
    staging_path = output_path.with_name(output_path.name + ".staging")
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(
            f"refusing to overwrite tensor dataset: {output_path if output_path.exists() else staging_path}"
        )
    class_ids, _ = _load_class_ids(project_root)
    if len(class_ids) != 100:
        raise ValueError("tensorization requires the official 100-class mapping")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path.mkdir(parents=True)
    try:
        _populate_dataset(
            project_root,
            staging_path,
            source_dir_name=source_dir_name,
            tensor_v2=tensor_v2,
            tensor_version=tensor_version,
        )
        os.replace(staging_path, output_path)
    except Exception:
        shutil.rmtree(staging_path, ignore_errors=True)
        raise
    return output_path


def verify_training_bundle_outputs(
    dataset_path: Path,
    expected_dataset_id: str,
) -> dict[str, Any]:
    training_bundles = {
        "LogRCA-GNN0-development-tensors-v5": INPUT_DIR_NAME_V5,
        "LogRCA-GNN0-development-tensors-v6": INPUT_DIR_NAME_V6,
        "LogRCA-GNN0-development-tensors-v7": INPUT_DIR_NAME_V7,
        "LogRCA-GNN0-development-tensors-v8": INPUT_DIR_NAME_V8,
    }
    source_dataset = training_bundles.get(expected_dataset_id)
    if source_dataset is None:
        raise ValueError("training requires a retained V5, V6, V7, or V8 development tensor bundle")
    manifest = json.loads(
        (dataset_path / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    metrics = json.loads(
        (dataset_path / "metrics.json").read_text(encoding="utf-8")
    )
    if (
        manifest.get("dataset_id") != expected_dataset_id
        or metrics.get("dataset_id") != expected_dataset_id
        or manifest.get("source_dataset") != source_dataset
        or metrics.get("source_dataset_id")
        != UNIFIED_DATASET_IDS[manifest.get("source_dataset")]
        or metrics.get("test_access")
        != "no Test feature or label rows were tensorized"
    ):
        raise ValueError("development tensor bundle provenance contract mismatch")
    output_hashes = manifest.get("output_sha256")
    if not isinstance(output_hashes, dict) or set(output_hashes) != set(OUTPUT_FILES):
        raise ValueError("development tensor bundle output manifest is incomplete")
    for filename, expected_hash in output_hashes.items():
        if _sha256_file(dataset_path / filename) != expected_hash:
            raise ValueError(f"tensor output checksum mismatch: {filename}")

    row_counts = {
        pq.read_metadata(dataset_path / f"{name}.parquet").num_rows
        for name in ("features", "targets", "groups")
    }
    if len(row_counts) != 1:
        raise ValueError("feature, target and group row counts do not match")
    counts = metrics["counts"]
    development_rows = counts["train_entities"] + counts["validation_entities"]
    if row_counts != {development_rows}:
        raise ValueError("tensor rows differ from declared Train/Validation counts")
    if counts["graph_edges_used_for_training"] != 0:
        raise ValueError("unverified graph relations cannot be a training adjacency")
    return metrics


def verify_dataset(dataset_path: Path) -> dict[str, Any]:
    manifest = json.loads(
        (dataset_path / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    project_root = dataset_path.resolve().parents[2]
    source_dir_name = manifest["source_dataset"]
    if manifest["dataset_id"] not in {
        "LogRCA-GNN0-development-tensors-v1",
        "LogRCA-GNN0-development-tensors-v2",
        "LogRCA-GNN0-development-tensors-v3",
        "LogRCA-GNN0-development-tensors-v4",
        "LogRCA-GNN0-development-tensors-v5",
        "LogRCA-GNN0-development-tensors-v6",
        "LogRCA-GNN0-development-tensors-v7",
        "LogRCA-GNN0-development-tensors-v8",
    }:
        raise ValueError("tensor bundle references an unsupported dataset version")
    tensor_v2 = manifest["dataset_id"] != "LogRCA-GNN0-development-tensors-v1"
    if source_dir_name not in UNIFIED_DATASET_IDS:
        raise ValueError("tensor bundle references an unsupported unified dataset")
    expected_source_dataset_id = UNIFIED_DATASET_IDS[source_dir_name]
    source_path = project_root / "data" / "processed" / source_dir_name
    class_ids, ontology_hash = _load_class_ids(project_root)
    _assert_source_dataset(source_path, expected_source_dataset_id)
    if manifest["ontology_sha256"] != ontology_hash:
        raise ValueError("tensor dataset ontology checksum mismatch")
    source_manifest_sha256 = _sha256_file(
        source_path / "dataset_manifest.json"
    )
    if source_manifest_sha256 != manifest["source_dataset_manifest_sha256"]:
        raise ValueError("source dataset manifest checksum mismatch")
    split_by_entity, _ = _read_split_maps(source_path)
    if (
        _source_hashes(source_path, source_dir_name, set(split_by_entity))
        != manifest["source_checksums"]
    ):
        raise ValueError("tensor dataset source checksum mismatch")
    for filename, expected_hash in manifest["output_sha256"].items():
        if _sha256_file(dataset_path / filename) != expected_hash:
            raise ValueError(f"tensor output checksum mismatch: {filename}")

    spec = json.loads(
        (dataset_path / "feature-spec.json").read_text(encoding="utf-8")
    )
    feature_names = spec["feature_names"]
    if any(not _safe_feature_name(name.split(".", 1)[-1]) for name in feature_names):
        raise ValueError("supervision or identity field leaked into feature names")
    feature_file = pq.ParquetFile(dataset_path / "features.parquet")
    target_file = pq.ParquetFile(dataset_path / "targets.parquet")
    group_file = pq.ParquetFile(dataset_path / "groups.parquet")
    row_counts = {
        pq.read_metadata(dataset_path / f"{name}.parquet").num_rows
        for name in ("features", "targets", "groups")
    }
    if len(row_counts) != 1:
        raise ValueError("feature, target and group row counts do not match")
    feature_value_size = len(feature_names) * 2
    state_count_size = len(feature_names) * len(FEATURE_STATES)
    group_split: dict[str, str] = {}
    metrics = json.loads((dataset_path / "metrics.json").read_text(encoding="utf-8"))
    split_by_index: list[str] = []
    entity_id_by_index: list[str] = []
    train_count = 0
    validation_count = 0
    previous_entity_id: str | None = None
    feature_batches = feature_file.iter_batches(batch_size=5_000)
    target_batches = target_file.iter_batches(batch_size=5_000)
    group_batches = group_file.iter_batches(batch_size=5_000)
    for feature_batch, target_batch, group_batch in zip(
        feature_batches, target_batches, group_batches
    ):
        feature_rows = feature_batch.to_pylist()
        target_rows = target_batch.to_pylist()
        group_rows = group_batch.to_pylist()
        if not (len(feature_rows) == len(target_rows) == len(group_rows)):
            raise ValueError("feature, target and group batch sizes differ")
        for feature, target, group in zip(feature_rows, target_rows, group_rows):
            entity_id = feature["entity_id"]
            if (
                entity_id != target["entity_id"]
                or entity_id != group["entity_id"]
                or (previous_entity_id is not None and entity_id <= previous_entity_id)
            ):
                raise ValueError("feature, target and group entity orders differ")
            previous_entity_id = entity_id
            split = feature["split"]
            if split not in {"train", "validation"} or target["split"] != split:
                raise ValueError("Test data was included in development tensors")
            if group["split"] != split:
                raise ValueError("tensor group split differs from feature split")
            if target["class_name"] not in class_ids:
                raise ValueError("tensor target is outside the official ontology")
            previous = group_split.setdefault(group["group_id"], split)
            if previous != split:
                raise ValueError("a tensorized group crosses Train/Validation")
            if (
                len(feature["feature_values"]) != feature_value_size
                or len(feature["feature_value_mask"]) != feature_value_size
                or len(feature["feature_state_counts"]) != state_count_size
            ):
                raise ValueError("tensor feature vector has an inconsistent dimension")
            for value, mask in zip(
                feature["feature_values"], feature["feature_value_mask"]
            ):
                if mask and (value is None or not math.isfinite(value)):
                    raise ValueError("observed tensor value is missing or non-finite")
                if not mask and (value is None or not math.isnan(value)):
                    raise ValueError("missing tensor value must be NaN and explicitly masked")
            if any(value < 0 for value in feature["feature_state_counts"]):
                raise ValueError("tensor feature state count is negative")
            split_by_index.append(split)
            entity_id_by_index.append(entity_id)
            if split == "train":
                train_count += 1
            else:
                validation_count += 1
    graph_edge_count = 0
    for batch in pq.ParquetFile(dataset_path / "graph-edges.parquet").iter_batches(
        batch_size=20_000
    ):
        for edge in batch.to_pylist():
            if (
                edge["source_index"] < 0
                or edge["source_index"] >= len(split_by_index)
                or edge["target_index"] < 0
                or edge["target_index"] >= len(split_by_index)
            ):
                raise ValueError("tensor graph edge endpoint is out of range")
            if (
                split_by_index[edge["source_index"]] != edge["split"]
                or split_by_index[edge["target_index"]] != edge["split"]
            ):
                raise ValueError("tensor graph edge crosses Train/Validation")
            if tensor_v2:
                if (
                    edge["source_entity_id"]
                    != entity_id_by_index[edge["source_index"]]
                    or edge["target_entity_id"]
                    != entity_id_by_index[edge["target_index"]]
                    or edge["split"] not in {"train", "validation"}
                    or edge["relation_type"] not in {
                        "declares",
                        "scheduled_on",
                        "hosts",
                        "serves",
                        "calls",
                        "contains",
                        "dispatches",
                    }
                    or not edge["evidence_ids"]
                    or edge["edge_status"]
                    not in {
                        "declarative_static_candidate",
                        "temporal_snapshot_required",
                        "validity_unverified",
                    }
                ):
                    raise ValueError("invalid graph relation candidate record")
            graph_edge_count += 1
    if metrics["counts"]["train_entities"] != train_count:
        raise ValueError("tensor Train count differs from metrics")
    if metrics["counts"]["validation_entities"] != validation_count:
        raise ValueError("tensor Validation count differs from metrics")
    if metrics["counts"]["graph_edges"] != graph_edge_count:
        raise ValueError("tensor graph edge count differs from metrics")
    if tensor_v2 and metrics["counts"]["graph_edges_used_for_training"] != 0:
        raise ValueError("unaligned candidate relations cannot be a training adjacency")
    return {
        "dataset_path": str(dataset_path),
        "train_entities": train_count,
        "validation_entities": validation_count,
        "eligible_classes": metrics["counts"]["development_eligible_classes"],
        "feature_dimensions": metrics["counts"]["feature_dimensions"],
        "graph_edges": graph_edge_count,
        "test_rows": 0,
    }
