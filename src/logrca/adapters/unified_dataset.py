from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from logrca.schema import (
    ACTION_SCHEMA,
    ENTITY_SCHEMA,
    INCIDENT_SCHEMA,
    LABEL_SCHEMA,
    OBSERVATION_SCHEMA,
    RELATION_SCHEMA,
    SCHEMA_VERSION,
    SPLIT_SCHEMA,
)

BUNDLE_NAMES = (
    "rcaeval-re1-ss",
    "kubeobjects-expanded",
    "google-clusterdata-2011-2-host-tasks",
    "local-runtime-captures",
)
V3_BUNDLE_NAMES = (
    "rcaeval-re1-ss",
    "kubeobjects-expanded-v2",
    "google-clusterdata-2011-2-host-tasks-v2",
    "local-runtime-captures",
)
V4_BUNDLE_NAMES = (
    "rcaeval-re1-ss",
    "kubeobjects-expanded-v3",
    "google-clusterdata-2011-2-host-tasks-v2",
    "local-runtime-captures",
)
V5_BUNDLE_NAMES = (
    "rcaeval-re1-ss",
    "kubeobjects-expanded-v4",
    "google-clusterdata-2011-2-host-tasks-v2",
    "local-runtime-captures",
)
V6_BUNDLE_NAMES = (
    "rcaeval-re1-ss",
    "kubeobjects-expanded-v5",
    "google-clusterdata-2011-2-host-tasks-v2",
    "local-runtime-captures",
)
V7_BUNDLE_NAMES = V6_BUNDLE_NAMES
V8_BUNDLE_NAMES = (
    "rcaeval-re1-ss",
    "kubeobjects-expanded-v6",
    "google-clusterdata-2011-2-host-tasks-v2",
    "local-runtime-captures",
)
V7_SPLIT_REASSIGNMENTS = {
    "kubeobjects-expanded-v5::858c2f471907955d04db914b54db419eea89f926ed6f1b8947ad488e6dfb527e": (
        "train",
        "validation",
    ),
    "kubeobjects-expanded-v5::bc44b858e78b66062fd6535c546159df78b2636c4e2855d70865a26faca48bca": (
        "train",
        "validation",
    ),
    "kubeobjects-expanded-v5::ba6e549c4841e51a40a62f050a3283fb710f36ffbf3751c8f648129dfe49e103": (
        "train",
        "validation",
    ),
    "kubeobjects-expanded-v5::8c8c2271a3faa857fded77b5c9cbe9bf9dab97d2a69b02786e4bfa1b114e079f": (
        "train",
        "validation",
    ),
    "kubeobjects-expanded-v5::82f8f9333b6bf33e0fe54bbffce9810a4f7ac0406f52dd375f1775343d2e9fd2": (
        "train",
        "validation",
    ),
    "kubeobjects-expanded-v5::7651297f44d57d364c9304d2f0f210e1c8949b4246a62c3ab9861c26ba0d4bf0": (
        "test",
        "validation",
    ),
    "kubeobjects-expanded-v5::7edabb54ffd1c5fd3a3ae8de9f966986d144875eb63f1f8d5beac561cce40c2b": (
        "test",
        "validation",
    ),
    "kubeobjects-expanded-v5::09dc9f7ea985305cb1b63ab71d4d1464922086be824b443b9674547dc40a0aa5": (
        "test",
        "validation",
    ),
    "kubeobjects-expanded-v5::24f3aa467bd9adb4c6b33a63b0128ff1a2d3fa45f10c4788069c46cf3c4d9a9d": (
        "test",
        "validation",
    ),
    "kubeobjects-expanded-v5::418aed836b5e9935206b2c29f06ce318346eb97275b872a5bf437c323cc881c6": (
        "test",
        "validation",
    ),
    "kubeobjects-expanded-v5::5e9da351552d0443a66199cd2e659a8e44cf75710e5e61399b62fbf8fc8803f1": (
        "test",
        "validation",
    ),
    "kubeobjects-expanded-v5::69dd649d40409d97488a2c4208978f520a0c8dd029c2007d2c8b222f38ffd68f": (
        "train",
        "validation",
    ),
    "kubeobjects-expanded-v5::e7358f88bb926d5227209a6d0c930de7f07587b03bf5fdafb1200c2b87ac95a9": (
        "train",
        "validation",
    ),
    "kubeobjects-expanded-v5::c41104495f4cb2239257a54c45de3fee09d5955b9210bfb91a90f3c7f607de31": (
        "train",
        "validation",
    ),
    "kubeobjects-expanded-v5::dfebedb28d5481a6357d054aabb431b81be0dd1b33bc9eaf349e361bf5e44200": (
        "train",
        "test",
    ),
    "kubeobjects-expanded-v5::43c31a5979507645ea9ecd5fd84d58d66fccd0546285827429e3a196590b0a71": (
        "train",
        "test",
    ),
}
V8_SPLIT_REASSIGNMENTS = {
    group_id.replace(
        "kubeobjects-expanded-v5::",
        "kubeobjects-expanded-v6::",
        1,
    ): assignment
    for group_id, assignment in V7_SPLIT_REASSIGNMENTS.items()
}
OUTPUT_DIR_NAME = "unified-v2"
OUTPUT_FILES = (
    "entities.parquet",
    "observations.parquet",
    "relations.parquet",
    "labels.parquet",
    "splits.parquet",
    "incidents.parquet",
    "actions.parquet",
    "class-coverage.csv",
    "metrics.json",
)
INDEPENDENT_IDENTITY_STATUSES = {
    "authoritative_uid",
    "resolved",
    "trace_scoped_machine_id",
    "trace_scoped_job_task_id",
}
FORBIDDEN_FEATURE_KEYS = {
    "class_id",
    "entity_type",
    "fault_type",
    "kind",
    "label",
    "root_cause",
    "target_type",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_id(bundle_id: str, table: str, source_id: str) -> str:
    digest = hashlib.sha256(
        "\0".join((SCHEMA_VERSION, bundle_id, table, source_id)).encode("utf-8")
    ).hexdigest()
    return f"{bundle_id}:{digest}"


def _qualified(bundle_id: str, value: str | None) -> str | None:
    return f"{bundle_id}::{value}" if value is not None else None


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


def _load_class_ids(project_root: Path) -> tuple[dict[str, int], str]:
    mapping_path = project_root / "configs" / "class-mapping.json"
    ontology_path = project_root / "configs" / "ontology.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    ontology_hash = _sha256_file(ontology_path)
    if mapping["ontology_sha256"] != ontology_hash:
        raise ValueError("ontology checksum differs from the preserved class mapping")
    class_ids = {
        name: int(class_id) for class_id, name in mapping["class_ids"].items()
    }
    if len(class_ids) != 100:
        raise ValueError("official 100-class mapping is malformed")
    return class_ids, ontology_hash


def _verify_source_bundle(bundle_path: Path, ontology_hash: str) -> dict[str, Any]:
    manifest_path = bundle_path / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"source bundle uses an unsupported schema: {bundle_path.name}")
    if manifest.get("ontology_sha256") != ontology_hash:
        raise ValueError(f"source bundle ontology differs: {bundle_path.name}")
    for filename, expected_hash in manifest.get("sha256", {}).items():
        path = bundle_path / filename
        if not path.is_file() or _sha256_file(path) != expected_hash:
            raise ValueError(
                f"source bundle output checksum mismatch: {bundle_path.name}/{filename}"
            )
    for filename in OUTPUT_FILES:
        if not (bundle_path / filename).is_file():
            raise FileNotFoundError(f"source bundle lacks {filename}: {bundle_path.name}")
    return manifest


def _source_input_hashes(
    project_root: Path, bundle_name: str
) -> tuple[Path, dict[str, str], dict[str, Any]]:
    bundle_path = project_root / "data" / "processed" / bundle_name
    class_ids, ontology_hash = _load_class_ids(project_root)
    manifest = _verify_source_bundle(bundle_path, ontology_hash)
    files = [
        bundle_path / filename
        for filename in (*OUTPUT_FILES, "dataset_manifest.json")
    ]
    hashes = {
        f"data/processed/{bundle_name}/{path.name}": _sha256_file(path)
        for path in files
    }
    if len(class_ids) != 100:
        raise ValueError("source class mapping is incomplete")
    return bundle_path, hashes, manifest


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def _split_maps(
    split_rows: list[dict[str, str]],
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    by_capture: dict[str, dict[str, str]] = {}
    by_group: dict[str, str] = {}
    for row in split_rows:
        capture_id = row["capture_id"]
        group_id = row["group_id"]
        if capture_id in by_capture:
            raise ValueError(f"source split has duplicate capture ID: {capture_id}")
        if group_id in by_group and by_group[group_id] != row["split"]:
            raise ValueError(f"source split group crosses splits: {group_id}")
        by_capture[capture_id] = row
        by_group[group_id] = row["split"]
    return by_capture, by_group


def _resolve_entity_split(
    entity: dict[str, Any],
    by_capture: dict[str, dict[str, str]],
    by_group: dict[str, str],
) -> tuple[str, str]:
    for candidate in (entity["entity_id"], entity.get("source_case_id")):
        if candidate is not None and candidate in by_capture:
            row = by_capture[candidate]
            return row["split"], row["group_id"]
    group_id = entity.get("collection_group_id")
    if group_id is not None and group_id in by_group:
        return by_group[group_id], group_id
    raise ValueError(f"source entity has no resolvable split: {entity['entity_id']}")


def _write_parquet(
    path: Path, rows: list[dict[str, Any]], schema: pa.Schema
) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _merge_small_tables(
    bundle_paths: dict[str, Path],
    table_name: str,
    entity_maps: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for bundle_id, bundle_path in bundle_paths.items():
        rows = _read_rows(bundle_path / f"{table_name}.parquet")
        if table_name == "entities":
            for row in rows:
                old_id = row["entity_id"]
                row["entity_id"] = entity_maps[bundle_id][old_id]
                for field in ("deployment_id", "source_case_id", "collection_group_id"):
                    row[field] = _qualified(bundle_id, row.get(field))
                merged.append(row)
        elif table_name == "labels":
            for row in rows:
                row["label_id"] = _stable_id(bundle_id, "label", row["label_id"])
                old_target_id = row["target_id"]
                old_target_entity_id = row.get("target_entity_id")
                if old_target_entity_id is not None:
                    if old_target_entity_id not in entity_maps[bundle_id]:
                        raise ValueError(
                            f"label target entity is absent from {bundle_id}: "
                            f"{old_target_entity_id}"
                        )
                    row["target_entity_id"] = entity_maps[bundle_id][old_target_entity_id]
                if old_target_id in entity_maps[bundle_id]:
                    row["target_id"] = entity_maps[bundle_id][old_target_id]
                else:
                    row["target_id"] = _qualified(bundle_id, old_target_id)
                for field in ("deployment_id", "collection_group_id"):
                    row[field] = _qualified(bundle_id, row.get(field))
                merged.append(row)
        elif table_name == "relations":
            for row in rows:
                source_id = row["source_entity_id"]
                target_id = row["target_entity_id"]
                if source_id not in entity_maps[bundle_id] or target_id not in entity_maps[bundle_id]:
                    raise ValueError(f"relation endpoint is missing from {bundle_id}")
                row["relation_id"] = _stable_id(
                    bundle_id, "relation", row["relation_id"]
                )
                row["source_entity_id"] = entity_maps[bundle_id][source_id]
                row["target_entity_id"] = entity_maps[bundle_id][target_id]
                row["deployment_id"] = _qualified(
                    bundle_id, row.get("deployment_id")
                )
                merged.append(row)
        elif table_name == "incidents":
            for row in rows:
                source_incident_id = row["incident_id"]
                row["incident_id"] = entity_maps[bundle_id].get(
                    source_incident_id,
                    _stable_id(bundle_id, "incident", source_incident_id),
                )
                for field in (
                    "source_case_id",
                    "application_family",
                    "collection_group_id",
                    "deployment_id",
                ):
                    row[field] = _qualified(bundle_id, row.get(field))
                merged.append(row)
        elif table_name == "actions":
            for row in rows:
                source_incident_id = row.get("incident_id")
                if source_incident_id is not None:
                    row["incident_id"] = entity_maps[bundle_id].get(
                        source_incident_id,
                        _stable_id(bundle_id, "incident", source_incident_id),
                    )
                target_entity_id = row.get("target_entity_id")
                if target_entity_id is not None:
                    if target_entity_id not in entity_maps[bundle_id]:
                        raise ValueError(f"action target is missing from {bundle_id}")
                    row["target_entity_id"] = entity_maps[bundle_id][target_entity_id]
                row["action_id"] = _stable_id(bundle_id, "action", row["action_id"])
                row["deployment_id"] = _qualified(
                    bundle_id, row.get("deployment_id")
                )
                merged.append(row)
    return merged


def _write_merged_observations(
    staging_path: Path,
    bundle_paths: dict[str, Path],
    entity_maps: dict[str, dict[str, str]],
    observation_counts: Counter[str],
) -> int:
    output_path = staging_path / "observations.parquet"
    total = 0
    with pq.ParquetWriter(
        output_path, OBSERVATION_SCHEMA, compression="zstd"
    ) as writer:
        for bundle_id, bundle_path in bundle_paths.items():
            parquet_file = pq.ParquetFile(bundle_path / "observations.parquet")
            for batch in parquet_file.iter_batches(batch_size=50_000):
                output_rows = []
                for row in batch.to_pylist():
                    old_entity_id = row["entity_id"]
                    if old_entity_id not in entity_maps[bundle_id]:
                        raise ValueError(
                            f"observation entity is missing from {bundle_id}: {old_entity_id}"
                        )
                    row["observation_id"] = _stable_id(
                        bundle_id, "observation", row["observation_id"]
                    )
                    row["entity_id"] = entity_maps[bundle_id][old_entity_id]
                    row["window_id"] = _qualified(bundle_id, row.get("window_id"))
                    for field in ("deployment_id", "collection_group_id"):
                        row[field] = _qualified(bundle_id, row.get(field))
                    observation_counts[row["entity_id"]] += 1
                    output_rows.append(row)
                if output_rows:
                    writer.write_table(
                        pa.Table.from_pylist(output_rows, schema=OBSERVATION_SCHEMA)
                    )
                    total += len(output_rows)
        if total == 0:
            writer.write_table(pa.Table.from_pylist([], schema=OBSERVATION_SCHEMA))
    return total


def _write_merged_splits(
    path: Path,
    bundle_paths: dict[str, Path],
    source_entities: dict[str, list[dict[str, Any]]],
    entity_maps: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    for bundle_id, bundle_path in bundle_paths.items():
        by_capture, by_group = _split_maps(
            _read_rows(bundle_path / "splits.parquet")
        )
        for entity in source_entities[bundle_id]:
            split, source_group_id = _resolve_entity_split(
                entity, by_capture, by_group
            )
            merged.append(
                {
                    "capture_id": entity_maps[bundle_id][entity["entity_id"]],
                    "group_id": _qualified(bundle_id, source_group_id) or "",
                    "split": split,
                }
            )
    if len({row["capture_id"] for row in merged}) != len(merged):
        raise ValueError("unified split table contains duplicate entity IDs")
    _write_parquet(path, merged, SPLIT_SCHEMA)
    return merged


def _apply_split_reassignments(
    split_rows: list[dict[str, str]],
    reassignments: dict[str, tuple[str, str]],
) -> None:
    rows_by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in split_rows:
        rows_by_group[row["group_id"]].append(row)
    missing_groups = set(reassignments) - set(rows_by_group)
    if missing_groups:
        raise ValueError(
            f"split reassignment references absent groups: {sorted(missing_groups)}"
        )
    for group_id, (expected_split, destination_split) in reassignments.items():
        rows = rows_by_group[group_id]
        if {row["split"] for row in rows} != {expected_split}:
            raise ValueError(
                f"split reassignment source changed for group: {group_id}"
            )
        for row in rows:
            row["split"] = destination_split


def _write_class_coverage(
    path: Path,
    class_ids: dict[str, int],
    entities: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    splits: list[dict[str, str]],
    observation_counts: Counter[str],
) -> None:
    split_by_entity = {row["capture_id"]: row["split"] for row in splits}
    split_group_by_entity = {row["capture_id"]: row["group_id"] for row in splits}
    entity_by_id = {row["entity_id"]: row for row in entities}
    label_counts: Counter[tuple[str, str]] = Counter()
    independent_entities: dict[tuple[str, str], set[str]] = defaultdict(set)
    groups_by_class: dict[str, set[str]] = defaultdict(set)
    split_groups_by_class: dict[str, set[str]] = defaultdict(set)
    sources_by_class: dict[str, set[str]] = defaultdict(set)
    bundles_by_class: dict[str, set[str]] = defaultdict(set)
    representations: dict[str, Counter[str]] = defaultdict(Counter)
    label_sources: dict[str, set[str]] = defaultdict(set)
    observations_by_class: Counter[str] = Counter()
    for label in labels:
        if label["target_type"] != "entity_type":
            continue
        entity_id = label["target_entity_id"]
        entity = entity_by_id.get(entity_id)
        if entity is None:
            raise ValueError(f"entity-type label target is missing: {entity_id}")
        split = split_by_entity[entity_id]
        class_name = label["value"]
        label_counts[(class_name, split)] += 1
        groups_by_class[class_name].add(entity["collection_group_id"])
        split_groups_by_class[class_name].add(split_group_by_entity[entity_id])
        sources_by_class[class_name].add(label["provenance"]["source_id"])
        bundles_by_class[class_name].add(entity_id.split(":", 1)[0])
        representations[class_name][entity["representation"]] += 1
        label_sources[class_name].add(label["label_source"])
        observations_by_class[class_name] += observation_counts[entity_id]
        if entity["identity_resolution_status"] in INDEPENDENT_IDENTITY_STATUSES:
            independent_entities[(class_name, split)].add(entity_id)

    fieldnames = [
        "class_id",
        "entity_type",
        "train_source_labeled_records",
        "validation_source_labeled_records",
        "test_source_labeled_records",
        "source_labeled_records",
        "train_independent_runtime_entities",
        "validation_independent_runtime_entities",
        "test_independent_runtime_entities",
        "independent_runtime_entities",
        "distinct_collection_groups",
        "distinct_split_groups",
        "distinct_sources",
        "observation_records",
        "representation_counts",
        "label_sources",
        "source_bundles",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for class_name in sorted(class_ids, key=class_ids.__getitem__):
            per_split = {
                split: label_counts[(class_name, split)]
                for split in ("train", "validation", "test")
            }
            independent_by_split = {
                split: len(independent_entities[(class_name, split)])
                for split in ("train", "validation", "test")
            }
            writer.writerow(
                {
                    "class_id": class_ids[class_name],
                    "entity_type": class_name,
                    "train_source_labeled_records": per_split["train"],
                    "validation_source_labeled_records": per_split["validation"],
                    "test_source_labeled_records": per_split["test"],
                    "source_labeled_records": sum(per_split.values()),
                    "train_independent_runtime_entities": independent_by_split["train"],
                    "validation_independent_runtime_entities": independent_by_split[
                        "validation"
                    ],
                    "test_independent_runtime_entities": independent_by_split["test"],
                    "independent_runtime_entities": sum(independent_by_split.values()),
                    "distinct_collection_groups": len(groups_by_class[class_name]),
                    "distinct_split_groups": len(split_groups_by_class[class_name]),
                    "distinct_sources": len(sources_by_class[class_name]),
                    "observation_records": observations_by_class[class_name],
                    "representation_counts": ";".join(
                        f"{name}:{count}"
                        for name, count in sorted(representations[class_name].items())
                    ),
                    "label_sources": ";".join(sorted(label_sources[class_name])),
                    "source_bundles": ";".join(sorted(bundles_by_class[class_name])),
                }
            )


def build_dataset(
    project_root: Path,
    output_dir_name: str = OUTPUT_DIR_NAME,
) -> Path:
    if output_dir_name not in {
        "unified-v2",
        "unified-v3",
        "unified-v4",
        "unified-v5",
        "unified-v6",
        "unified-v7",
        "unified-v8",
    }:
        raise ValueError(f"unsupported immutable unified dataset: {output_dir_name}")
    bundle_names = {
        "unified-v2": BUNDLE_NAMES,
        "unified-v3": V3_BUNDLE_NAMES,
        "unified-v4": V4_BUNDLE_NAMES,
        "unified-v5": V5_BUNDLE_NAMES,
        "unified-v6": V6_BUNDLE_NAMES,
        "unified-v7": V7_BUNDLE_NAMES,
        "unified-v8": V8_BUNDLE_NAMES,
    }[output_dir_name]
    version = output_dir_name.rsplit("-", 1)[1]
    output_path = project_root / "data" / "processed" / output_dir_name
    staging_path = output_path.with_name(output_path.name + ".staging")
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(f"refusing to overwrite unified dataset: {output_path}")
    class_ids, ontology_hash = _load_class_ids(project_root)
    bundle_paths: dict[str, Path] = {}
    source_manifests: dict[str, dict[str, Any]] = {}
    input_hashes: dict[str, str] = {}
    for bundle_name in bundle_names:
        bundle_path, hashes, manifest = _source_input_hashes(
            project_root, bundle_name
        )
        bundle_paths[bundle_name] = bundle_path
        source_manifests[bundle_name] = manifest
        input_hashes.update(hashes)

    source_entities = {
        bundle_name: _read_rows(bundle_path / "entities.parquet")
        for bundle_name, bundle_path in bundle_paths.items()
    }
    source_bundle_entity_counts = {
        name: len(rows) for name, rows in source_entities.items()
    }
    entity_maps = {
        bundle_name: {
            row["entity_id"]: _stable_id(
                bundle_name, "entity", row["entity_id"]
            )
            for row in rows
        }
        for bundle_name, rows in source_entities.items()
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path.mkdir()
    entities = _merge_small_tables(
        bundle_paths, "entities", entity_maps
    )
    entity_count = len(entities)
    labels = _merge_small_tables(bundle_paths, "labels", entity_maps)
    _write_parquet(staging_path / "entities.parquet", entities, ENTITY_SCHEMA)
    _write_parquet(staging_path / "labels.parquet", labels, LABEL_SCHEMA)
    entity_type_label_count = sum(
        label["target_type"] == "entity_type" for label in labels
    )
    supported_class_count = len(
        {
            label["value"]
            for label in labels
            if label["target_type"] == "entity_type"
        }
    )
    all_supervision_label_count = len(labels)

    relations = _merge_small_tables(
        bundle_paths, "relations", entity_maps
    )
    relation_count = len(relations)
    _write_parquet(staging_path / "relations.parquet", relations, RELATION_SCHEMA)
    del relations

    incidents = _merge_small_tables(
        bundle_paths, "incidents", entity_maps
    )
    incident_count = len(incidents)
    _write_parquet(staging_path / "incidents.parquet", incidents, INCIDENT_SCHEMA)
    del incidents

    actions = _merge_small_tables(
        bundle_paths, "actions", entity_maps
    )
    action_count = len(actions)
    _write_parquet(staging_path / "actions.parquet", actions, ACTION_SCHEMA)
    del actions
    observation_counts: Counter[str] = Counter()
    observation_count = _write_merged_observations(
        staging_path, bundle_paths, entity_maps, observation_counts
    )
    splits = _write_merged_splits(
        staging_path / "splits.parquet",
        bundle_paths,
        source_entities,
        entity_maps,
    )
    if output_dir_name in {"unified-v7", "unified-v8"}:
        split_reassignments = (
            V7_SPLIT_REASSIGNMENTS
            if output_dir_name == "unified-v7"
            else V8_SPLIT_REASSIGNMENTS
        )
        _apply_split_reassignments(splits, split_reassignments)
        _write_parquet(staging_path / "splits.parquet", splits, SPLIT_SCHEMA)
    del source_entities, entity_maps
    gc.collect()
    _write_class_coverage(
        staging_path / "class-coverage.csv",
        class_ids,
        entities,
        labels,
        splits,
        observation_counts,
    )

    split_group_counts = {
        split: len(
            {row["group_id"] for row in splits if row["split"] == split}
        )
        for split in ("train", "validation", "test")
    }
    metrics = {
        "scope": "development_dataset_union; not a model evaluation",
        "seed": 1305,
        "counts": {
            "source_bundles": len(bundle_paths),
            "entities": entity_count,
            "entity_type_labels": entity_type_label_count,
            "all_supervision_labels": all_supervision_label_count,
            "supported_ontology_classes": supported_class_count,
            "ontology_classes": len(class_ids),
            "observations": observation_count,
            "relations": relation_count,
            "incidents": incident_count,
            "actions": action_count,
        },
        "entity_splits": dict(Counter(row["split"] for row in splits)),
        "split_groups": split_group_counts,
        "source_bundle_entity_counts": source_bundle_entity_counts,
        "uncertainty": "not applicable to deterministic integrity counts",
        "resource_note": "No model training, locked Test evaluation, or remote compute was run.",
    }
    metrics["counts"]["independent_runtime_entities"] = sum(
        1
        for entity in entities
        if entity["identity_resolution_status"] in INDEPENDENT_IDENTITY_STATUSES
    )
    (staging_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output_hashes = {
        filename: _sha256_file(staging_path / filename)
        for filename in OUTPUT_FILES
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": f"LogRCA-unified-{version}-development",
        "seed": 1305,
        "git_head": _git_head(project_root),
        "generator": {
            "command": [
                "python",
                "main.py",
                (
                    "build-unified-dataset"
                    if output_dir_name == "unified-v2"
                    else f"build-unified-v{version}"
                ),
            ],
            "python_version": __import__("platform").python_version(),
            "pyarrow_version": pa.__version__,
            "adapter_sha256": _sha256_file(Path(__file__)),
        },
        "ontology_sha256": ontology_hash,
        "identity_policy": {
            "entity_ids": "source-bundle namespaced; no cross-source identity resolution",
            "collection_groups": "source-bundle namespaced",
            "relations": "preserved only within their source bundle",
        },
        "split_policy": {
            "method": (
                "preserve source group assignments with explicit whole-group "
                "reallocation to increase Application, StorageClass, and Gateway "
                "Train/Validation support"
                if output_dir_name in {"unified-v7", "unified-v8"}
                else "preserve each source bundle's existing group assignment"
            ),
            "group_leakage": False,
            "test_access": "reserved; no model evaluation or tuning performed",
            "group_reassignments": (
                {
                    group_id: {"from": source, "to": destination}
                    for group_id, (source, destination) in (
                        V7_SPLIT_REASSIGNMENTS.items()
                        if output_dir_name == "unified-v7"
                        else V8_SPLIT_REASSIGNMENTS.items()
                    )
                }
                if output_dir_name in {"unified-v7", "unified-v8"}
                else {}
            ),
        },
        "source_bundles": {
            name: {
                "dataset_id": source_manifests[name].get("dataset_id"),
                "source": source_manifests[name].get(
                    "source", source_manifests[name].get("sources")
                ),
                "manifest_sha256": input_hashes[
                    f"data/processed/{name}/dataset_manifest.json"
                ],
            }
            for name in bundle_paths
        },
        "source_inputs": input_hashes,
        "counts": metrics["counts"],
        "split_groups": split_group_counts,
        "sha256": output_hashes,
    }
    (staging_path / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    del entities, labels, splits, observation_counts
    gc.collect()
    verify_dataset(staging_path)
    os.replace(staging_path, output_path)
    return output_path


def verify_dataset(dataset_path: Path) -> dict[str, Any]:
    manifest = json.loads(
        (dataset_path / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    project_root = dataset_path.resolve().parents[2]
    class_ids, ontology_hash = _load_class_ids(project_root)
    if manifest["ontology_sha256"] != ontology_hash:
        raise ValueError("unified dataset ontology checksum mismatch")
    for filename, expected_hash in manifest["sha256"].items():
        if _sha256_file(dataset_path / filename) != expected_hash:
            raise ValueError(f"unified dataset output checksum mismatch: {filename}")
    for input_path, expected_hash in manifest["source_inputs"].items():
        if _sha256_file(project_root / input_path) != expected_hash:
            raise ValueError(f"unified input bundle checksum mismatch: {input_path}")

    entities = _read_rows(dataset_path / "entities.parquet")
    labels = _read_rows(dataset_path / "labels.parquet")
    relations = _read_rows(dataset_path / "relations.parquet")
    incidents = _read_rows(dataset_path / "incidents.parquet")
    actions = _read_rows(dataset_path / "actions.parquet")
    splits = _read_rows(dataset_path / "splits.parquet")
    entity_by_id = {row["entity_id"]: row for row in entities}
    split_by_entity = {row["capture_id"]: row["split"] for row in splits}
    split_group_by_entity = {row["capture_id"]: row["group_id"] for row in splits}
    if len(entity_by_id) != len(entities):
        raise ValueError("unified entity IDs are not unique")
    if set(split_by_entity) != set(entity_by_id):
        raise ValueError("unified split references do not match entities")
    if len({row["label_id"] for row in labels}) != len(labels):
        raise ValueError("unified label IDs are not unique")
    if len({row["relation_id"] for row in relations}) != len(relations):
        raise ValueError("unified relation IDs are not unique")

    group_split: dict[str, str] = {}
    for row in splits:
        prior = group_split.setdefault(row["group_id"], row["split"])
        if prior != row["split"]:
            raise ValueError("a namespaced split group crosses Train/Validation/Test")
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError(f"unexpected unified split: {row['split']}")
    for entity in entities:
        attrs = dict(entity["attributes"] or [])
        if any(key.lower() in FORBIDDEN_FEATURE_KEYS for key in attrs):
            raise ValueError("supervision label leaked into entity attributes")

    entity_type_counts: Counter[tuple[str, str]] = Counter()
    independent_entities: dict[tuple[str, str], set[str]] = defaultdict(set)
    for label in labels:
        target_entity_id = label.get("target_entity_id")
        if target_entity_id is not None and target_entity_id not in entity_by_id:
            raise ValueError("unified supervision references an absent entity")
        if label["target_type"] == "entity_type":
            if (
                target_entity_id is None
                or label["target_id"] != target_entity_id
                or label["value"] not in class_ids
            ):
                raise ValueError("unified entity-type label is malformed")
            split = split_by_entity[target_entity_id]
            entity_type_counts[(label["value"], split)] += 1
            entity = entity_by_id[target_entity_id]
            if entity["identity_resolution_status"] in INDEPENDENT_IDENTITY_STATUSES:
                independent_entities[(label["value"], split)].add(target_entity_id)
    observation_counts: Counter[str] = Counter()
    observation_file = pq.ParquetFile(dataset_path / "observations.parquet")
    observation_count = 0
    for batch in observation_file.iter_batches(batch_size=50_000):
        for row in batch.to_pylist():
            if row["entity_id"] not in entity_by_id:
                raise ValueError("unified observation references an absent entity")
            observation_counts[row["entity_id"]] += 1
            observation_count += 1
    for relation in relations:
        source = entity_by_id.get(relation["source_entity_id"])
        target = entity_by_id.get(relation["target_entity_id"])
        if source is None or target is None:
            raise ValueError("unified relation references an absent entity")
        if relation["source_entity_id"].split(":", 1)[0] != relation[
            "target_entity_id"
        ].split(":", 1)[0]:
            raise ValueError("a relation was synthesized across source bundles")
        if split_by_entity[relation["source_entity_id"]] != split_by_entity[
            relation["target_entity_id"]
        ]:
            raise ValueError("a relation crosses Train/Validation/Test splits")
    incident_ids = {row["incident_id"] for row in incidents}
    if any(row.get("incident_id") not in incident_ids for row in actions):
        raise ValueError("unified action references an absent incident")
    if any(
        row.get("target_entity_id") is not None
        and row["target_entity_id"] not in entity_by_id
        for row in actions
    ):
        raise ValueError("unified action references an absent target entity")

    with (dataset_path / "class-coverage.csv").open(
        "r", newline="", encoding="utf-8"
    ) as stream:
        coverage = list(csv.DictReader(stream))
    if len(coverage) != 100 or {row["entity_type"] for row in coverage} != set(class_ids):
        raise ValueError("unified coverage must contain every ontology class")
    for row in coverage:
        class_name = row["entity_type"]
        if int(row["class_id"]) != class_ids[class_name]:
            raise ValueError("unified coverage class ID differs from the official mapping")
        for split in ("train", "validation", "test"):
            if int(row[f"{split}_source_labeled_records"]) != entity_type_counts[
                (class_name, split)
            ]:
                raise ValueError("unified split coverage differs from entity labels")
            if int(row[f"{split}_independent_runtime_entities"]) != len(
                independent_entities[(class_name, split)]
            ):
                raise ValueError("unified independent entity coverage is inconsistent")
        expected_observations = sum(
            observation_counts[label["target_entity_id"]]
            for label in labels
            if label["target_type"] == "entity_type"
            and label["value"] == class_name
            and label["target_entity_id"] is not None
        )
        if int(row["observation_records"]) != expected_observations:
            raise ValueError("unified observation coverage is inconsistent")

    return {
        "dataset_path": str(dataset_path),
        "entities": len(entities),
        "entity_type_labels": sum(
            label["target_type"] == "entity_type" for label in labels
        ),
        "all_supervision_labels": len(labels),
        "supported_classes": len(
            {label["value"] for label in labels if label["target_type"] == "entity_type"}
        ),
        "ontology_classes": len(coverage),
        "observations": observation_count,
        "relations": len(relations),
        "incidents": len(incidents),
        "actions": len(actions),
        "independent_runtime_entities": sum(
            len(values) for values in independent_entities.values()
        ),
        "source_bundles": len(manifest["source_bundles"]),
    }
