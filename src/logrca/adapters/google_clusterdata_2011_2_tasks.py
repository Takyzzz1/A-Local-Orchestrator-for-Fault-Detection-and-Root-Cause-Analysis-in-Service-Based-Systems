from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

import logrca.schema as schema_module
from logrca.adapters.google_clusterdata_2011_2 import (
    DOCUMENTATION_REVISION,
    SEED,
    _load_class_mapping,
    _stable_id as _host_stable_id,
    verify_dataset as verify_host_dataset,
)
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

SOURCE_ID = "Google-ClusterData-2011-2-task-events"
SOURCE_URI = (
    "https://storage.googleapis.com/clusterdata-2011-2/"
    "task_events/part-00000-of-00500.csv.gz"
)
TRACE_REVISION = "clusterdata-2011-2-v2.1"
OBJECT_GENERATION = "1416266809487000"
OBJECT_MD5_BASE64 = "i/lZ5Mtf8jKrGsj0vChXrQ=="
OBJECT_SIZE_BYTES = 4_139_742
ARTIFACT_SHA256 = "eae977d521bc6ed5d8deef56f1e06009d41844d4eb9a7e308e610d68e1b10f18"
TRACE_EPOCH_OFFSET_UNIX_SECONDS = 1_304_290_200
RAW_FILENAME = "task-events-00000-of-00500.csv.gz"
HOST_BUNDLE_NAME = "google-clusterdata-2011-2-hosts"
OUTPUT_DIR_NAME = "google-clusterdata-2011-2-host-tasks"
INTERVAL_OUTPUT_DIR_NAME = "google-clusterdata-2011-2-host-tasks-v2"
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
EVENT_NAMES = {
    0: "SUBMIT",
    1: "SCHEDULE",
    2: "EVICT",
    3: "FAIL",
    4: "FINISH",
    5: "KILL",
    6: "LOST",
    7: "UPDATE_PENDING",
    8: "UPDATE_RUNNING",
}
OBSERVATION_FIELDS = (
    "event_type",
    "scheduling_class",
    "priority",
    "cpu_request_cores",
    "memory_request",
    "disk_request",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5_base64_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return base64.b64encode(digest.digest()).decode("ascii")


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


def _task_split(job_id: str) -> str:
    digest = hashlib.sha256(
        f"{SEED}\0{TRACE_REVISION}\0{job_id}".encode("utf-8")
    ).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def _task_entity_id(job_id: str, task_index: str) -> str:
    return _host_stable_id(
        "GoogleClusterData2011-2/Task",
        TRACE_REVISION,
        job_id,
        task_index,
    )


def _job_group_id(job_id: str) -> str:
    return "BorgJob:" + _host_stable_id(
        "GoogleClusterData2011-2/Borg-job", TRACE_REVISION, job_id
    )


def _job_groups_by_split(tasks: dict[str, dict[str, Any]]) -> dict[str, int]:
    groups_by_split: dict[str, set[str]] = {}
    for task in tasks.values():
        split = task["split"]
        group_id = task["job_group_id"]
        groups_by_split.setdefault(split, set()).add(group_id)
    return {split: len(groups) for split, groups in groups_by_split.items()}


def _provenance(
    artifact_sha256: str,
    locator: str,
    source_record_id: str,
) -> dict[str, str]:
    return {
        "source_id": SOURCE_ID,
        "source_uri": SOURCE_URI,
        "source_revision": OBJECT_GENERATION,
        "artifact_sha256": artifact_sha256,
        "locator": locator,
        "source_record_id": source_record_id,
    }


def _optional_float(value: str, field: str, row_index: int) -> float | None:
    if value == "":
        return None
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(
            f"task_events row {row_index} has invalid {field}: {value!r}"
        ) from error
    if not math.isfinite(parsed):
        raise ValueError(
            f"task_events row {row_index} has non-finite {field}: {value!r}"
        )
    return parsed


def _task_event_rows(
    source_path: Path,
    staging_path: Path,
    artifact_sha256: str,
    host_id_by_machine: dict[str, str],
    host_split_by_machine: dict[str, str],
    cell_group_id: str,
    interval_relations: bool = False,
) -> tuple[
    dict[str, dict[str, Any]],
    Counter[str],
    Counter[str],
]:
    tasks: dict[str, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    active_placements: dict[str, dict[str, Any]] = {}
    observation_path = staging_path / "observations.parquet"
    relation_path = staging_path / "relations.parquet"
    observation_writer = pq.ParquetWriter(
        observation_path, OBSERVATION_SCHEMA, compression="zstd"
    )
    relation_writer = pq.ParquetWriter(
        relation_path, RELATION_SCHEMA, compression="zstd"
    )
    observation_batch: list[dict[str, Any]] = []
    relation_batch: list[dict[str, Any]] = []

    def close_placement(
        task_id: str,
        valid_to: int | None,
        closing_locator: str | None,
    ) -> None:
        placement = active_placements.pop(task_id, None)
        if placement is None:
            return
        if valid_to is not None and valid_to < placement["valid_from"]:
            raise ValueError("scheduled_on interval ends before it starts")
        evidence_ids = [placement["start_locator"]]
        if closing_locator is not None:
            evidence_ids.append(closing_locator)
        relation_batch.append(
            {
                "schema_version": SCHEMA_VERSION,
                "relation_id": _host_stable_id(
                    "LogRCA/Google/task-host-relation",
                    OBJECT_GENERATION,
                    placement["start_row_id"],
                ),
                "source_entity_id": task_id,
                "target_entity_id": placement["host_id"],
                "relation_type": "scheduled_on",
                "valid_from_unix_seconds": placement["valid_from"],
                "valid_to_unix_seconds": valid_to,
                "deployment_id": None,
                "evidence_ids": evidence_ids,
                "provenance": _provenance(
                    artifact_sha256,
                    placement["start_locator"],
                    placement["start_row_id"],
                ),
            }
        )
        counts["relations"] += 1
        if valid_to is None:
            counts["open_ended_schedule_relations"] += 1
        elif valid_to == placement["valid_from"]:
            counts["zero_duration_schedule_relations"] += 1
        if len(relation_batch) >= 20_000:
            relation_writer.write_table(
                pa.Table.from_pylist(relation_batch, schema=RELATION_SCHEMA)
            )
            relation_batch.clear()

    try:
        with gzip.open(source_path, "rt", encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            for row_index, row in enumerate(reader):
                counts["task_event_rows"] += 1
                if len(row) != 13:
                    raise ValueError(
                        f"task_events row {row_index} has {len(row)} fields, expected 13"
                    )
                (
                    timestamp_text,
                    missing_info,
                    job_id,
                    task_index,
                    machine_id,
                    event_type_text,
                    _user_name,
                    scheduling_class_text,
                    priority_text,
                    cpu_request_text,
                    memory_request_text,
                    disk_request_text,
                    different_machine_constraint,
                ) = row
                if not job_id or not task_index:
                    raise ValueError(
                        f"task_events row {row_index} lacks a task identity"
                    )
                try:
                    source_timestamp = int(timestamp_text)
                    int(job_id)
                    int(task_index)
                    event_type = int(event_type_text)
                except ValueError as error:
                    raise ValueError(
                        f"task_events row {row_index} has invalid integer fields"
                    ) from error
                if event_type not in EVENT_NAMES:
                    raise ValueError(
                        f"task_events row {row_index} has unknown event type {event_type}"
                    )
                if different_machine_constraint not in {"", "0", "1"}:
                    raise ValueError(
                        f"task_events row {row_index} has invalid machine constraint"
                    )
                values = {
                    "event_type": float(event_type),
                    "scheduling_class": _optional_float(
                        scheduling_class_text, "scheduling_class", row_index
                    ),
                    "priority": _optional_float(priority_text, "priority", row_index),
                    "cpu_request_cores": _optional_float(
                        cpu_request_text, "cpu_request", row_index
                    ),
                    "memory_request": _optional_float(
                        memory_request_text, "memory_request", row_index
                    ),
                    "disk_request": _optional_float(
                        disk_request_text, "disk_request", row_index
                    ),
                }
                task_id = _task_entity_id(job_id, task_index)
                job_group_id = _job_group_id(job_id)
                split = _task_split(job_id)
                task = tasks.get(task_id)
                if task is None:
                    task = {
                        "entity_id": task_id,
                        "job_group_id": job_group_id,
                        "split": split,
                        "first_row": row_index,
                        "event_count": 0,
                    }
                    tasks[task_id] = task
                elif task["split"] != split or task["job_group_id"] != job_group_id:
                    raise ValueError("one Borg job was assigned to multiple splits")
                task["event_count"] += 1
                event_counts[EVENT_NAMES[event_type]] += 1
                row_locator = f"{RAW_FILENAME}#row={row_index}"
                row_source_id = f"task-event-row-{row_index}"
                mask = {
                    "task_lifecycle_event": "observed",
                    "scheduled_machine": "observed" if machine_id else "missing",
                }
                for field in OBSERVATION_FIELDS:
                    mask[field] = (
                        "observed" if values[field] is not None else "missing"
                    )
                payload = {
                    "source_timestamp": source_timestamp,
                    "timestamp_basis": "source_trace_seconds",
                    "event_name": EVENT_NAMES[event_type],
                    "missing_info": missing_info or None,
                    "different_machine_constraint": (
                        int(different_machine_constraint)
                        if different_machine_constraint
                        else None
                    ),
                }
                observation_batch.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "observation_id": _host_stable_id(
                            "LogRCA/Google/task-event",
                            OBJECT_GENERATION,
                            str(row_index),
                        ),
                        "window_id": None,
                        "entity_id": task_id,
                        "timestamp_unix_seconds": (
                            TRACE_EPOCH_OFFSET_UNIX_SECONDS + source_timestamp
                        ),
                        "signal_kind": "task_lifecycle",
                        "values": [
                            (key, value)
                            for key, value in values.items()
                            if value is not None
                        ],
                        "payload": json.dumps(
                            payload, separators=(",", ":"), ensure_ascii=True
                        ),
                        "observation_mask": list(mask.items()),
                        "measurement_age_seconds": None,
                        "deployment_id": None,
                        "collection_group_id": cell_group_id,
                        "provenance": _provenance(
                            artifact_sha256, row_locator, row_source_id
                        ),
                    }
                )
                counts["observations"] += 1
                if len(observation_batch) >= 20_000:
                    observation_writer.write_table(
                        pa.Table.from_pylist(
                            observation_batch, schema=OBSERVATION_SCHEMA
                        )
                    )
                    observation_batch.clear()

                if event_type == 1 and interval_relations:
                    close_placement(task_id, source_timestamp + TRACE_EPOCH_OFFSET_UNIX_SECONDS, row_locator)
                    if machine_id:
                        counts["schedule_events_with_machine"] += 1
                        host_id = host_id_by_machine.get(machine_id)
                        if host_id is None:
                            counts["schedule_events_unknown_host"] += 1
                        elif split != host_split_by_machine[machine_id]:
                            counts["cross_split_schedule_edges_excluded"] += 1
                        else:
                            active_placements[task_id] = {
                                "host_id": host_id,
                                "valid_from": (
                                    TRACE_EPOCH_OFFSET_UNIX_SECONDS
                                    + source_timestamp
                                ),
                                "start_locator": row_locator,
                                "start_row_id": row_source_id,
                            }
                            counts["same_split_schedule_edges"] += 1
                elif event_type in (2, 3, 4, 5, 6) and interval_relations:
                    close_placement(
                        task_id,
                        TRACE_EPOCH_OFFSET_UNIX_SECONDS + source_timestamp,
                        row_locator,
                    )
                elif event_type == 1 and machine_id:
                    counts["schedule_events_with_machine"] += 1
                    host_id = host_id_by_machine.get(machine_id)
                    if host_id is None:
                        counts["schedule_events_unknown_host"] += 1
                    elif split != host_split_by_machine[machine_id]:
                        counts["cross_split_schedule_edges_excluded"] += 1
                    else:
                        relation_batch.append(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "relation_id": _host_stable_id(
                                    "LogRCA/Google/task-host-relation",
                                    OBJECT_GENERATION,
                                    str(row_index),
                                ),
                                "source_entity_id": task_id,
                                "target_entity_id": host_id,
                                "relation_type": "scheduled_on",
                                "valid_from_unix_seconds": (
                                    TRACE_EPOCH_OFFSET_UNIX_SECONDS
                                    + source_timestamp
                                ),
                                "valid_to_unix_seconds": (
                                    TRACE_EPOCH_OFFSET_UNIX_SECONDS
                                    + source_timestamp
                                ),
                                "deployment_id": None,
                                "evidence_ids": [row_locator],
                                "provenance": _provenance(
                                    artifact_sha256, row_locator, row_source_id
                                ),
                            }
                        )
                        counts["relations"] += 1
                        counts["same_split_schedule_edges"] += 1
                if len(relation_batch) >= 20_000:
                    relation_writer.write_table(
                        pa.Table.from_pylist(relation_batch, schema=RELATION_SCHEMA)
                    )
                    relation_batch.clear()
        if observation_batch:
            observation_writer.write_table(
                pa.Table.from_pylist(observation_batch, schema=OBSERVATION_SCHEMA)
            )
        if interval_relations:
            for task_id in list(active_placements):
                close_placement(task_id, None, None)
        if relation_batch:
            relation_writer.write_table(
                pa.Table.from_pylist(relation_batch, schema=RELATION_SCHEMA)
            )
    finally:
        observation_writer.close()
        relation_writer.close()
    counts["unique_tasks"] = len(tasks)
    counts["unique_jobs"] = len({task["job_group_id"] for task in tasks.values()})
    return tasks, counts, event_counts


def _write_parquet(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _write_class_coverage(
    path: Path,
    project_root: Path,
    class_ids: dict[str, int],
    labels: list[dict[str, Any]],
    splits: list[dict[str, str]],
    entities: list[dict[str, Any]],
) -> None:
    ontology = json.loads(
        (project_root / "configs" / "ontology.json").read_text(encoding="utf-8")
    )
    split_by_entity = {row["capture_id"]: row["split"] for row in splits}
    entity_by_id = {row["entity_id"]: row for row in entities}
    counts: Counter[tuple[str, str]] = Counter()
    independent: Counter[tuple[str, str]] = Counter()
    for label in labels:
        entity_type = label["value"]
        split = split_by_entity[label["target_entity_id"]]
        counts[(entity_type, split)] += 1
        if entity_by_id[label["target_entity_id"]]["identity_resolution_status"] in {
            "trace_scoped_machine_id",
            "trace_scoped_job_task_id",
        }:
            independent[(entity_type, split)] += 1
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "class_id",
                "entity_type",
                "source_id",
                "train_source_labeled_records",
                "validation_source_labeled_records",
                "test_source_labeled_records",
                "train_independent_runtime_entities",
                "validation_independent_runtime_entities",
                "test_independent_runtime_entities",
                "label_source",
                "coverage_status",
            ],
        )
        writer.writeheader()
        for class_name in (row["id"] for row in ontology["types"]):
            per_split = {
                split: counts[(class_name, split)]
                for split in ("train", "validation", "test")
            }
            writer.writerow(
                {
                    "class_id": class_ids[class_name],
                    "entity_type": class_name,
                    "source_id": SOURCE_ID
                    if sum(per_split.values()) and class_name == "Task"
                    else "Google-ClusterData-2011-2-machine-events"
                    if sum(per_split.values()) and class_name == "Host"
                    else "",
                    "train_source_labeled_records": per_split["train"],
                    "validation_source_labeled_records": per_split["validation"],
                    "test_source_labeled_records": per_split["test"],
                    "train_independent_runtime_entities": independent[
                        (class_name, "train")
                    ],
                    "validation_independent_runtime_entities": independent[
                        (class_name, "validation")
                    ],
                    "test_independent_runtime_entities": independent[
                        (class_name, "test")
                    ],
                    "label_source": "rule" if sum(per_split.values()) else "",
                    "coverage_status": (
                        "source_labeled_trace_scoped_task_ids"
                        if class_name == "Task" and sum(per_split.values())
                        else "source_labeled_trace_scoped_host_ids"
                        if class_name == "Host" and sum(per_split.values())
                        else "not_supported_by_this_source"
                    ),
                }
            )


def _assert_source_inputs(project_root: Path) -> tuple[dict[str, str], Path]:
    source_root = project_root / "data" / "raw" / "google-clusterdata-2011-2"
    required = (
        RAW_FILENAME,
        "README.md",
        "ClusterData2011_2.md",
        "trace-v2.1-format-schema.pdf",
    )
    missing = [name for name in required if not (source_root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "missing pinned Google task-events inputs: " + ", ".join(missing)
        )
    artifact_path = source_root / RAW_FILENAME
    if artifact_path.stat().st_size != OBJECT_SIZE_BYTES:
        raise ValueError("Google task-events object size differs from GCS metadata")
    artifact_sha256 = _sha256_file(artifact_path)
    if artifact_sha256 != ARTIFACT_SHA256:
        raise ValueError("Google task-events SHA-256 differs from the pinned object")
    if _md5_base64_file(artifact_path) != OBJECT_MD5_BASE64:
        raise ValueError("Google task-events MD5 differs from GCS metadata")
    readme = (source_root / "README.md").read_text(encoding="utf-8")
    if "CC-BY" not in readme:
        raise ValueError("Google Cluster Data license evidence is not CC BY")
    source_hashes = {
        name: _sha256_file(source_root / name) for name in required
    }
    return source_hashes, source_root


def _populate_bundle(
    project_root: Path,
    staging_path: Path,
    source_hashes: dict[str, str],
    source_root: Path,
    interval_relations: bool = False,
) -> None:
    host_path = project_root / "data" / "processed" / HOST_BUNDLE_NAME
    host_result = verify_host_dataset(host_path)
    if host_result["independent_cells"] != 1:
        raise ValueError("the pinned Host bundle no longer represents one Borg cell")
    host_manifest_path = host_path / "dataset_manifest.json"
    host_manifest = json.loads(host_manifest_path.read_text(encoding="utf-8"))
    host_entities = pq.read_table(host_path / "entities.parquet").to_pylist()
    host_labels = pq.read_table(host_path / "labels.parquet").to_pylist()
    host_splits = pq.read_table(host_path / "splits.parquet").to_pylist()
    cell_group_ids = {row["collection_group_id"] for row in host_entities}
    if len(cell_group_ids) != 1:
        raise ValueError("Host identities span more than one source collection group")
    cell_group_id = next(iter(cell_group_ids))
    host_id_by_machine: dict[str, str] = {}
    for entity in host_entities:
        source_record_id = entity["provenance"]["source_record_id"]
        if not source_record_id.startswith("machine-id-"):
            raise ValueError("Google Host source record lacks machine identity")
        machine_id = source_record_id.removeprefix("machine-id-")
        host_id_by_machine[machine_id] = entity["entity_id"]
    split_by_host = {row["capture_id"]: row["split"] for row in host_splits}
    host_split_by_machine = {
        machine_id: split_by_host[host_id]
        for machine_id, host_id in host_id_by_machine.items()
    }

    artifact_sha256 = source_hashes[RAW_FILENAME]
    tasks, counts, event_counts = _task_event_rows(
        source_root / RAW_FILENAME,
        staging_path,
        artifact_sha256,
        host_id_by_machine,
        host_split_by_machine,
        cell_group_id,
        interval_relations=interval_relations,
    )
    class_ids, ontology_hash = _load_class_mapping(project_root)
    if "Task" not in class_ids:
        raise ValueError("official ontology does not contain Task")
    task_entities = []
    task_labels = []
    task_splits = []
    for task in tasks.values():
        task_id = task["entity_id"]
        group_id = task["job_group_id"]
        first_row = task["first_row"]
        row_locator = f"{RAW_FILENAME}#row={first_row}"
        source_record_id = f"borg-task-{task_id[:20]}"
        provenance = _provenance(artifact_sha256, row_locator, source_record_id)
        task_entities.append(
            {
                "schema_version": SCHEMA_VERSION,
                "entity_id": task_id,
                "display_name": None,
                "representation": "borg_task",
                "identity_resolution_status": "trace_scoped_job_task_id",
                "deployment_id": None,
                "application_family": None,
                "source_case_id": group_id,
                "collection_group_id": cell_group_id,
                "attributes": None,
                "provenance": provenance,
            }
        )
        task_labels.append(
            {
                "schema_version": SCHEMA_VERSION,
                "label_id": _host_stable_id(
                    "LogRCA/label/entity-type", task_id, "Task"
                ),
                "target_type": "entity_type",
                "target_id": task_id,
                "target_entity_id": task_id,
                "value": "Task",
                "label_source": "rule",
                "verification_status": "source_schema_task_events",
                "evidence_ids": [row_locator],
                "deployment_id": None,
                "collection_group_id": cell_group_id,
                "provenance": provenance,
            }
        )
        task_splits.append(
            {
                "capture_id": task_id,
                "group_id": group_id,
                "split": task["split"],
            }
        )
    entities = host_entities + task_entities
    labels = host_labels + task_labels
    splits = host_splits + task_splits
    if len({row["entity_id"] for row in entities}) != len(entities):
        raise ValueError("Task entity ID collides with an existing Host ID")
    if len({row["capture_id"] for row in splits}) != len(splits):
        raise ValueError("combined Google split table contains duplicate entities")
    _write_parquet(staging_path / "entities.parquet", entities, ENTITY_SCHEMA)
    _write_parquet(staging_path / "labels.parquet", labels, LABEL_SCHEMA)
    _write_parquet(staging_path / "splits.parquet", splits, SPLIT_SCHEMA)
    _write_parquet(staging_path / "incidents.parquet", [], INCIDENT_SCHEMA)
    _write_parquet(staging_path / "actions.parquet", [], ACTION_SCHEMA)
    _write_class_coverage(
        staging_path / "class-coverage.csv",
        project_root,
        class_ids,
        labels,
        splits,
        entities,
    )
    dataset_id = (
        "Google-ClusterData-2011-2-host-task-identities-v2"
        if interval_relations
        else "Google-ClusterData-2011-2-host-task-identities"
    )
    metrics = {
        "dataset_id": dataset_id,
        "seed": SEED,
        "counts": {
            **dict(counts),
            "host_identities": len(host_entities),
            "task_identities": len(task_entities),
            "entity_type_labels": len(labels),
            "relations": counts["relations"],
            "incidents": 0,
            "actions": 0,
        },
        "task_event_types": dict(event_counts),
        "entity_records_by_split": dict(
            Counter(row["split"] for row in splits)
        ),
        "task_records_by_split": dict(
            Counter(row["split"] for row in task_splits)
        ),
        "job_groups_by_split": _job_groups_by_split(tasks),
        "test_access": "reserved; no model tuning or evaluation performed",
        "grouped_count_uncertainty": "not applicable to deterministic source counts",
    }
    (staging_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    host_bundle_hashes = {
        name: _sha256_file(host_path / name)
        for name in (*OUTPUT_FILES, "dataset_manifest.json")
    }
    output_hashes = {
        name: _sha256_file(staging_path / name) for name in OUTPUT_FILES
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "sources": [
            {
                "id": SOURCE_ID,
                "uri": SOURCE_URI,
                "revision": OBJECT_GENERATION,
                "trace_revision": TRACE_REVISION,
                "license": "CC BY 4.0",
                "license_evidence_uri": (
                    "https://github.com/google/cluster-data/blob/"
                    f"{DOCUMENTATION_REVISION}/README.md"
                ),
                "object_generation": OBJECT_GENERATION,
                "object_size_bytes": OBJECT_SIZE_BYTES,
                "object_md5_base64": OBJECT_MD5_BASE64,
                "schema_spec_uri": (
                    "https://drive.google.com/file/d/"
                    "0B5g07T_gRDg9Z0lsSTEtTWtpOW8/view"
                ),
                "schema_spec_sha256": source_hashes[
                    "trace-v2.1-format-schema.pdf"
                ],
            },
            host_manifest["source"],
        ],
        "seed": SEED,
        "git_head": _git_head(project_root),
        "generator": {
            "command": [
                "python",
                "main.py",
                (
                    "build-google-clusterdata-2011-2-task-intervals"
                    if interval_relations
                    else "build-google-clusterdata-2011-2-tasks"
                ),
            ],
            "python_version": platform.python_version(),
            "pyarrow_version": pa.__version__,
            "adapter_sha256": _sha256_file(Path(__file__)),
            "schema_sha256": _sha256_file(Path(schema_module.__file__)),
        },
        "ontology_sha256": ontology_hash,
        "split_policy": {
            "host_group_key": "trace-scoped machine_id; preserved from original bundle",
            "task_group_key": "job_id; all task_index identities in a job share one split",
            "method": "deterministic SHA-256 bucket with 70/15/15 target ratios",
            "seed": SEED,
            "test_access": "reserved; no model tuning or evaluation performed",
            "cross_split_schedule_edges": "excluded",
            "job_groups_by_split": (
                "count distinct job_group_id values, not task records"
            ),
        },
        "extraction_policy": {
            "Task": (
                "The source schema defines each task as a Linux program instance "
                "within a job, matching the ontology's executed-unit-of-work boundary."
            ),
            "Container": (
                "Not separately emitted: the source says each task runs in its own "
                "Linux container but supplies no independent container ID."
            ),
            "Process": (
                "Not emitted: source says a task may contain multiple processes but "
                "does not provide process identities."
            ),
            "relations": (
                (
                    "scheduled_on intervals start at SCHEDULE, end at the next "
                    "terminal or reschedule event, and retain start/end evidence; "
                    "unclosed relations have null valid_to."
                    if interval_relations
                    else
                    "scheduled_on point relations come only from SCHEDULE event "
                    "rows with a known machine_id and matching endpoint split."
                )
            ),
            "timestamps": (
                "The source documentation maps trace second 600 to 2011-05-01 "
                "19:00 EDT. Unix seconds use that documented origin; original "
                "source seconds are retained in payloads. Relation validity uses "
                "a half-open interval [valid_from, valid_to); null valid_to means "
                "the trace provides no observed closure."
                if interval_relations
                else
                "The source documentation maps trace second 600 to 2011-05-01 "
                "19:00 EDT. Unix seconds use that documented origin; original "
                "source seconds are retained in payloads."
            ),
            "fault_labels": (
                "FAIL/EVICT lifecycle events are not treated as injected faults, "
                "root causes, incidents or recovery labels."
            ),
            "host_identity": (
                "Host entities and source identities are copied unchanged from the "
                "verified same-cell machine-events bundle."
            ),
        },
        "counts": metrics["counts"],
        "task_event_types": metrics["task_event_types"],
        "source_inputs": {
            **{
                f"data/raw/google-clusterdata-2011-2/{name}": digest
                for name, digest in source_hashes.items()
            },
            **{
                f"data/processed/{HOST_BUNDLE_NAME}/{name}": digest
                for name, digest in host_bundle_hashes.items()
            },
        },
        "sha256": output_hashes,
    }
    (staging_path / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    result = verify_dataset(staging_path)
    metrics["verified"] = result
    (staging_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest["sha256"]["metrics.json"] = _sha256_file(
        staging_path / "metrics.json"
    )
    (staging_path / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build_dataset(
    project_root: Path,
    output_dir_name: str = OUTPUT_DIR_NAME,
) -> Path:
    if output_dir_name not in {OUTPUT_DIR_NAME, INTERVAL_OUTPUT_DIR_NAME}:
        raise ValueError(f"unsupported immutable Google task bundle: {output_dir_name}")
    interval_relations = output_dir_name == INTERVAL_OUTPUT_DIR_NAME
    output_path = project_root / "data" / "processed" / output_dir_name
    staging_path = output_path.with_name(output_path.name + ".staging")
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(
            "refusing to overwrite an existing dataset or staging directory: "
            f"{output_path if output_path.exists() else staging_path}"
        )
    source_hashes, source_root = _assert_source_inputs(project_root)
    _load_class_mapping(project_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path.mkdir(parents=True)
    try:
        _populate_bundle(
            project_root,
            staging_path,
            source_hashes,
            source_root,
            interval_relations=interval_relations,
        )
        verify_dataset(staging_path)
        os.replace(staging_path, output_path)
    except Exception:
        shutil.rmtree(staging_path, ignore_errors=True)
        raise
    return output_path


def verify_dataset(dataset_path: Path) -> dict[str, Any]:
    manifest = json.loads(
        (dataset_path / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    project_root = dataset_path.resolve().parents[2]
    source_hashes, source_root = _assert_source_inputs(project_root)
    host_path = project_root / "data" / "processed" / HOST_BUNDLE_NAME
    verify_host_dataset(host_path)
    host_manifest = json.loads(
        (host_path / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    for name, expected in manifest["sha256"].items():
        if _sha256_file(dataset_path / name) != expected:
            raise ValueError(f"Google task bundle checksum mismatch: {name}")
    expected_inputs = {
        **{
            f"data/raw/google-clusterdata-2011-2/{name}": digest
            for name, digest in source_hashes.items()
        },
        **{
            f"data/processed/{HOST_BUNDLE_NAME}/{name}": _sha256_file(
                host_path / name
            )
            for name in (*OUTPUT_FILES, "dataset_manifest.json")
        },
    }
    if manifest["source_inputs"] != expected_inputs:
        raise ValueError("Google task bundle input checksums differ from pinned inputs")
    if manifest["sources"][1] != host_manifest["source"]:
        raise ValueError("Google Host provenance differs from the source bundle")
    class_ids, ontology_hash = _load_class_mapping(project_root)
    if manifest["ontology_sha256"] != ontology_hash:
        raise ValueError("Google task bundle ontology checksum mismatch")

    entities = pq.read_table(dataset_path / "entities.parquet").to_pylist()
    labels = pq.read_table(dataset_path / "labels.parquet").to_pylist()
    splits = pq.read_table(dataset_path / "splits.parquet").to_pylist()
    entity_by_id = {row["entity_id"]: row for row in entities}
    split_by_entity = {row["capture_id"]: row["split"] for row in splits}
    group_split: dict[str, str] = {}
    for row in splits:
        previous = group_split.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("Google task bundle split group crosses partitions")
    if len(entity_by_id) != len(entities) or set(split_by_entity) != set(entity_by_id):
        raise ValueError("Google task entities and split IDs are inconsistent")
    if len({row["label_id"] for row in labels}) != len(labels):
        raise ValueError("Google task labels have duplicate IDs")
    task_ids = {
        row["entity_id"]
        for row in entities
        if row["representation"] == "borg_task"
    }
    host_ids = {
        row["entity_id"]
        for row in entities
        if row["representation"] == "borg_machine"
    }
    entity_type_counts: Counter[tuple[str, str]] = Counter()
    task_groups_by_split: dict[str, set[str]] = {}
    group_by_entity = {
        row["capture_id"]: row["group_id"] for row in splits
    }
    for task_id in task_ids:
        split = split_by_entity[task_id]
        task_groups_by_split.setdefault(split, set()).add(group_by_entity[task_id])
    for label in labels:
        entity = entity_by_id.get(label["target_entity_id"])
        if (
            entity is None
            or label["target_type"] != "entity_type"
            or label["target_id"] != label["target_entity_id"]
            or label["value"] not in class_ids
        ):
            raise ValueError("Google source label has an invalid entity target")
        if label["value"] == "Task":
            if entity["representation"] != "borg_task":
                raise ValueError("Task label is not backed by a Borg task identity")
        elif label["value"] == "Host":
            if entity["representation"] != "borg_machine":
                raise ValueError("Host label is not backed by a Borg machine identity")
        else:
            raise ValueError("unsupported label was added to the Google task bundle")
        if any(key.lower() in {"entity_type", "kind", "label"} for key, _ in (entity["attributes"] or [])):
            raise ValueError("entity label leaked into model features")
        entity_type_counts[(label["value"], split_by_entity[label["target_entity_id"]])] += 1

    observations = pq.ParquetFile(dataset_path / "observations.parquet")
    observation_count = 0
    for batch in observations.iter_batches(batch_size=20_000):
        for row in batch.to_pylist():
            if row["entity_id"] not in task_ids:
                raise ValueError("task event observation references a non-Task entity")
            if row["signal_kind"] != "task_lifecycle":
                raise ValueError("unsupported observation signal kind in task bundle")
            payload = json.loads(row["payload"])
            if payload.get("timestamp_basis") != "source_trace_seconds":
                raise ValueError("task event timestamp basis is missing")
            if row["timestamp_unix_seconds"] != (
                TRACE_EPOCH_OFFSET_UNIX_SECONDS
                + int(payload["source_timestamp"])
            ):
                raise ValueError("task event absolute timestamp is inconsistent")
            observation_count += 1

    relations = pq.read_table(dataset_path / "relations.parquet").to_pylist()
    interval_relations = manifest["dataset_id"].endswith("-v2")
    previous_interval_by_task: dict[str, int | None] = {}
    for relation in relations:
        source = entity_by_id.get(relation["source_entity_id"])
        target = entity_by_id.get(relation["target_entity_id"])
        if (
            source is None
            or target is None
            or relation["relation_type"] != "scheduled_on"
            or source["representation"] != "borg_task"
            or target["representation"] != "borg_machine"
            or split_by_entity[source["entity_id"]]
            != split_by_entity[target["entity_id"]]
            or relation["valid_from_unix_seconds"] is None
            or not relation["evidence_ids"]
        ):
            raise ValueError("unsupported or cross-split Task-to-Host relation")
        valid_from = relation["valid_from_unix_seconds"]
        valid_to = relation["valid_to_unix_seconds"]
        if interval_relations:
            if valid_to is not None and valid_to < valid_from:
                raise ValueError("scheduled_on interval ends before it starts")
            if len(relation["evidence_ids"]) != (1 if valid_to is None else 2):
                raise ValueError("scheduled_on interval evidence is incomplete")
            previous_end = previous_interval_by_task.get(source["entity_id"])
            if previous_end is None and source["entity_id"] in previous_interval_by_task:
                raise ValueError("open-ended scheduled_on interval is not last")
            if previous_end is not None and valid_from < previous_end:
                raise ValueError("scheduled_on intervals overlap for one Task")
            previous_interval_by_task[source["entity_id"]] = valid_to
        elif valid_to != valid_from:
            raise ValueError("legacy scheduled_on relation is not a point event")
    if any(
        pq.read_metadata(dataset_path / f"{name}.parquet").num_rows
        for name in ("incidents", "actions")
    ):
        raise ValueError("lifecycle events must not create fault or action labels")
    with (dataset_path / "class-coverage.csv").open(
        "r", newline="", encoding="utf-8"
    ) as stream:
        coverage = list(csv.DictReader(stream))
    if len(coverage) != 100 or {row["entity_type"] for row in coverage} != set(class_ids):
        raise ValueError("Google task coverage must include all ontology classes")
    task_coverage = next(row for row in coverage if row["entity_type"] == "Task")
    host_coverage = next(row for row in coverage if row["entity_type"] == "Host")
    for split in ("train", "validation", "test"):
        if int(task_coverage[f"{split}_source_labeled_records"]) != entity_type_counts[
            ("Task", split)
        ]:
            raise ValueError("Task coverage differs from verified entity labels")
        if int(host_coverage[f"{split}_source_labeled_records"]) != entity_type_counts[
            ("Host", split)
        ]:
            raise ValueError("Host coverage differs from verified entity labels")
    metrics = json.loads((dataset_path / "metrics.json").read_text(encoding="utf-8"))
    if metrics["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("task metrics dataset ID differs from its manifest")
    if metrics["counts"]["task_identities"] != len(task_ids):
        raise ValueError("Task count differs from the metrics manifest")
    if metrics["counts"]["host_identities"] != len(host_ids):
        raise ValueError("Host count differs from the metrics manifest")
    if metrics["counts"]["relations"] != len(relations):
        raise ValueError("relation count differs from the metrics manifest")
    if metrics["counts"]["observations"] != observation_count:
        raise ValueError("observation count differs from the metrics manifest")
    if interval_relations and metrics["job_groups_by_split"] != {
        split: len(groups) for split, groups in task_groups_by_split.items()
    }:
        raise ValueError("job group counts differ from the actual Task split groups")
    return {
        "dataset_path": str(dataset_path),
        "hosts": len(host_ids),
        "tasks": len(task_ids),
        "task_observations": observation_count,
        "scheduled_on_relations": len(relations),
        "incidents": 0,
        "actions": 0,
        "classes": 2,
    }
