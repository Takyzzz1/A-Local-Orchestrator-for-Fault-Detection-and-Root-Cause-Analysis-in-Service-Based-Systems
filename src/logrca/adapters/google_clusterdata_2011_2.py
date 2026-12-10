from __future__ import annotations

import csv
import base64
import gzip
import hashlib
import json
import math
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

import logrca.schema as schema_module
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

SOURCE_ID = "Google-ClusterData-2011-2-machine-events"
SOURCE_URI = (
    "https://storage.googleapis.com/clusterdata-2011-2/"
    "machine_events/part-00000-of-00001.csv.gz"
)
SOURCE_REVISION = "gcs-generation-1416266798786000"
DOCUMENTATION_REVISION = "48b12446464b0422abcc18e0ec5b0b13e2f3a90c"
ARTIFACT_SHA256 = "fc44b8d2b33a96a261382488789855be7a0ce338888c99930ff45cb592249664"
README_SHA256 = "1ef3b7398afe40b859d8a868f2574c524f163932d08c33463e1d440aaf2461be"
TRACE_DOC_SHA256 = "e189e6d6716603855707238eab489f54163620310f46683ff521a5c1922050a1"
SCHEMA_PDF_SHA256 = "a1bd9dffe09157873c321a942bbcd66e50c454c22db6bac4316af3f6bdcab1a5"
GCS_GENERATION = "1416266798786000"
GCS_MD5_BASE64 = "8ts2YT5kgOZT6qJbniPuvw=="
GCS_SIZE_BYTES = 347_211
SEED = 1305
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


def _stable_id(namespace: str, *parts: str) -> str:
    if not namespace or any(not isinstance(part, str) or not part for part in parts):
        raise ValueError("stable identity parts must be non-empty strings")
    return hashlib.sha256("\0".join((namespace, *parts)).encode("utf-8")).hexdigest()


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


def _load_class_mapping(project_root: Path) -> tuple[dict[str, int], str]:
    mapping_path = project_root / "configs" / "class-mapping.json"
    ontology_path = project_root / "configs" / "ontology.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    ontology_hash = _sha256_file(ontology_path)
    if mapping["ontology_sha256"] != ontology_hash:
        raise ValueError("ontology checksum differs from the preserved class mapping")
    class_ids = {
        name: int(class_id) for class_id, name in mapping["class_ids"].items()
    }
    if len(class_ids) != 100 or "Host" not in class_ids:
        raise ValueError("official 100-class mapping is malformed")
    return class_ids, ontology_hash


def _assert_source_inputs(source_root: Path) -> dict[str, str]:
    expected_hashes = {
        "machine-events.csv.gz": ARTIFACT_SHA256,
        "README.md": README_SHA256,
        "ClusterData2011_2.md": TRACE_DOC_SHA256,
        "trace-v2.1-format-schema.pdf": SCHEMA_PDF_SHA256,
    }
    missing = [
        name for name in expected_hashes if not (source_root / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "missing pinned Google ClusterData inputs: " + ", ".join(missing)
        )
    actual_hashes = {
        name: _sha256_file(source_root / name) for name in expected_hashes
    }
    for name, expected in expected_hashes.items():
        if actual_hashes[name] != expected:
            raise ValueError(f"Google ClusterData source checksum mismatch: {name}")
    if (source_root / "machine-events.csv.gz").stat().st_size != GCS_SIZE_BYTES:
        raise ValueError("Google machine-events shard size differs from GCS metadata")
    if _md5_base64_file(source_root / "machine-events.csv.gz") != GCS_MD5_BASE64:
        raise ValueError("Google machine-events MD5 differs from GCS metadata")
    if "CC-BY" not in (source_root / "README.md").read_text(
        encoding="utf-8"
    ):
        raise ValueError("Google Cluster Data license evidence is not CC BY")
    return actual_hashes


def _split_for_machine(machine_id: str) -> str:
    digest = hashlib.sha256(
        f"{SEED}\0{SOURCE_REVISION}\0{machine_id}".encode("utf-8")
    ).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def _stable_machine_attributes(values: dict[str, set[str]]) -> list[tuple[str, str]]:
    source_fields = {
        "platform_id": "platform_id",
        "capacity_cpu": "capacity:CPU",
        "capacity_memory": "capacity:memory",
    }
    attributes: list[tuple[str, str]] = []
    for output_name, source_name in source_fields.items():
        observed = values[source_name]
        if len(observed) == 1:
            attributes.append((output_name, next(iter(observed))))
    return attributes


def _read_machine_events(
    source_root: Path,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    source_path = source_root / "machine-events.csv.gz"
    machines: dict[str, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    with gzip.open(source_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        for row_index, row in enumerate(reader):
            counts["machine_event_rows"] += 1
            if len(row) != 6:
                raise ValueError(
                    f"machine_events row {row_index} has {len(row)} fields, expected 6"
                )
            timestamp_text, machine_id, event_type_text, platform_id, cpu, memory = row
            try:
                int(timestamp_text)
                machine_id_value = int(machine_id)
                event_type = int(event_type_text)
            except ValueError as error:
                raise ValueError(
                    f"machine_events row {row_index} has invalid integer fields"
                ) from error
            if machine_id_value < 0 or event_type not in {0, 1, 2}:
                raise ValueError(f"machine_events row {row_index} has invalid IDs/type")
            for field_name, value in (("capacity:CPU", cpu), ("capacity:memory", memory)):
                if value:
                    try:
                        numeric_value = float(value)
                    except ValueError as error:
                        raise ValueError(
                            f"machine_events row {row_index} has invalid {field_name}"
                        ) from error
                    if not math.isfinite(numeric_value):
                        raise ValueError(
                            f"machine_events row {row_index} has non-finite {field_name}"
                        )

            machine = machines.setdefault(
                machine_id,
                {
                    "attribute_values": {
                        "platform_id": set(),
                        "capacity:CPU": set(),
                        "capacity:memory": set(),
                    },
                    "add_row_indexes": [],
                    "event_type_counts": Counter(),
                },
            )
            machine["event_type_counts"][event_type] += 1
            counts[f"event_type_{event_type}_rows"] += 1
            if event_type == 0:
                machine["add_row_indexes"].append(row_index)
            for source_field, value in (
                ("platform_id", platform_id),
                ("capacity:CPU", cpu),
                ("capacity:memory", memory),
            ):
                if value:
                    machine["attribute_values"][source_field].add(value)

    if not machines:
        raise ValueError("Google machine_events shard contains no machine records")

    host_records: list[dict[str, Any]] = []
    for machine_id, machine in sorted(machines.items(), key=lambda item: int(item[0])):
        if not machine["add_row_indexes"]:
            raise ValueError(f"machine {machine_id} has no documented ADD event")
        host_records.append(
            {
                "machine_id": machine_id,
                "add_row_index": min(machine["add_row_indexes"]),
                "attributes": _stable_machine_attributes(
                    machine["attribute_values"]
                ),
                "event_type_counts": machine["event_type_counts"],
            }
        )
    counts["unique_machine_ids"] = len(host_records)
    counts["machine_ids_with_add_event"] = len(host_records)
    counts["machines_with_stable_platform_id"] = sum(
        "platform_id" in dict(record["attributes"]) for record in host_records
    )
    counts["machines_with_stable_cpu_capacity"] = sum(
        "capacity_cpu" in dict(record["attributes"]) for record in host_records
    )
    counts["machines_with_stable_memory_capacity"] = sum(
        "capacity_memory" in dict(record["attributes"]) for record in host_records
    )
    return host_records, counts


def _extract_hosts(
    host_records: list[dict[str, Any]],
    artifact_sha256: str,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, str]],
    Counter[str],
]:
    entities: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    split_rows: list[dict[str, str]] = []
    counts: Counter[str] = Counter()
    cell_group_id = _stable_id(
        "GoogleClusterData2011-2/Borg-cell",
        SOURCE_REVISION,
        "single-cell",
    )

    for record in host_records:
        machine_id = record["machine_id"]
        entity_id = _stable_id(
            "GoogleClusterData2011-2/Host",
            SOURCE_REVISION,
            machine_id,
        )
        split = _split_for_machine(machine_id)
        split_rows.append(
            {
                "capture_id": entity_id,
                "group_id": entity_id,
                "split": split,
            }
        )
        source_record_id = f"machine-id-{machine_id}"
        provenance = {
            "source_id": SOURCE_ID,
            "source_uri": SOURCE_URI,
            "source_revision": SOURCE_REVISION,
            "artifact_sha256": artifact_sha256,
            "locator": (
                "machine-events.csv.gz#"
                f"row={record['add_row_index']};machine_id={machine_id}"
            ),
            "source_record_id": source_record_id,
        }
        entities.append(
            {
                "schema_version": SCHEMA_VERSION,
                "entity_id": entity_id,
                "display_name": f"Borg machine {machine_id}",
                "representation": "borg_machine",
                "identity_resolution_status": "trace_scoped_machine_id",
                "deployment_id": None,
                "application_family": None,
                "source_case_id": None,
                "collection_group_id": cell_group_id,
                "attributes": record["attributes"] or None,
                "provenance": provenance,
            }
        )
        labels.append(
            {
                "schema_version": SCHEMA_VERSION,
                "label_id": _stable_id(
                    "LogRCA/label/entity-type",
                    entity_id,
                    "Host",
                ),
                "target_type": "entity_type",
                "target_id": entity_id,
                "target_entity_id": entity_id,
                "value": "Host",
                "label_source": "rule",
                "verification_status": "source_schema_machine_events",
                "evidence_ids": [
                    f"{source_record_id}:machine_events-machine_id"
                ],
                "deployment_id": None,
                "collection_group_id": cell_group_id,
                "provenance": provenance,
            }
        )
        counts[f"{split}_host_records"] += 1
        counts[f"{split}_unique_host_ids"] += 1
    return entities, labels, split_rows, counts


def _write_parquet(
    path: Path,
    rows: list[dict[str, Any]],
    schema: pa.Schema,
) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _write_class_coverage(
    path: Path,
    project_root: Path,
    class_ids: dict[str, int],
    counts: Counter[str],
) -> None:
    ontology = json.loads(
        (project_root / "configs" / "ontology.json").read_text(encoding="utf-8")
    )
    class_names = [row["id"] for row in ontology["types"]]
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
        for class_name in class_names:
            supported = class_name == "Host"
            writer.writerow(
                {
                    "class_id": class_ids[class_name],
                    "entity_type": class_name,
                    "source_id": SOURCE_ID if supported else "",
                    "train_source_labeled_records": counts["train_host_records"]
                    if supported
                    else 0,
                    "validation_source_labeled_records": counts[
                        "validation_host_records"
                    ]
                    if supported
                    else 0,
                    "test_source_labeled_records": counts["test_host_records"]
                    if supported
                    else 0,
                    "train_independent_runtime_entities": counts[
                        "train_unique_host_ids"
                    ]
                    if supported
                    else 0,
                    "validation_independent_runtime_entities": counts[
                        "validation_unique_host_ids"
                    ]
                    if supported
                    else 0,
                    "test_independent_runtime_entities": counts[
                        "test_unique_host_ids"
                    ]
                    if supported
                    else 0,
                    "label_source": "rule" if supported else "",
                    "coverage_status": (
                        "source_labeled_trace_scoped_host_ids"
                        if supported
                        else "not_supported_by_this_source"
                    ),
                }
            )


def build_dataset(project_root: Path) -> Path:
    source_root = project_root / "data" / "raw" / "google-clusterdata-2011-2"
    output_path = project_root / "data" / "processed" / "google-clusterdata-2011-2-hosts"
    staging_path = output_path.with_name(output_path.name + ".staging")
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(
            "refusing to overwrite an existing dataset or staging directory: "
            f"{output_path if output_path.exists() else staging_path}"
        )

    source_hashes = _assert_source_inputs(source_root)
    class_ids, ontology_hash = _load_class_mapping(project_root)
    host_records, source_counts = _read_machine_events(source_root)
    entities, labels, split_rows, split_counts = _extract_hosts(
        host_records,
        source_hashes["machine-events.csv.gz"],
    )
    source_counts.update(split_counts)
    source_counts["runtime_host_identities"] = len(entities)
    source_counts["independent_cells"] = 1
    source_counts["test_is_same_cell_machine_holdout"] = True

    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path.mkdir(parents=True)
    _write_parquet(staging_path / "entities.parquet", entities, ENTITY_SCHEMA)
    _write_parquet(staging_path / "labels.parquet", labels, LABEL_SCHEMA)
    _write_parquet(staging_path / "splits.parquet", split_rows, SPLIT_SCHEMA)
    _write_parquet(staging_path / "observations.parquet", [], OBSERVATION_SCHEMA)
    _write_parquet(staging_path / "relations.parquet", [], RELATION_SCHEMA)
    _write_parquet(staging_path / "incidents.parquet", [], INCIDENT_SCHEMA)
    _write_parquet(staging_path / "actions.parquet", [], ACTION_SCHEMA)
    _write_class_coverage(
        staging_path / "class-coverage.csv",
        project_root,
        class_ids,
        source_counts,
    )

    counts = dict(source_counts)
    metrics = {
        "dataset_id": "Google-ClusterData-2011-2-host-identities",
        "seed": SEED,
        "git_head": _git_head(project_root),
        "counts": counts,
    }
    (staging_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "Google-ClusterData-2011-2-host-identities",
        "source": {
            "id": SOURCE_ID,
            "uri": SOURCE_URI,
            "revision": SOURCE_REVISION,
            "documentation_revision": DOCUMENTATION_REVISION,
            "authors": ["John Wilkes", "Charles Reiss"],
            "license": "CC BY 4.0",
            "license_evidence_uri": (
                "https://github.com/google/cluster-data/blob/"
                f"{DOCUMENTATION_REVISION}/README.md"
            ),
            "object_generation": GCS_GENERATION,
            "object_size_bytes": GCS_SIZE_BYTES,
            "object_md5_base64": GCS_MD5_BASE64,
            "schema_spec_uri": (
                "https://drive.google.com/file/d/"
                "0B5g07T_gRDg9Z0lsSTEtTWtpOW8/view"
            ),
            "schema_spec_sha256": SCHEMA_PDF_SHA256,
        },
        "seed": SEED,
        "git_head": _git_head(project_root),
        "generator": {
            "command": [
                "python",
                "main.py",
                "build-google-clusterdata-2011-2",
            ],
            "python_version": platform.python_version(),
            "pyarrow_version": pa.__version__,
            "adapter_sha256": _sha256_file(Path(__file__)),
            "schema_sha256": _sha256_file(Path(schema_module.__file__)),
            "class_mapping_sha256": _sha256_file(
                project_root / "configs" / "class-mapping.json"
            ),
        },
        "ontology_sha256": ontology_hash,
        "split_policy": {
            "group_key": "trace-scoped machine_id",
            "method": "deterministic SHA-256 bucket by machine identity",
            "seed": SEED,
            "target_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "test_access": (
                "reserved machine-identity holdout within the same Borg cell; "
                "not an independent-cell holdout"
            ),
            "entity_leakage": False,
        },
        "extraction_policy": {
            "label_rule": (
                "machine_events schema defines machine_id as a unique machine "
                "identity; represented as ontology Host"
            ),
            "label_source": "rule from source schema",
            "identity": (
                "trace-scoped machine identity; not joined to an external "
                "infrastructure or Kubernetes identity"
            ),
            "physical_virtual_status": (
                "the selected source does not establish a VM identity; no "
                "physical-versus-virtual claim is made"
            ),
            "features": (
                "platform ID and CPU/memory capacity are retained only when "
                "stable across all events for that machine; label is excluded"
            ),
            "timestamps": (
                "source time is relative to the trace, not Unix time; event "
                "timestamps are not written to observations.parquet"
            ),
            "events": {
                "ADD": 0,
                "REMOVE": 1,
                "UPDATE": 2,
            },
            "task_semantics": (
                "Borg task IDs/events are not present in this selected shard and "
                "are not mapped to LogRCA Task"
            ),
            "relations_incidents_actions": (
                "none emitted; no additional evidence is available in this shard"
            ),
        },
        "counts": counts,
        "source_inputs": source_hashes,
        "sha256": {
            name: _sha256_file(staging_path / name)
            for name in OUTPUT_FILES
        },
    }
    (staging_path / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    verify_dataset(staging_path)
    os.replace(staging_path, output_path)
    return output_path


def verify_dataset(dataset_path: Path) -> dict[str, Any]:
    manifest = json.loads(
        (dataset_path / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    project_root = dataset_path.resolve().parents[2]
    source_root = project_root / "data" / "raw" / "google-clusterdata-2011-2"

    pinned_source_hashes = _assert_source_inputs(source_root)
    for name, expected in manifest["sha256"].items():
        if _sha256_file(dataset_path / name) != expected:
            raise ValueError(f"derived dataset checksum mismatch: {name}")
    if manifest["source_inputs"] != pinned_source_hashes:
        raise ValueError("manifest source hashes differ from pinned Google inputs")
    class_ids, ontology_hash = _load_class_mapping(project_root)
    if manifest["ontology_sha256"] != ontology_hash:
        raise ValueError("ontology checksum differs from dataset manifest")
    if (
        manifest["generator"]["class_mapping_sha256"]
        != _sha256_file(project_root / "configs" / "class-mapping.json")
    ):
        raise ValueError("class mapping checksum differs from dataset manifest")
    entities = pq.read_table(dataset_path / "entities.parquet").to_pylist()
    labels = pq.read_table(dataset_path / "labels.parquet").to_pylist()
    splits = pq.read_table(dataset_path / "splits.parquet").to_pylist()
    entity_by_id = {row["entity_id"]: row for row in entities}
    if len(entity_by_id) != len(entities):
        raise ValueError("Host entity IDs are not unique")
    if len({row["label_id"] for row in labels}) != len(labels):
        raise ValueError("Host label IDs are not unique")
    if len({row["capture_id"] for row in splits}) != len(splits):
        raise ValueError("split table contains duplicate Host IDs")
    if not (len(entities) == len(labels) == len(splits)):
        raise ValueError("Host entity, label and split record counts differ")

    split_by_group: dict[str, str] = {}
    split_by_entity: dict[str, str] = {}
    for row in splits:
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError(f"unexpected split: {row['split']}")
        if row["group_id"] != row["capture_id"]:
            raise ValueError("each Host split group must be one source machine identity")
        previous = split_by_group.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("a Host identity crosses data splits")
        split_by_entity[row["capture_id"]] = row["split"]
    if set(split_by_entity) != set(entity_by_id):
        raise ValueError("split IDs differ from extracted Host identities")
    if len({row["collection_group_id"] for row in entities}) != 1:
        raise ValueError("machine records must remain within the single source Borg cell")

    split_counts: Counter[str] = Counter()
    for label in labels:
        entity = entity_by_id.get(label["target_entity_id"])
        if (
            entity is None
            or label["target_type"] != "entity_type"
            or label["target_id"] != label["target_entity_id"]
            or label["value"] != "Host"
            or label["label_source"] != "rule"
            or label["verification_status"] != "source_schema_machine_events"
            or label["collection_group_id"] != entity["collection_group_id"]
            or entity["representation"] != "borg_machine"
            or entity["identity_resolution_status"] != "trace_scoped_machine_id"
        ):
            raise ValueError("invalid Host label or unsupported entity identity")
        attributes = dict(entity["attributes"] or [])
        if "Host" in attributes or "entity_type" in attributes:
            raise ValueError("entity label leaked into Host model features")
        split_counts[split_by_entity[label["target_entity_id"]]] += 1

    with (dataset_path / "class-coverage.csv").open(
        "r", newline="", encoding="utf-8"
    ) as stream:
        coverage = list(csv.DictReader(stream))
    if (
        len(coverage) != 100
        or {row["entity_type"] for row in coverage} != set(class_ids)
    ):
        raise ValueError("class-coverage.csv must contain all 100 ontology classes")
    for row in coverage:
        if int(row["class_id"]) != class_ids[row["entity_type"]]:
            raise ValueError("coverage class ID differs from the stable mapping")
    host_coverage = next(row for row in coverage if row["entity_type"] == "Host")
    for split in ("train", "validation", "test"):
        if int(host_coverage[f"{split}_source_labeled_records"]) != split_counts[split]:
            raise ValueError("Host coverage differs from source labels")
        if int(host_coverage[f"{split}_independent_runtime_entities"]) != split_counts[
            split
        ]:
            raise ValueError("Host identity coverage differs from unique entity IDs")

    for table_name in (
        "observations.parquet",
        "relations.parquet",
        "incidents.parquet",
        "actions.parquet",
    ):
        if pq.read_metadata(dataset_path / table_name).num_rows:
            raise ValueError(f"unsupported source data was synthesized in {table_name}")
    metrics = json.loads((dataset_path / "metrics.json").read_text(encoding="utf-8"))
    if metrics["counts"] != manifest["counts"]:
        raise ValueError("metrics summary differs from dataset manifest")
    if manifest["counts"]["runtime_host_identities"] != len(entities):
        raise ValueError("Host count differs from dataset manifest")
    if len(entities) != manifest["counts"]["unique_machine_ids"]:
        raise ValueError("Host identities differ from unique machine IDs in source")

    return {
        "dataset_path": str(dataset_path),
        "host_identities": len(entities),
        "entity_type_labels": len(labels),
        "ontology_classes": len(coverage),
        "labeled_records_by_split": dict(split_counts),
        "independent_cells": manifest["counts"]["independent_cells"],
    }
