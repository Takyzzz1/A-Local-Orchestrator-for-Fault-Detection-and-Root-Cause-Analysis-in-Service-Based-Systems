from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
from collections import Counter, defaultdict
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

SOURCE_ID = "RCAEval-RE1-SS"
SOURCE_URI = "https://huggingface.co/datasets/phamquiluan/RCAEval"
SOURCE_REVISION = "8b6c06a7a15bcecdbf70b611a13b789c5925dc17"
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


def _stable_id(namespace: str, *parts: str) -> str:
    if not namespace or any(not isinstance(part, str) or not part for part in parts):
        raise ValueError("stable identity parts must be non-empty strings")
    return hashlib.sha256("\0".join((namespace, *parts)).encode("utf-8")).hexdigest()


def _canonical_group(row: dict[str, Any]) -> str:
    return json.dumps(
        [row["dataset"], row["system"], row["root_cause_service"], row["fault"]],
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _is_re1_ss_case(row: dict[str, Any]) -> bool:
    return row.get("dataset") == "RE1-SS" and row.get("suite") == "RE1"


def _provenance(
    artifact_sha256: str,
    locator: str,
    source_record_id: str,
) -> dict[str, str]:
    return {
        "source_id": SOURCE_ID,
        "source_uri": SOURCE_URI,
        "source_revision": SOURCE_REVISION,
        "artifact_sha256": artifact_sha256,
        "locator": locator,
        "source_record_id": source_record_id,
    }


def _observation_state(metric: str, value: float | None) -> str:
    if value is None:
        return "missing"
    if metric == "error":
        return "observed_error" if value > 0 else "observed_no_error"
    return "observed"


def _assert_source_inputs(source_root: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    source_manifest_path = source_root / "source-manifest.json"
    case_index_path = source_root / "cases-re1-ss-development.parquet"
    split_path = source_root / "development-splits.parquet"
    readme_path = source_root / "README.md"
    required = (source_manifest_path, case_index_path, split_path, readme_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing RCAEval source inputs: " + ", ".join(missing))

    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest["source"]["revision"] != SOURCE_REVISION:
        raise ValueError("RCAEval source revision does not match the pinned revision")
    if source_manifest["source"]["license"] != "MIT":
        raise ValueError("RCAEval license evidence is not MIT")

    expected_hashes = source_manifest["sha256"]
    copied_inputs: dict[str, str] = {}
    source_files = sorted((source_root / "cases").rglob("*"))
    for path in source_files:
        if not path.is_file():
            continue
        relative = path.relative_to(source_root).as_posix()
        manifest_path = "raw/" + relative
        expected = expected_hashes.get(manifest_path)
        if expected is None:
            raise ValueError(f"source manifest does not pin copied input: {manifest_path}")
        actual = _sha256_file(path)
        if actual != expected:
            raise ValueError(f"source checksum mismatch: {manifest_path}")
        copied_inputs[relative] = actual

    for local_name, manifest_name in (
        ("README.md", "raw/README.md"),
        ("cases-re1-ss-development.parquet", "raw/cases-re1-ss-development.parquet"),
    ):
        actual = _sha256_file(source_root / local_name)
        if actual != expected_hashes.get(manifest_name):
            raise ValueError(f"source checksum mismatch: {manifest_name}")
        copied_inputs[local_name] = actual

    split_hash = _sha256_file(split_path)
    if split_hash != expected_hashes.get("splits.parquet"):
        raise ValueError("development split checksum does not match source manifest")
    copied_inputs["development-splits.parquet"] = split_hash
    copied_inputs["source-manifest.json"] = _sha256_file(source_manifest_path)

    cases = pq.read_table(case_index_path).to_pylist()
    if not cases:
        raise ValueError("RCAEval case index is empty")
    if len({row["case"] for row in cases}) != len(cases):
        raise ValueError("RCAEval case index contains duplicate case names")

    for row in cases:
        if not _is_re1_ss_case(row):
            raise ValueError(f"unexpected suite in selected input: {row['case']}")
        case_dir = source_root / "cases" / row["case"]
        metrics_path = case_dir / "metrics.parquet"
        injection_path = case_dir / "inject_time.txt"
        if not metrics_path.is_file() or not injection_path.is_file():
            raise FileNotFoundError(f"incomplete source case: {row['case']}")
        row["inject_time_source"] = int(injection_path.read_text(encoding="utf-8").strip())
        if row["inject_time_source"] != int(row["inject_time"]):
            raise ValueError(f"case index and injection timestamp disagree: {row['case']}")

    return cases, copied_inputs


def _load_splits(
    source_root: Path, cases: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    split_rows = pq.read_table(source_root / "development-splits.parquet").to_pylist()
    split_by_capture = {row["capture_id"]: row for row in split_rows}
    if len(split_by_capture) != len(split_rows):
        raise ValueError("split table contains duplicate capture IDs")

    split_by_case: dict[str, dict[str, str]] = {}
    output_rows: list[dict[str, str]] = []
    seen_groups: dict[str, str] = {}
    for case in cases:
        capture_id = _stable_id(
            "RCAEval/RE1-SS/capture",
            SOURCE_REVISION,
            case["case"],
        )
        split_row = split_by_capture.get(capture_id)
        if split_row is None:
            raise ValueError(f"case has no preserved development split: {case['case']}")
        expected_group = _stable_id("RCAEval/group", _canonical_group(case))
        if split_row["group_id"] != expected_group:
            raise ValueError(f"group identity mismatch for case: {case['case']}")
        split = split_row["split"]
        if split not in {"train", "validation"}:
            raise ValueError(f"development input contains disallowed split: {split}")
        previous = seen_groups.setdefault(expected_group, split)
        if previous != split:
            raise ValueError(f"group crosses splits: {expected_group}")
        split_by_case[case["case"]] = {
            "capture_id": capture_id,
            "group_id": expected_group,
            "split": split,
        }
        output_rows.append(
            {
                "capture_id": capture_id,
                "group_id": expected_group,
                "split": split,
            }
        )

    if len(split_rows) != len(cases):
        raise ValueError("split table has rows outside the selected development cases")
    return split_by_case, output_rows


def _load_class_mapping(root: Path) -> tuple[dict[str, int], str]:
    mapping_path = root / "configs" / "class-mapping.json"
    ontology_path = root / "configs" / "ontology.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    ontology_hash = _sha256_file(ontology_path)
    if mapping["ontology_sha256"] != ontology_hash:
        raise ValueError("ontology checksum differs from the preserved class mapping")
    class_ids = {name: int(class_id) for class_id, name in mapping["class_ids"].items()}
    if len(class_ids) != 100 or class_ids.get("Service") != 1:
        raise ValueError("official 100-class mapping is malformed")
    return class_ids, ontology_hash


def _write_parquet(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _write_observations(
    output_path: Path,
    source_root: Path,
    cases: list[dict[str, Any]],
    split_by_case: dict[str, dict[str, str]],
    source_hashes: dict[str, str],
) -> int:
    writer: pq.ParquetWriter | None = None
    observation_count = 0
    try:
        writer = pq.ParquetWriter(output_path, OBSERVATION_SCHEMA, compression="zstd")
        for case in cases:
            case_id = case["case"]
            split = split_by_case[case_id]
            metrics_path = source_root / "cases" / case_id / "metrics.parquet"
            metrics_hash = source_hashes[f"cases/{case_id}/metrics.parquet"]
            table = pq.read_table(metrics_path)
            names = table.column_names
            if not names or names[0] != "time":
                raise ValueError(f"metrics table has no leading time field: {case_id}")
            timestamps = table.column("time").to_pylist()
            grouped_columns: dict[str, list[tuple[str, list[Any]]]] = defaultdict(list)
            for name in names[1:]:
                if "_" not in name:
                    raise ValueError(f"metric column lacks source service prefix: {name}")
                service, metric = name.split("_", 1)
                if not service or not metric:
                    raise ValueError(f"invalid source metric column: {name}")
                grouped_columns[service].append((metric, table.column(name).to_pylist()))

            entity_ids = {
                service: _stable_id(
                    "LogRCA/source-metric-subject",
                    SOURCE_REVISION,
                    case_id,
                    service,
                )
                for service in grouped_columns
            }
            rows: list[dict[str, Any]] = []
            for row_index, timestamp in enumerate(timestamps):
                window_id = _stable_id(
                    "RCAEval/window",
                    split["capture_id"],
                    str(int(timestamp)),
                )
                for service, metrics in grouped_columns.items():
                    values: list[tuple[str, float | None]] = []
                    masks: list[tuple[str, str]] = []
                    for metric, series in metrics:
                        raw_value = series[row_index]
                        value = None if raw_value is None else float(raw_value)
                        values.append((metric, value))
                        masks.append((metric, _observation_state(metric, value)))

                    rows.append(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "observation_id": _stable_id(
                                "LogRCA/observation-window",
                                window_id,
                                entity_ids[service],
                            ),
                            "window_id": window_id,
                            "entity_id": entity_ids[service],
                            "timestamp_unix_seconds": int(timestamp),
                            "signal_kind": "metric",
                            "values": values,
                            "payload": None,
                            "observation_mask": masks,
                            "measurement_age_seconds": None,
                            "deployment_id": None,
                            "collection_group_id": split["group_id"],
                            "provenance": _provenance(
                                metrics_hash,
                                f"metrics.parquet#row={row_index}",
                                case_id,
                            ),
                        }
                    )
                if len(rows) >= 4096:
                    writer.write_table(pa.Table.from_pylist(rows, schema=OBSERVATION_SCHEMA))
                    observation_count += len(rows)
                    rows.clear()
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=OBSERVATION_SCHEMA))
                observation_count += len(rows)
    finally:
        if writer is not None:
            writer.close()
    return observation_count


def _build_labels_and_entities(
    root: Path,
    source_root: Path,
    cases: list[dict[str, Any]],
    split_by_case: dict[str, dict[str, str]],
    source_hashes: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    readme_hash = source_hashes["README.md"]
    index_hash = source_hashes["cases-re1-ss-development.parquet"]
    entities: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    incidents: list[dict[str, Any]] = []
    service_by_case: dict[tuple[str, str], str] = {}
    split_windows: Counter[str] = Counter()

    for case in cases:
        case_id = case["case"]
        split = split_by_case[case_id]
        capture_id = split["capture_id"]
        group_id = split["group_id"]
        metrics_path = source_root / "cases" / case_id / "metrics.parquet"
        metrics = pq.read_table(metrics_path, columns=["time"])
        subject_names = sorted(
            {
                column.split("_", 1)[0]
                for column in pq.read_schema(metrics_path).names
                if column != "time" and "_" in column
            }
        )
        case_entities: dict[str, str] = {}
        for service in subject_names:
            entity_id = _stable_id(
                "LogRCA/source-metric-subject",
                SOURCE_REVISION,
                case_id,
                service,
            )
            case_entities[service] = entity_id
            service_by_case[(case_id, service)] = entity_id
            metrics_sha = source_hashes[f"cases/{case_id}/metrics.parquet"]
            entities.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "entity_id": entity_id,
                    "display_name": service,
                    "representation": "source_metric_subject",
                    "identity_resolution_status": "capture_scoped_unresolved",
                    "deployment_id": None,
                    "application_family": case["system_name"],
                    "source_case_id": case_id,
                    "collection_group_id": group_id,
                    "attributes": [
                        ("source_system", case["system"]),
                    ],
                    "provenance": _provenance(
                        metrics_sha,
                        "metrics.parquet#service-prefix",
                        case_id,
                    ),
                }
            )
            labels.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "label_id": _stable_id(
                        "LogRCA/label/entity-type",
                        entity_id,
                        "Service",
                    ),
                    "target_type": "entity_type",
                    "target_id": entity_id,
                    "target_entity_id": entity_id,
                    "value": "Service",
                    "label_source": "rule",
                    "verification_status": "source_schema",
                    "evidence_ids": [f"{readme_hash}:metric-column-naming"],
                    "deployment_id": None,
                    "collection_group_id": group_id,
                    "provenance": _provenance(
                        readme_hash,
                        "README.md#metric-column-naming",
                        case_id,
                    ),
                }
            )

        incident_id = capture_id
        inject_time = int(case["inject_time_source"])
        injection_path = source_root / "cases" / case_id / "inject_time.txt"
        injection_hash = source_hashes[f"cases/{case_id}/inject_time.txt"]
        incidents.append(
            {
                "schema_version": SCHEMA_VERSION,
                "incident_id": incident_id,
                "source_case_id": case_id,
                "application_family": case["system_name"],
                "collection_group_id": group_id,
                "deployment_id": None,
                "fault_start_time_unix_seconds": inject_time,
                "fault_end_time_unix_seconds": None,
                "recovery_status": "unverified",
                "provenance": _provenance(
                    injection_hash,
                    "inject_time.txt",
                    case_id,
                ),
            }
        )
        labels.extend(
            [
                {
                    "schema_version": SCHEMA_VERSION,
                    "label_id": _stable_id("LogRCA/label/root-cause", incident_id),
                    "target_type": "root_cause",
                    "target_id": incident_id,
                    "target_entity_id": case_entities.get(case["root_cause_service"]),
                    "value": case["root_cause_service"],
                    "label_source": "weak",
                    "verification_status": "unverified",
                    "evidence_ids": [f"{index_hash}:case:{case_id}"],
                    "deployment_id": None,
                    "collection_group_id": group_id,
                    "provenance": _provenance(
                        index_hash,
                        f"cases-re1-ss-development.parquet#case={case_id}",
                        case_id,
                    ),
                },
                {
                    "schema_version": SCHEMA_VERSION,
                    "label_id": _stable_id("LogRCA/label/fault-type", incident_id),
                    "target_type": "fault_type",
                    "target_id": incident_id,
                    "target_entity_id": None,
                    "value": case["fault"],
                    "label_source": "weak",
                    "verification_status": "unverified",
                    "evidence_ids": [
                        f"{index_hash}:case:{case_id}",
                        f"{injection_hash}:inject_time.txt",
                    ],
                    "deployment_id": None,
                    "collection_group_id": group_id,
                    "provenance": _provenance(
                        index_hash,
                        f"cases-re1-ss-development.parquet#case={case_id}",
                        case_id,
                    ),
                },
            ]
        )

        for timestamp in metrics.column("time").to_pylist():
            timestamp = int(timestamp)
            window_id = _stable_id(
                "RCAEval/window",
                capture_id,
                str(timestamp),
            )
            phase = "pre_injection" if timestamp < inject_time else "post_injection"
            labels.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "label_id": _stable_id("LogRCA/label/fault-phase", window_id),
                    "target_type": "fault_phase",
                    "target_id": window_id,
                    "target_entity_id": None,
                    "value": phase,
                    "label_source": "rule",
                    "verification_status": "injection_time",
                    "evidence_ids": [
                        f"{index_hash}:case:{case_id}",
                        f"{injection_hash}:inject_time.txt",
                    ],
                    "deployment_id": None,
                    "collection_group_id": group_id,
                    "provenance": _provenance(
                        injection_hash,
                        "inject_time.txt",
                        case_id,
                    ),
                }
            )
            split_windows[split["split"]] += 1

    for case in cases:
        if case["root_cause_service"] not in {
            service for source_case, service in service_by_case if source_case == case["case"]
        }:
            raise ValueError(f"root-cause service has no metric subject: {case['case']}")
    return (
        entities,
        labels,
        incidents,
        [
            {"split": split, "phase_window_count": count}
            for split, count in sorted(split_windows.items())
        ],
    )


def _write_class_coverage(
    path: Path,
    root: Path,
    class_ids: dict[str, int],
    entities: list[dict[str, Any]],
    split_by_case: dict[str, dict[str, str]],
) -> None:
    ontology = json.loads((root / "configs" / "ontology.json").read_text(encoding="utf-8"))
    class_names = [row["id"] for row in ontology["types"]]
    split_by_group = {
        row["group_id"]: row["split"]
        for row in (
            {
                "group_id": value["group_id"],
                "split": value["split"],
            }
            for value in split_by_case.values()
        )
    }
    service_split_counts: Counter[str] = Counter()
    for entity in entities:
        service_split_counts[split_by_group[entity["collection_group_id"]]] += 1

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
            is_service = class_name == "Service"
            writer.writerow(
                {
                    "class_id": class_ids[class_name],
                    "entity_type": class_name,
                    "source_id": SOURCE_ID if is_service else "",
                    "train_source_labeled_records": service_split_counts["train"]
                    if is_service
                    else 0,
                    "validation_source_labeled_records": service_split_counts["validation"]
                    if is_service
                    else 0,
                    "test_source_labeled_records": 0,
                    "train_independent_runtime_entities": 0,
                    "validation_independent_runtime_entities": 0,
                    "test_independent_runtime_entities": 0,
                    "label_source": "rule" if is_service else "",
                    "coverage_status": (
                        "source_labeled_capture_scoped_records_only"
                        if is_service
                        else "not_supported_by_this_source"
                    ),
                }
            )


def build_dataset(project_root: Path) -> Path:
    source_root = project_root / "data" / "raw" / "rcaeval-re1-ss"
    output_path = project_root / "data" / "processed" / "rcaeval-re1-ss"
    staging_path = output_path.with_name(output_path.name + ".staging")
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(
            "refusing to overwrite an existing dataset or staging directory: "
            f"{output_path if output_path.exists() else staging_path}"
        )

    cases, source_hashes = _assert_source_inputs(source_root)
    class_ids, ontology_hash = _load_class_mapping(project_root)
    split_by_case, split_rows = _load_splits(source_root, cases)
    staging_path.mkdir(parents=True)

    entities, labels, incidents, phase_counts = _build_labels_and_entities(
        project_root,
        source_root,
        cases,
        split_by_case,
        source_hashes,
    )
    _write_parquet(staging_path / "entities.parquet", entities, ENTITY_SCHEMA)
    _write_parquet(staging_path / "labels.parquet", labels, LABEL_SCHEMA)
    _write_parquet(staging_path / "splits.parquet", split_rows, SPLIT_SCHEMA)
    _write_parquet(staging_path / "incidents.parquet", incidents, INCIDENT_SCHEMA)
    _write_parquet(staging_path / "relations.parquet", [], RELATION_SCHEMA)
    _write_parquet(staging_path / "actions.parquet", [], ACTION_SCHEMA)
    observation_count = _write_observations(
        staging_path / "observations.parquet",
        source_root,
        cases,
        split_by_case,
        source_hashes,
    )
    _write_class_coverage(
        staging_path / "class-coverage.csv",
        project_root,
        class_ids,
        entities,
        split_by_case,
    )

    split_case_counts = Counter(row["split"] for row in split_rows)
    split_group_counts = Counter((row["split"], row["group_id"]) for row in split_rows)
    class_label_count = sum(row["target_type"] == "entity_type" for row in labels)
    if class_label_count != len(entities):
        raise ValueError("each extracted metric subject must have exactly one entity-type label")

    counts = {
        "case_count": len(cases),
        "source_metric_subject_records": len(entities),
        "independent_runtime_entities": 0,
        "entity_type_labels": class_label_count,
        "observation_records": observation_count,
        "relation_records": 0,
        "incident_records": len(incidents),
        "root_cause_labels": sum(row["target_type"] == "root_cause" for row in labels),
        "fault_type_labels": sum(row["target_type"] == "fault_type" for row in labels),
        "fault_phase_labels": sum(row["target_type"] == "fault_phase" for row in labels),
        "action_records": 0,
        "phase_windows_by_split": phase_counts,
    }
    (staging_path / "metrics.json").write_text(
        json.dumps(
            {
                "dataset_id": "RCAEval-RE1-SS-clean-development",
                "seed": SEED,
                "git_head": _git_head(project_root),
                "counts": counts,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    file_hashes = {name: _sha256_file(staging_path / name) for name in OUTPUT_FILES}
    source_manifest = json.loads((source_root / "source-manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "RCAEval-RE1-SS-clean-development",
        "source": {
            "id": SOURCE_ID,
            "uri": SOURCE_URI,
            "revision": SOURCE_REVISION,
            "license": "MIT",
            "license_evidence": source_manifest["source"]["license_evidence"],
            "selected_suite": "RE1-SS",
            "readme_sha256": source_hashes["README.md"],
        },
        "seed": SEED,
        "git_head": _git_head(project_root),
        "generator": {
            "command": ["python", "main.py", "build-rcaeval"],
            "python_version": platform.python_version(),
            "pyarrow_version": pa.__version__,
            "adapter_sha256": _sha256_file(Path(__file__)),
            "schema_sha256": _sha256_file(Path(schema_module.__file__)),
            "class_mapping_sha256": _sha256_file(project_root / "configs" / "class-mapping.json"),
        },
        "ontology_sha256": ontology_hash,
        "split_policy": {
            "copied_from_verified_development_artifact": True,
            "seed": SEED,
            "group_key": ["dataset", "system", "root_cause_service", "fault"],
            "train_cases": split_case_counts["train"],
            "validation_cases": split_case_counts["validation"],
            "test_cases": 0,
            "train_groups": len({g for s, g in split_group_counts if s == "train"}),
            "validation_groups": len({g for s, g in split_group_counts if s == "validation"}),
            "test_access": "disabled",
            "group_leakage": False,
        },
        "extraction_policy": {
            "service_label_rule": "Pinned README defines metric columns as {service}_{metric}.",
            "identity_resolution": "capture_scoped_unresolved; not independent runtime identity",
            "entity_type_label_is_a_feature": False,
            "relations": "none inferred; source suite has metrics only",
            "missing_metric_values": "preserved as null with observation_mask=missing",
            "root_cause_and_fault_labels": "retained as weak/unverified supervision",
            "fault_phase": "pre/post injection only; not normal/faulty classification",
            "recovery": "unverified; no recovery labels are manufactured",
        },
        "counts": counts,
        "source_inputs": dict(sorted(source_hashes.items())),
        "sha256": file_hashes,
    }
    (staging_path / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    verify_dataset(staging_path)
    os.replace(staging_path, output_path)
    return output_path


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


def verify_dataset(dataset_path: Path) -> dict[str, Any]:
    manifest_path = dataset_path / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    project_root = dataset_path.resolve().parents[2]
    source_root = project_root / "data" / "raw" / "rcaeval-re1-ss"
    for name, expected in manifest["sha256"].items():
        actual = _sha256_file(dataset_path / name)
        if actual != expected:
            raise ValueError(f"derived dataset checksum mismatch: {name}")
    for name, expected in manifest["source_inputs"].items():
        actual = _sha256_file(source_root / name)
        if actual != expected:
            raise ValueError(f"source input checksum mismatch: {name}")
    if _sha256_file(project_root / "configs" / "ontology.json") != manifest["ontology_sha256"]:
        raise ValueError("ontology checksum differs from dataset manifest")
    if (
        _sha256_file(project_root / "configs" / "class-mapping.json")
        != manifest["generator"]["class_mapping_sha256"]
    ):
        raise ValueError("class mapping checksum differs from dataset manifest")

    splits = pq.read_table(dataset_path / "splits.parquet").to_pylist()
    if len({row["capture_id"] for row in splits}) != len(splits):
        raise ValueError("split table contains duplicate capture IDs")
    split_by_group: dict[str, str] = {}
    for row in splits:
        if row["split"] not in {"train", "validation"}:
            raise ValueError(f"unexpected split: {row['split']}")
        previous = split_by_group.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"group leakage across splits: {row['group_id']}")

    entities = pq.read_table(dataset_path / "entities.parquet").to_pylist()
    entity_by_id = {row["entity_id"]: row for row in entities}
    if len(entity_by_id) != len(entities):
        raise ValueError("entity IDs are not unique")
    if any(
        row["representation"] != "source_metric_subject"
        or row["identity_resolution_status"] != "capture_scoped_unresolved"
        or row["deployment_id"] is not None
        for row in entities
    ):
        raise ValueError("RCAEval subjects must remain capture-scoped and unresolved")

    incidents = pq.read_table(dataset_path / "incidents.parquet").to_pylist()
    incident_by_id = {row["incident_id"]: row for row in incidents}
    if len(incident_by_id) != len(incidents):
        raise ValueError("incident IDs are not unique")

    labels_table = pq.read_table(dataset_path / "labels.parquet")
    labels = labels_table.to_pylist()
    if len({row["label_id"] for row in labels}) != len(labels):
        raise ValueError("label IDs are not unique")
    entity_type_labels = [row for row in labels if row["target_type"] == "entity_type"]
    if len(entity_type_labels) != len(entity_by_id):
        raise ValueError("entity label count differs from extracted subject count")
    for row in entity_type_labels:
        entity = entity_by_id.get(row["target_entity_id"])
        if (
            entity is None
            or row["target_id"] != row["target_entity_id"]
            or row["value"] != "Service"
            or row["label_source"] != "rule"
            or row["verification_status"] != "source_schema"
            or entity["collection_group_id"] != row["collection_group_id"]
        ):
            raise ValueError("invalid entity-type label or missing entity reference")
    for row in labels:
        if row["target_type"] == "root_cause":
            incident = incident_by_id.get(row["target_id"])
            entity = entity_by_id.get(row["target_entity_id"])
            if (
                incident is None
                or entity is None
                or row["label_source"] != "weak"
                or row["verification_status"] != "unverified"
                or incident["collection_group_id"] != row["collection_group_id"]
                or entity["collection_group_id"] != row["collection_group_id"]
                or entity["source_case_id"] != incident["source_case_id"]
            ):
                raise ValueError("invalid or unsupported root-cause supervision")
        elif row["target_type"] == "fault_type":
            incident = incident_by_id.get(row["target_id"])
            if (
                incident is None
                or row["label_source"] != "weak"
                or row["verification_status"] != "unverified"
                or incident["collection_group_id"] != row["collection_group_id"]
            ):
                raise ValueError("invalid or unsupported fault-type supervision")
        elif row["target_type"] not in {"entity_type", "fault_phase"}:
            raise ValueError(f"unexpected supervision type: {row['target_type']}")

    observation_path = dataset_path / "observations.parquet"
    observation_count = 0
    window_to_group: dict[str, str] = {}
    for batch in pq.ParquetFile(observation_path).iter_batches(
        batch_size=4096,
        columns=[
            "window_id",
            "entity_id",
            "signal_kind",
            "values",
            "payload",
            "observation_mask",
            "measurement_age_seconds",
            "deployment_id",
            "collection_group_id",
        ],
    ):
        for row in batch.to_pylist():
            entity = entity_by_id.get(row["entity_id"])
            if entity is None:
                raise ValueError("observation references a missing entity")
            if entity["collection_group_id"] != row["collection_group_id"]:
                raise ValueError("observation and entity group IDs differ")
            if (
                row["signal_kind"] != "metric"
                or row["payload"] is not None
                or row["measurement_age_seconds"] is not None
                or row["deployment_id"] is not None
            ):
                raise ValueError("RCAEval metric record contains unsupported or fabricated fields")
            values = dict(row["values"])
            masks = dict(row["observation_mask"])
            if values.keys() != masks.keys():
                raise ValueError("observation values and masks have different fields")
            for metric, value in values.items():
                if masks[metric] != _observation_state(metric, value):
                    raise ValueError("observation mask does not match the source value")
            previous_group = window_to_group.setdefault(
                row["window_id"],
                row["collection_group_id"],
            )
            if previous_group != row["collection_group_id"]:
                raise ValueError("one observation window crosses collection groups")
            observation_count += 1

    if len(incidents) != len(splits):
        raise ValueError("incident count differs from selected captures")
    if any(
        row["recovery_status"] != "unverified" or row["deployment_id"] is not None
        for row in incidents
    ):
        raise ValueError("recovery status must remain unverified without evidence")
    if any(row["deployment_id"] is not None for row in labels):
        raise ValueError("labels must not claim deployment identity absent from the source")
    phase_labels = [row for row in labels if row["target_type"] == "fault_phase"]
    if {row["target_id"] for row in phase_labels} != set(window_to_group):
        raise ValueError("fault-phase labels do not match observed windows")
    for row in phase_labels:
        if (
            row["value"] not in {"pre_injection", "post_injection"}
            or row["verification_status"] != "injection_time"
            or window_to_group[row["target_id"]] != row["collection_group_id"]
        ):
            raise ValueError("invalid fault-phase label")

    actions = pq.read_table(dataset_path / "actions.parquet")
    relations = pq.read_table(dataset_path / "relations.parquet")
    if actions.num_rows != 0 or relations.num_rows != 0:
        raise ValueError("unsupported action or relation records must not be synthesized")

    with (dataset_path / "class-coverage.csv").open("r", newline="", encoding="utf-8") as stream:
        coverage = list(csv.DictReader(stream))
    if len(coverage) != 100 or len({row["class_id"] for row in coverage}) != 100:
        raise ValueError("class-coverage.csv must contain all 100 stable ontology IDs")
    service_coverage = next(
        (row for row in coverage if row["entity_type"] == "Service"),
        None,
    )
    if service_coverage is None:
        raise ValueError("class-coverage.csv does not contain Service")
    service_labels_by_split = Counter(
        split_by_group[row["collection_group_id"]] for row in entity_type_labels
    )
    if (
        int(service_coverage["train_source_labeled_records"]) != service_labels_by_split["train"]
        or int(service_coverage["validation_source_labeled_records"])
        != service_labels_by_split["validation"]
        or int(service_coverage["test_source_labeled_records"]) != 0
    ):
        raise ValueError("Service coverage counts differ from entity labels")

    if manifest["counts"]["observation_records"] != observation_count:
        raise ValueError("observation row count differs from manifest")
    if manifest["split_policy"]["test_cases"] != 0:
        raise ValueError("locked Test must remain unopened")
    if manifest["counts"]["source_metric_subject_records"] != len(entity_by_id):
        raise ValueError("entity count differs from manifest")
    if manifest["counts"]["incident_records"] != len(incidents):
        raise ValueError("incident count differs from manifest")
    metrics = json.loads((dataset_path / "metrics.json").read_text(encoding="utf-8"))
    if metrics["counts"] != manifest["counts"]:
        raise ValueError("metrics summary differs from dataset manifest")
    return {
        "dataset_path": str(dataset_path),
        "cases": len(splits),
        "source_metric_subject_records": len(entity_by_id),
        "entity_type_labels": len(entity_type_labels),
        "observation_records": observation_count,
        "test_cases": 0,
        "classes": len(coverage),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the clean RCAEval RE1-SS dataset.")
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        help="Dataset path for verification; defaults to the clean processed bundle.",
    )
    args = parser.parse_args()
    if args.command == "build":
        result_path = build_dataset(args.project_root.resolve())
        print(f"Built: {result_path}")
        print(json.dumps(verify_dataset(result_path), indent=2))
        return
    dataset_path = args.dataset_path or (
        args.project_root / "data" / "processed" / "rcaeval-re1-ss"
    )
    print(json.dumps(verify_dataset(dataset_path.resolve()), indent=2))


if __name__ == "__main__":
    main()
