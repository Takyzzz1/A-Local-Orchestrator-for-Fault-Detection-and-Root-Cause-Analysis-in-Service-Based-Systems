from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from logrca.preprocessing.evidence import verify_local_evidence_file


SCHEMA_VERSION = "logrca-gnn1-classwise-fault-intake-v2"
TAXONOMY_SCHEMA_VERSION = "logrca-fault-taxonomy-v1"
SPLIT_SCHEMA_VERSION = "logrca-source-group-splits-v1"
SPLITS = {"train", "validation"}
LABELS = {"normal", "fault"}


def _required_text(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    if value.startswith(("REPLACE_", "TEMPLATE_")):
        raise ValueError(f"{key} still contains a template placeholder")
    return value


def _timestamp(value: Any, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite timestamp")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field} must be a finite timestamp")
    return value


def _validate_evidence(
    evidence: Any,
    name: str,
    expected_record_id: str,
    evidence_root: Path,
    expected: Mapping[str, Any],
) -> Mapping[str, Any]:
    if not isinstance(evidence, Mapping):
        raise ValueError(f"{name} evidence reference is required")
    for field in ("source_id", "source_revision", "source_record_id"):
        _required_text(evidence, field)
    if evidence["source_record_id"] != expected_record_id:
        raise ValueError(f"{name} evidence must identify the exact source record")
    path = verify_local_evidence_file(evidence_root, evidence)
    _, separator, pointer = evidence["locator"].partition("#")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if separator:
            if not pointer.startswith("/"):
                raise ValueError("Expected JSON pointer")
            for token in pointer[1:].split("/"):
                key = token.replace("~1", "/").replace("~0", "~")
                if isinstance(payload, list):
                    if not key.isascii() or not key.isdecimal():
                        raise ValueError("Invalid JSON pointer array index")
                    payload = payload[int(key)]
                else:
                    payload = payload[key]
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        raise ValueError(f"Cannot resolve {name} evidence record") from error
    expected = {
        **expected,
        **{key: evidence[key] for key in ("source_id", "source_revision", "source_record_id")},
    }
    if not isinstance(payload, Mapping) or any(
        key not in payload or payload[key] != value for key, value in expected.items()
    ):
        raise ValueError(f"{name} evidence content disagrees with intake")
    return payload


def validate_fault_record(
    record: Mapping[str, Any],
    evidence_root: Path,
    target_classes: set[str],
    fault_types: set[str],
    source_groups: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported GNN1 fault-intake schema version")

    text_fields = (
        "sample_id",
        "incident_id",
        "target_entity_id",
        "target_entity_source_record_id",
        "target_entity_class",
        "application_family",
        "deployment_id",
        "group_id",
        "split",
        "feature_window_id",
        "label_source_record_id",
        "label_author_id",
    )
    for field in text_fields:
        _required_text(record, field)

    if record["target_entity_class"] not in target_classes:
        raise ValueError("target_entity_class is not in the frozen GNN0 V8 27-class target set")
    split = record["split"]
    if not isinstance(split, str) or split not in SPLITS:
        raise ValueError("Only source-preserved Train/Validation records are allowed")
    group = source_groups.get(record["group_id"])
    if group is None:
        raise ValueError("Record group is missing from the source split manifest")
    if group["split"] != split:
        raise ValueError("Record split disagrees with the source split manifest")
    for field in ("application_family", "deployment_id"):
        if group[field] != record[field]:
            raise ValueError(f"Record {field} disagrees with its source group")

    window_start = _timestamp(record.get("window_start_unix_seconds"), "window_start_unix_seconds")
    window_end = _timestamp(record.get("window_end_unix_seconds"), "window_end_unix_seconds")
    if window_start > window_end:
        raise ValueError("Feature window is inverted")

    prediction = _timestamp(record.get("prediction_time_unix_seconds"), "prediction_time")
    available = _timestamp(record.get("feature_available_at_unix_seconds"), "feature_available_at")
    if not window_end <= available < prediction:
        raise ValueError("Feature window must be available strictly before prediction")

    label = record.get("label")
    if not isinstance(label, str) or label not in LABELS:
        raise ValueError("label must be 'normal' or 'fault'")
    fault_type = record.get("fault_type_id")
    interval = record.get("fault_interval")
    exposure = record.get("normal_exposure")
    if label == "normal":
        if fault_type is not None or interval is not None:
            raise ValueError("Normal windows must not claim a fault type or fault interval")
        if not isinstance(exposure, Mapping) or not (
            _timestamp(exposure.get("start"), "normal_exposure.start") <= window_start
            and _timestamp(exposure.get("end"), "normal_exposure.end") >= prediction
        ):
            raise ValueError("Normal exposure must cover the window through prediction")
    else:
        if exposure is not None:
            raise ValueError("Fault records cannot claim normal exposure")
        if not isinstance(fault_type, str) or not fault_type.strip():
            raise ValueError("Fault windows require a fault_type_id")
        if fault_type not in fault_types:
            raise ValueError("fault_type_id is missing from the declared taxonomy")
        if not isinstance(interval, Mapping):
            raise ValueError("Fault windows require a source-backed fault_interval")
        fault_start = _timestamp(interval.get("start"), "fault_interval.start")
        fault_end_value = interval.get("end")
        fault_end = (
            None if fault_end_value is None else _timestamp(fault_end_value, "fault_interval.end")
        )
        if fault_end is not None and fault_start > fault_end:
            raise ValueError("Fault interval is inverted")
        if fault_start > prediction or (fault_end is not None and fault_end < prediction):
            raise ValueError("Fault interval must contain prediction time")

    review = record.get("review")
    if not isinstance(review, Mapping) or review.get("status") != "independently_reviewed":
        raise ValueError("An independent label-evidence review is required")
    reviewer_id = _required_text(review, "reviewer_id")
    if reviewer_id == record["label_author_id"]:
        raise ValueError("Label reviewer must be independent from the label author")
    reviewed_at = _timestamp(review.get("reviewed_at"), "review.reviewed_at")
    if reviewed_at < prediction:
        raise ValueError("Label review must occur at or after prediction")

    _validate_evidence(
        record.get("entity_mapping_evidence"),
        "entity mapping",
        record["target_entity_source_record_id"],
        evidence_root,
        {key: record.get(key) for key in ("target_entity_id", "target_entity_class")},
    )
    features = _validate_evidence(
        record.get("feature_window_evidence"),
        "feature window",
        record["feature_window_id"],
        evidence_root,
        {
            key: record.get(key)
            for key in (
                "target_entity_id",
                "incident_id",
                "group_id",
                "split",
                "window_start_unix_seconds",
                "window_end_unix_seconds",
                "feature_available_at_unix_seconds",
            )
        },
    )
    observations = features.get("observations")
    if not isinstance(observations, list) or not observations:
        raise ValueError("Feature window evidence must contain observations")
    observation_ids = set()
    for observation in observations:
        if not isinstance(observation, Mapping):
            raise ValueError("Feature observation must be an object")
        observation_id = _required_text(observation, "source_record_id")
        observed = _timestamp(observation.get("observed_at"), "observation.observed_at")
        ingested = _timestamp(observation.get("available_at"), "observation.available_at")
        if not (window_start <= observed <= window_end and observed <= ingested <= available):
            raise ValueError("Feature observation violates window or availability cutoff")
        if observation_id in observation_ids:
            raise ValueError("Duplicate source observation in feature window")
        observation_ids.add(observation_id)
    _validate_evidence(
        record.get("label_evidence"),
        "label",
        record["label_source_record_id"],
        evidence_root,
        {
            key: record.get(key)
            for key in (
                "target_entity_id",
                "incident_id",
                "label",
                "fault_type_id",
                "fault_interval",
                "normal_exposure",
                "label_author_id",
                "prediction_time_unix_seconds",
                "review",
            )
        },
    )

    return {**record, "_observation_ids": observation_ids}


def validate_fault_collection(
    records: Sequence[Mapping[str, Any]],
    evidence_root: Path,
    target_classes: Sequence[str],
    fault_taxonomy: Sequence[Mapping[str, Any]],
    source_groups: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    if not records:
        raise ValueError("GNN1 fault-intake collection is empty")
    if (
        len(target_classes) != 27
        or any(not isinstance(value, str) or not value.strip() for value in target_classes)
        or len(set(target_classes)) != 27
    ):
        raise ValueError("The frozen GNN0 V8 target class list must contain 27 unique classes")
    if not source_groups:
        raise ValueError("A source group-to-split manifest is required")
    if not all(
        isinstance(group, Mapping)
        and isinstance(group_id, str)
        and group_id
        and isinstance(group.get("split"), str)
        and group["split"] in SPLITS
        and isinstance(group.get("application_family"), str)
        and group["application_family"].strip()
        and isinstance(group.get("deployment_id"), str)
        and group["deployment_id"].strip()
        for group_id, group in source_groups.items()
    ):
        raise ValueError("Source groups require Train/Validation, application, and deployment")
    if not {group["split"] for group in source_groups.values()} == SPLITS:
        raise ValueError("Source split manifest must contain Train and Validation groups")

    fault_type_ids = []
    for fault_type in fault_taxonomy:
        if not isinstance(fault_type, Mapping):
            raise ValueError("Each fault taxonomy entry must be an object")
        fault_type_id = _required_text(fault_type, "fault_type_id")
        _required_text(fault_type, "description")
        fault_type_ids.append(fault_type_id)
    if not fault_type_ids or len(fault_type_ids) != len(set(fault_type_ids)):
        raise ValueError("Fault taxonomy must contain unique fault_type_id values")

    validated = [
        validate_fault_record(
            record,
            evidence_root,
            set(target_classes),
            set(fault_type_ids),
            source_groups,
        )
        for record in records
    ]
    sample_ids = [record["sample_id"] for record in validated]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate GNN1 fault sample_id")

    entity_classes: dict[str, str] = {}
    group_sets: dict[str, set[str]] = {split: set() for split in SPLITS}
    application_sets: dict[str, set[str]] = {split: set() for split in SPLITS}
    deployment_sets: dict[str, set[str]] = {split: set() for split in SPLITS}
    identity_splits: dict[tuple[str, str], str] = {}
    observation_splits: dict[tuple[str, str], str] = {}
    decisions: dict[tuple[str, int | float], tuple[str, tuple[Any, ...], set[str | None]]] = {}
    for record in validated:
        previous_class = entity_classes.setdefault(
            record["target_entity_id"], record["target_entity_class"]
        )
        if previous_class != record["target_entity_class"]:
            raise ValueError("One exact target_entity_id maps to multiple entity classes")
        split = record["split"]
        for field in ("incident_id", "target_entity_id"):
            if identity_splits.setdefault((field, record[field]), split) != split:
                raise ValueError(f"Cross-split {field} overlap")
        for field in ("feature_window_evidence", "label_evidence"):
            evidence = record[field]
            identity = (
                field,
                evidence["sha256"].lower() + "#" + evidence["locator"].partition("#")[2],
            )
            if identity_splits.setdefault(identity, split) != split:
                raise ValueError(f"Cross-split {field} reuse")
        source_id = record["feature_window_evidence"]["source_id"]
        for observation_id in record["_observation_ids"]:
            if observation_splits.setdefault((source_id, observation_id), split) != split:
                raise ValueError("Cross-split source observation reuse")
        decision = (record["target_entity_id"], record["prediction_time_unix_seconds"])
        window = tuple(
            record[field]
            for field in (
                "incident_id",
                "group_id",
                "feature_window_id",
                "window_start_unix_seconds",
                "window_end_unix_seconds",
            )
        )
        label, original_window, types = decisions.setdefault(
            decision, (record["label"], window, set())
        )
        fault_type = record.get("fault_type_id")
        if label != record["label"] or original_window != window or fault_type in types:
            raise ValueError("Conflicting or duplicate supervision for an entity prediction")
        types.add(fault_type)
        group_sets[split].add(record["group_id"])
        application_sets[split].add(record["application_family"])
        deployment_sets[split].add(record["deployment_id"])

    by_cell: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in validated:
        category = f"fault:{record['fault_type_id']}" if record["label"] == "fault" else "normal"
        by_cell[(record["target_entity_class"], category, record["split"])].append(record)

    coverage = {}
    missing_cells = []
    categories = ["normal", *(f"fault:{fault_type_id}" for fault_type_id in fault_type_ids)]
    for entity_class in target_classes:
        class_coverage = {}
        for category in categories:
            split_counts = {}
            for split in ("train", "validation"):
                cell_records = by_cell.get((entity_class, category, split), [])
                split_counts[split] = {
                    "records": len(cell_records),
                    "groups": len({record["group_id"] for record in cell_records}),
                }
            missing_splits = [
                split for split, counts in split_counts.items() if counts["records"] == 0
            ]
            class_coverage[category] = split_counts
            if missing_splits:
                missing_cells.append(
                    {
                        "entity_class": entity_class,
                        "label_category": category,
                        "missing_splits": missing_splits,
                    }
                )
        coverage[entity_class] = class_coverage

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "STRUCTURALLY_VALIDATED_COVERAGE_REVIEW_REQUIRED",
        "training_authorized": False,
        "test_access": "none",
        "records_by_split": {
            split: sum(record["split"] == split for record in validated)
            for split in ("train", "validation")
        },
        "groups_by_split": {split: len(group_sets[split]) for split in ("train", "validation")},
        "application_families_by_split": {
            split: sorted(application_sets[split]) for split in ("train", "validation")
        },
        "deployments_by_split": {
            split: sorted(deployment_sets[split]) for split in ("train", "validation")
        },
        "train_validation_group_overlap": len(group_sets["train"] & group_sets["validation"]),
        "target_class_count": len(target_classes),
        "fault_type_count": len(fault_type_ids),
        "class_fault_coverage": coverage,
        "missing_class_label_splits": missing_cells,
        "training_gate_note": (
            "This validator checks structure, evidence hashes, and coverage only. "
            "Predeclared support thresholds and scientific review are still required."
        ),
    }
