from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from logrca.preprocessing.evidence import verify_local_evidence_file


SCHEMA_VERSION = "logrca-gnn3-action-outcomes-v1"
SPLIT_SCHEMA_VERSION = "logrca-gnn3-action-splits-v1"
SPLITS = {"train", "validation"}


def _required_text(record: Mapping[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _timestamp(value: Any, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite timestamp or measurement")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field} must be a finite timestamp or measurement")
    return value


def _validate_window(
    window: Any, name: str, evidence_root: Path
) -> tuple[int | float, int | float]:
    if not isinstance(window, Mapping):
        raise ValueError(f"{name} window is required")
    start = _timestamp(window.get("start"), f"{name}.start")
    end = _timestamp(window.get("end"), f"{name}.end")
    if start > end:
        raise ValueError(f"{name} window is inverted")
    event_id = _required_text(window, "source_event_id")
    evidence_ref = window.get("evidence_ref")
    if not isinstance(evidence_ref, Mapping):
        raise ValueError(f"{name} evidence reference is required")
    if evidence_ref.get("source_record_id") != event_id:
        raise ValueError(f"{name} evidence must identify its exact source event")
    verify_local_evidence_file(evidence_root, evidence_ref)
    return start, end


def validate_action_outcome(
    record: Mapping[str, Any], evidence_root: Path
) -> dict[str, Any]:
    """Validate one executed-action record without assigning a success label."""
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported GNN3 action-outcome schema version")
    if "outcome_label" in record or "success_label" in record:
        raise ValueError("Outcome labels require a separately defined adjudication protocol")
    for field in (
        "sample_id",
        "incident_id",
        "target_entity_id",
        "application_family",
        "deployment_id",
        "group_id",
        "action_id",
        "action_type",
        "actor_id",
        "action_event_id",
    ):
        _required_text(record, field)
    if record.get("split") not in SPLITS:
        raise ValueError("Only source-preserved Train/Validation records are allowed")
    if record.get("execution_status") != "executed":
        raise ValueError("Outcome supervision requires an evidenced executed action")
    if record.get("actor_type") not in {"human", "automation"}:
        raise ValueError("actor_type must be source-verified human or automation")

    action_time = _timestamp(record.get("action_time"), "action_time")
    action_evidence = record.get("action_evidence")
    if not isinstance(action_evidence, Mapping):
        raise ValueError("Action execution evidence is required")
    if action_evidence.get("source_record_id") != record["action_event_id"]:
        raise ValueError("Action evidence must identify the exact execution event")
    verify_local_evidence_file(evidence_root, action_evidence)

    pre_start, pre_end = _validate_window(
        record.get("pre_window"), "pre_action", evidence_root
    )
    post_start, post_end = _validate_window(
        record.get("post_window"), "post_action", evidence_root
    )
    if not pre_start <= pre_end < action_time < post_start <= post_end:
        raise ValueError("Pre/post measurement windows must bracket action execution")

    metrics = record.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("At least one measured before/after metric is required")
    metric_ids = set()
    for metric in metrics:
        if not isinstance(metric, Mapping):
            raise ValueError("Each metric must be an object")
        metric_id = _required_text(metric, "metric_id")
        _required_text(metric, "unit")
        if metric_id in metric_ids:
            raise ValueError(f"Duplicate outcome metric: {metric_id}")
        metric_ids.add(metric_id)
        _timestamp(metric.get("before"), f"{metric_id}.before")
        _timestamp(metric.get("after"), f"{metric_id}.after")

    review = record.get("review")
    if not isinstance(review, Mapping) or review.get("status") != "independently_reviewed":
        raise ValueError("An independent evidence review is required")
    reviewer_id = _required_text(review, "reviewer_id")
    if reviewer_id == record["actor_id"]:
        raise ValueError("Evidence reviewer must be independent from the action executor")
    reviewed_at = _timestamp(review.get("reviewed_at"), "review.reviewed_at")
    if reviewed_at < post_end:
        raise ValueError("Evidence review must occur after the post-action window")

    return dict(record)


def validate_action_outcome_collection(
    records: Sequence[Mapping[str, Any]],
    evidence_root: Path,
    source_split_by_group: Mapping[str, str],
) -> dict[str, Any]:
    if not records:
        raise ValueError("Action-outcome collection is empty")
    if not source_split_by_group:
        raise ValueError("A source group-to-split manifest is required")
    if any(
        not isinstance(split, str) or split not in SPLITS
        for split in source_split_by_group.values()
    ):
        raise ValueError("Source split manifest may contain only Train/Validation groups")
    validated = [
        validate_action_outcome(record, evidence_root) for record in records
    ]
    sample_ids = [record["sample_id"] for record in validated]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Duplicate action-outcome sample ID")
    action_event_ids = [record["action_event_id"] for record in validated]
    if len(set(action_event_ids)) != len(action_event_ids):
        raise ValueError("Duplicate action execution event ID")

    group_split = {}
    split_records = Counter()
    split_groups: dict[str, set[str]] = {split: set() for split in SPLITS}
    split_applications: dict[str, set[str]] = {split: set() for split in SPLITS}
    for record in validated:
        split = record["split"]
        group_id = record["group_id"]
        if source_split_by_group.get(group_id) != split:
            raise ValueError(f"Record split disagrees with source manifest: {group_id}")
        previous = group_split.setdefault(group_id, split)
        if previous != split:
            raise ValueError(f"Source group crosses Train/Validation: {group_id}")
        split_records[split] += 1
        split_groups[split].add(group_id)
        split_applications[split].add(record["application_family"])
    if not all(split_records[split] for split in SPLITS):
        raise ValueError("Both Train and Validation need verified action outcomes")

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "STRUCTURALLY_VALIDATED_NOT_CAUSAL",
        "test_access": "none",
        "source_split_manifest_match": True,
        "records_by_split": dict(sorted(split_records.items())),
        "groups_by_split": {
            split: len(split_groups[split]) for split in sorted(SPLITS)
        },
        "application_families_by_split": {
            split: sorted(split_applications[split]) for split in sorted(SPLITS)
        },
        "train_validation_group_overlap": len(
            split_groups["train"] & split_groups["validation"]
        ),
        "outcome_semantics": (
            "raw before/after measurements only; no action-success or causal label assigned"
        ),
    }
