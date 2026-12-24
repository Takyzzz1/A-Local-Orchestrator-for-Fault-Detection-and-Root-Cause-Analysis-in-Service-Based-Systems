"""Build a Train/Validation-only, provenance-preserving GNN1/GNN2 cohort."""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DOWNSTREAM = ROOT / "data" / "processed" / "downstream-research-v1"
GOOGLE = ROOT / "data" / "processed" / "google-clusterdata-2011-2-host-tasks-v2"
INCIDENTS = ROOT / "data" / "processed" / "unified-v3" / "incidents.parquet"
OUT = ROOT / "data" / "processed" / "gnn12-full-cohort-v1"

EVENT_LABELS = ("SUBMIT", "SCHEDULE", "FINISH", "KILL", "FAIL", "EVICT")
NUMERIC_FIELDS = ("scheduling_class", "priority", "cpu_request_cores", "memory_request", "disk_request")
HISTORY_LENGTH = 3
FEATURE_WIDTH = len(EVENT_LABELS) + 2 * len(NUMERIC_FIELDS) + 2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_rows(path: Path, records: list[dict]) -> None:
    if not records:
        raise ValueError(f"Refusing to write an empty required table: {path.name}")
    pq.write_table(pa.Table.from_pylist(records), path, compression="zstd")


def read_split_rows(path: Path) -> list[dict]:
    records = pq.read_table(
        path, filters=[("split", "in", ["train", "validation"])]
    ).to_pylist()
    if any(row["split"] not in {"train", "validation"} for row in records):
        raise ValueError(f"Non-development split returned from filtered source: {path}")
    return records


def _feature(event: dict, target_time: int, valid: bool) -> list[float]:
    label = event["label"]
    if label not in EVENT_LABELS:
        raise ValueError(f"Unsupported historical event label: {label}")
    values = dict(event["values"] or [])
    one_hot = [float(label == name) for name in EVENT_LABELS]
    numeric = []
    present = []
    for field in NUMERIC_FIELDS:
        value = values.get(field)
        okay = value is not None and math.isfinite(float(value))
        numeric.append(math.copysign(math.log1p(abs(float(value))), float(value)) if okay else 0.0)
        present.append(float(okay))
    seconds_to_cutoff = max(0, target_time - event["timestamp"])
    return one_hot + numeric + present + [math.log1p(seconds_to_cutoff), float(valid)]


def make_lifecycle_examples(events_by_task: dict[str, list[dict]], split_by_task: dict[str, dict]):
    examples = []
    excluded = []
    seen_ids = set()

    def provenance_valid(event: dict) -> bool:
        provenance = event.get("provenance") or {}
        return (
            bool(event.get("source_record_id"))
            and provenance.get("source_record_id") == event.get("source_record_id")
            and bool(provenance.get("source_id"))
            and bool(provenance.get("source_uri"))
            and bool(provenance.get("artifact_sha256"))
            and bool(provenance.get("locator"))
        )

    for task_id, events in events_by_task.items():
        events.sort(key=lambda row: (
            row["timestamp"] is None,
            row["timestamp"] if row["timestamp"] is not None else 0,
            row["source_record_id"] or "",
        ))
        for event in events:
            if event["timestamp"] is None:
                excluded.append({
                    "task_entity_id": task_id,
                    "event_id": event["source_record_id"],
                    "timestamp_unix_seconds": None,
                    "split": split_by_task.get(task_id, {}).get("split"),
                    "group_id": split_by_task.get(task_id, {}).get("group_id"),
                    "event_label": event["label"],
                    "reason": "missing_source_timestamp",
                    "source_provenance": event["provenance"],
                })
        events = [row for row in events if row["timestamp"] is not None]
        timestamps = [row["timestamp"] for row in events]
        for index, target in enumerate(events):
            event_id = target["source_record_id"]
            if event_id and event_id in seen_ids:
                raise ValueError(f"Duplicate source event ID: {event_id}")
            if event_id:
                seen_ids.add(event_id)
            split_row = split_by_task.get(task_id)
            reason = None
            if split_row is None:
                reason = "missing_split_lineage"
            elif not event_id:
                reason = "missing_source_event_id"
            elif not provenance_valid(target):
                reason = "missing_or_inconsistent_source_provenance"
            elif target["label"] not in EVENT_LABELS:
                reason = "unsupported_source_event_label"
            else:
                prior_end = bisect_left(timestamps, target["timestamp"], 0, index)
                prior = events[max(0, prior_end - HISTORY_LENGTH):prior_end]
                if not prior:
                    reason = "no_strictly_prior_event"
                elif any(not provenance_valid(row) or row["label"] not in EVENT_LABELS for row in prior):
                    reason = "invalid_prior_feature_provenance_or_label"

            if reason:
                excluded.append({
                    "task_entity_id": task_id,
                    "event_id": event_id,
                    "timestamp_unix_seconds": target["timestamp"],
                    "split": split_row["split"] if split_row else None,
                    "group_id": split_row["group_id"] if split_row else None,
                    "event_label": target["label"],
                    "reason": reason,
                    "source_provenance": target["provenance"],
                })
                continue

            history = [_feature(row, target["timestamp"], True) for row in prior]
            padding = [[0.0] * FEATURE_WIDTH for _ in range(HISTORY_LENGTH - len(history))]
            features = padding + history
            provenance = target["provenance"]
            examples.append({
                "event_id": event_id,
                "task_entity_id": task_id,
                "event_timestamp_unix_seconds": target["timestamp"],
                "event_label": target["label"],
                "split": split_row["split"],
                "group_id": split_row["group_id"],
                "history_features": features,
                "history_event_ids": [row["source_record_id"] for row in prior],
                "history_timestamps_unix_seconds": [row["timestamp"] for row in prior],
                "history_provenance": [row["provenance"] for row in prior],
                "source_provenance": provenance,
            })
    return examples, excluded


def _assert_train_validation_groups(records: list[dict], description: str) -> None:
    train = {r["group_id"] for r in records if r["split"] == "train"}
    validation = {r["group_id"] for r in records if r["split"] == "validation"}
    if not train or not validation or train & validation:
        raise ValueError(f"{description} has empty or overlapping Train/Validation groups")


def _event_coverage(examples: list[dict]) -> dict:
    result = {}
    for split in ("train", "validation"):
        rows = [r for r in examples if r["split"] == split]
        result[split] = {
            "examples": len(rows),
            "unique_event_ids": len({r["event_id"] for r in rows}),
            "unique_tasks": len({r["task_entity_id"] for r in rows}),
            "independent_groups": len({r["group_id"] for r in rows}),
            "numeric_feature_backed_examples": sum(
                any(any(step[11:16]) for step in r["history_features"]) for r in rows
            ),
            "event_and_time_only_examples": sum(
                not any(any(step[11:16]) for step in r["history_features"]) for r in rows
            ),
            "by_label": {
                label: {
                    "events": sum(r["event_label"] == label for r in rows),
                    "tasks": len({r["task_entity_id"] for r in rows if r["event_label"] == label}),
                    "groups": len({r["group_id"] for r in rows if r["event_label"] == label}),
                }
                for label in EVENT_LABELS
            },
        }
    return result


def _phase_coverage(windows: list[dict], phases: list[dict], group_by_incident: dict, class_by_entity: dict) -> dict:
    labels = {
        (row["incident_id"], row["entity_id"], row["start_unix_seconds"]): row["phase"]
        for row in phases
    }
    result = {}
    for split in ("train", "validation"):
        for phase in ("pre_injection", "post_injection"):
            selected = [
                row for row in windows
                if row["split"] == split
                and labels[(row["incident_id"], row["entity_id"], row["start_unix_seconds"])] == phase
            ]
            key = f"{split}:{phase}"
            result[key] = {
                "windows": len(selected),
                "entities": len({row["entity_id"] for row in selected}),
                "incidents": len({row["incident_id"] for row in selected}),
                "independent_groups": len({group_by_incident[row["incident_id"]] for row in selected}),
                "feature_backed_windows": sum(any(row["observed_counts"] or []) for row in selected),
                "feature_missing_windows": sum(not any(row["observed_counts"] or []) for row in selected),
                "by_entity_class": dict(Counter(class_by_entity[row["entity_id"]] for row in selected)),
            }
    return result


def build_dataset(output: Path = OUT, root: Path = ROOT) -> dict:
    output = Path(output)
    root = Path(root)
    downstream = root / "data" / "processed" / "downstream-research-v1"
    google = root / "data" / "processed" / "google-clusterdata-2011-2-host-tasks-v2"
    incident_path = root / "data" / "processed" / "unified-v3" / "incidents.parquet"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite immutable dataset: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        stage = Path(temp)

        candidates = read_split_rows(downstream / "gnn2-candidates.parquet")
        incident_ids = {row["incident_id"] for row in candidates}
        candidate_entities = {row["entity_id"] for row in candidates}
        windows = read_split_rows(downstream / "gnn1-temporal-windows.parquet")
        if any(row["incident_id"] not in incident_ids for row in windows):
            raise ValueError("GNN1 windows include an incident outside the Train/Validation candidate cohort")
        phases = pq.read_table(
            downstream / "gnn1-phase-targets.parquet",
            filters=[("incident_id", "in", list(incident_ids))],
        ).to_pylist()
        weak_targets = pq.read_table(
            downstream / "gnn2-weak-targets.parquet",
            filters=[("incident_id", "in", list(incident_ids))],
        ).to_pylist()

        source_incidents = pq.read_table(
            incident_path,
            filters=[("incident_id", "in", list(incident_ids))],
            columns=["incident_id", "collection_group_id", "application_family", "deployment_id", "source_case_id"],
        ).to_pylist()
        source_by_incident = {row["incident_id"]: row for row in source_incidents}
        if set(source_by_incident) != incident_ids:
            raise ValueError("Exact source incident lineage is missing for one or more candidates")
        incident_groups = []
        for incident_id, source in source_by_incident.items():
            candidate_split = {r["split"] for r in candidates if r["incident_id"] == incident_id}
            if len(candidate_split) != 1:
                raise ValueError(f"Incident has inconsistent split: {incident_id}")
            incident_groups.append({
                "incident_id": incident_id,
                "split": candidate_split.pop(),
                "group_id": source["collection_group_id"],
                "application_family": source["application_family"],
                "deployment_id": source["deployment_id"],
                "source_case_id": source["source_case_id"],
            })
        if any(row["entity_id"] not in candidate_entities for row in phases):
            raise ValueError("Phase target has no exact candidate entity in the qualified cohort")
        group_by_incident = {row["incident_id"]: row["group_id"] for row in incident_groups}
        split_by_incident = {row["incident_id"]: row["split"] for row in incident_groups}
        for row in candidates:
            if row["split"] != split_by_incident[row["incident_id"]]:
                raise ValueError(f"Candidate split disagrees with source incident: {row['incident_id']}")
        for row in windows:
            if row["split"] != split_by_incident[row["incident_id"]]:
                raise ValueError(f"Window split disagrees with source incident: {row['incident_id']}")
        for row in weak_targets:
            matching = [candidate for candidate in candidates
                        if candidate["incident_id"] == row["incident_id"]
                        and candidate["entity_id"] == row["entity_id"]]
            if len(matching) != 1:
                raise ValueError(f"Weak target does not map to exactly one candidate: {row['incident_id']}")
        _assert_train_validation_groups(incident_groups, "RE1 incident cohort")

        entity_labels = pq.read_table(
            root / "data" / "processed" / "unified-v3" / "labels.parquet",
            filters=[("target_entity_id", "in", list(candidate_entities)), ("target_type", "=", "entity_type")],
            columns=["label_id", "target_entity_id", "target_type", "value", "verification_status",
                     "evidence_ids", "provenance"],
        ).to_pylist()
        if {row["target_entity_id"] for row in entity_labels} != candidate_entities:
            raise ValueError("Exact source entity-class label is missing for one or more candidates")
        entity_label_by_id = {row["target_entity_id"]: row for row in entity_labels}
        if len(entity_label_by_id) != len(entity_labels):
            raise ValueError("Duplicate entity-class labels in exact candidate identity map")
        class_by_entity = {entity_id: row["value"] for entity_id, row in entity_label_by_id.items()}
        split_by_entity = {}
        groups_by_entity = defaultdict(set)
        for candidate in candidates:
            if candidate["entity_id"] in split_by_entity and split_by_entity[candidate["entity_id"]] != candidate["split"]:
                raise ValueError(f"Candidate entity crosses Train/Validation: {candidate['entity_id']}")
            split_by_entity[candidate["entity_id"]] = candidate["split"]
            groups_by_entity[candidate["entity_id"]].add(group_by_incident[candidate["incident_id"]])
        entity_class_rows = []
        for entity_id, label in entity_label_by_id.items():
            groups = groups_by_entity[entity_id]
            if len(groups) != 1:
                raise ValueError(f"Candidate entity has ambiguous group lineage: {entity_id}")
            entity_class_rows.append({
                "entity_id": entity_id,
                "entity_class": label["value"],
                "label_id": label["label_id"],
                "label_provenance": label["verification_status"],
                "evidence_ids": label["evidence_ids"],
                "source_provenance": label["provenance"],
                "split": split_by_entity[entity_id],
                "group_id": next(iter(groups)),
            })

        windows_by_entity = defaultdict(list)
        for window in windows:
            windows_by_entity[window["entity_id"]].append(window)
        candidate_feature_rows = []
        for candidate in candidates:
            eligible = [
                window for window in windows_by_entity[candidate["entity_id"]]
                if window["end_unix_seconds"] <= candidate["cutoff_unix_seconds"]
            ]
            latest = max(eligible, key=lambda row: row["end_unix_seconds"]) if eligible else None
            candidate_feature_rows.append({
                "incident_id": candidate["incident_id"],
                "entity_id": candidate["entity_id"],
                "split": candidate["split"],
                "group_id": group_by_incident[candidate["incident_id"]],
                "entity_class": class_by_entity[candidate["entity_id"]],
                "cutoff_unix_seconds": candidate["cutoff_unix_seconds"],
                "latest_feature_window_end_unix_seconds": latest["end_unix_seconds"] if latest else None,
                "feature_supported": bool(latest and any(latest["observed_counts"] or [])),
            })

        # Preserve the complete eligible downstream cohort without using the 10% pilot.
        write_rows(stage / "gnn1-temporal-windows.parquet", windows)
        write_rows(stage / "gnn1-phase-targets.parquet", phases)
        write_rows(stage / "gnn2-candidates.parquet", candidates)
        write_rows(stage / "gnn2-weak-targets.parquet", weak_targets)
        write_rows(stage / "incident-groups.parquet", incident_groups)
        write_rows(stage / "entity-class-labels.parquet", entity_class_rows)
        write_rows(stage / "gnn2-candidate-feature-support.parquet", candidate_feature_rows)

        split_rows = read_split_rows(google / "splits.parquet")
        split_by_task = {row["capture_id"]: row for row in split_rows}
        if len(split_by_task) != len(split_rows):
            raise ValueError("Google source split has duplicate entity IDs")
        labels = pq.read_table(
            google / "labels.parquet",
            filters=[("target_entity_id", "in", list(split_by_task))],
            columns=["target_type", "target_entity_id", "value"],
        ).to_pylist()
        task_ids = {
            row["target_entity_id"] for row in labels
            if row["target_type"] == "entity_type" and row["value"] == "Task"
        }
        task_split = {task: split_by_task[task] for task in task_ids}
        observations = pq.read_table(
            google / "observations.parquet",
            filters=[("entity_id", "in", list(task_ids))],
            columns=["entity_id", "timestamp_unix_seconds", "values", "payload", "provenance"],
        ).to_pylist()
        events_by_task: dict[str, list[dict]] = defaultdict(list)
        all_event_ids = set()
        source_hashes = set()
        source_event_counts = Counter()
        for row in observations:
            provenance = row["provenance"] or {}
            source_id = provenance.get("source_record_id")
            source_hash = provenance.get("artifact_sha256")
            payload = json.loads(row["payload"]) if row["payload"] else {}
            event = {
                "timestamp": row["timestamp_unix_seconds"],
                "source_record_id": source_id,
                "label": payload.get("event_name"),
                "values": row["values"],
                "provenance": {
                    key: provenance.get(key)
                    for key in ("source_id", "source_uri", "source_revision", "artifact_sha256", "locator", "source_record_id")
                },
            }
            if source_id:
                if source_id in all_event_ids:
                    raise ValueError(f"Duplicate Google source event ID: {source_id}")
                all_event_ids.add(source_id)
            if source_hash:
                source_hashes.add(source_hash)
            source_event_counts[split_by_task[row["entity_id"]]["split"]] += 1
            events_by_task[row["entity_id"]].append(event)

        lifecycle, exclusions = make_lifecycle_examples(events_by_task, task_split)
        if not lifecycle:
            raise ValueError("No lifecycle samples qualified with strict historical context")
        _assert_train_validation_groups(lifecycle, "Google lifecycle task")
        if len({r["event_id"] for r in lifecycle}) != len(lifecycle):
            raise ValueError("Lifecycle dataset contains duplicate event IDs")
        write_rows(stage / "lifecycle-events.parquet", lifecycle)
        if exclusions:
            write_rows(stage / "lifecycle-event-exclusions.parquet", exclusions)

        target_map = {(row["incident_id"], row["entity_id"]) for row in weak_targets}
        candidate_map = {(row["incident_id"], row["entity_id"]) for row in candidates}
        if len(weak_targets) != len(incident_ids) or not target_map <= candidate_map:
            raise ValueError("Weak target coverage is incomplete or targets are not exact candidates")
        if any(row["verification_status"] != "unverified" for row in weak_targets):
            raise ValueError("Unexpected verified-label status in the weak target source")

        files = sorted(path for path in stage.iterdir() if path.is_file())
        manifest = {
            "dataset": "gnn12-full-cohort-v1",
            "created_from": "full existing Train/Validation cohorts; no pilot subsampling",
            "split_policy": "preserve source group splits; no random event/window split",
            "test_access": "none; source tables were filtered to Train/Validation before row materialization",
            "legacy_model_state_used": False,
            "gnn1_phase": {
                "status": "WEAK-DEVELOPMENT-ONLY",
                "label_semantics": "recorded pre/post injection phase; not ground-truth fault detection",
                "windows": len(windows),
                "phase_targets": len(phases),
                "incidents": len(incident_ids),
                "coverage_by_split_and_phase": _phase_coverage(
                    windows, phases, group_by_incident, class_by_entity
                ),
                "groups_by_split": {
                    split: len({r["group_id"] for r in incident_groups if r["split"] == split})
                    for split in ("train", "validation")
                },
                "applications_by_split": {
                    split: len({r["application_family"] for r in incident_groups if r["split"] == split})
                    for split in ("train", "validation")
                },
                "deployments_by_split": {
                    split: len({r["deployment_id"] for r in incident_groups if r["split"] == split})
                    for split in ("train", "validation")
                },
                "entity_class_provenance": dict(Counter(row["verification_status"] for row in entity_labels)),
            },
            "gnn1_lifecycle_event": {
                "status": "OFFICIAL_RESEARCH",
                "task": "predict source lifecycle event type from strictly earlier events of the same Task",
                "labels": list(EVENT_LABELS),
                "history_length": HISTORY_LENGTH,
                "feature_width": FEATURE_WIDTH,
                "target_event_fields_excluded_from_features": ["event_id", "event_timestamp_unix_seconds", "event_label", "source_provenance"],
                "input_identity_fields_excluded": ["task_entity_id", "group_id", "source_record_id", "source_uri", "source_revision"],
                "source_observations": len(observations),
                "source_event_ids": len(all_event_ids),
                "source_observation_counts_by_split": dict(source_event_counts),
                "qualified_coverage": _event_coverage(lifecycle),
                "excluded": {
                    "events": len(exclusions),
                    "by_reason": dict(Counter(row["reason"] for row in exclusions)),
                    "by_split_and_reason": {
                        split: dict(Counter(row["reason"] for row in exclusions if row["split"] == split))
                        for split in ("train", "validation")
                    },
                },
                "source_artifact_sha256": sorted(source_hashes),
            },
            "gnn2": {
                "status": "BLOCKED",
                "reason": "all 105 targets are unverified weak labels; remaining candidates have no adjudicated negative labels; no eligible evidence-backed entity graph is available",
                "incidents": len(incident_ids),
                "candidates": len(candidates),
                "weak_targets": len(weak_targets),
                "target_candidate_coverage": len(target_map & candidate_map),
                "label_provenance": dict(Counter(row["verification_status"] for row in weak_targets)),
                "candidate_coverage_by_split_and_class": {
                    split: dict(Counter(row["entity_class"] for row in candidate_feature_rows if row["split"] == split))
                    for split in ("train", "validation")
                },
                "candidate_feature_support_by_split": {
                    split: {
                        "candidates": sum(row["split"] == split for row in candidate_feature_rows),
                        "feature_backed": sum(row["split"] == split and row["feature_supported"] for row in candidate_feature_rows),
                        "missing_feature": sum(row["split"] == split and not row["feature_supported"] for row in candidate_feature_rows),
                    }
                    for split in ("train", "validation")
                },
                "class_label_provenance": dict(Counter(row["verification_status"] for row in entity_labels)),
                "groups_by_split": {
                    split: len({r["group_id"] for r in incident_groups if r["split"] == split})
                    for split in ("train", "validation")
                },
                "candidate_graph": "not constructed; no direct, endpoint- and time-valid relation evidence is available",
            },
            "group_isolation": {
                "gnn1_re1_train_validation_overlap": 0,
                "gnn1_lifecycle_train_validation_overlap": 0,
                "re1_incidents_by_split": dict(Counter(row["split"] for row in incident_groups)),
                "re1_groups_by_split": {
                    split: len({r["group_id"] for r in incident_groups if r["split"] == split})
                    for split in ("train", "validation")
                },
                "applications_by_split": {
                    split: len({r["application_family"] for r in incident_groups if r["split"] == split})
                    for split in ("train", "validation")
                },
                "deployments_by_split": {
                    split: len({r["deployment_id"] for r in incident_groups if r["split"] == split})
                    for split in ("train", "validation")
                },
            },
            "source_downstream_checksums": {
                name: sha256(downstream / f"{name}.parquet")
                for name in ("gnn1-temporal-windows", "gnn1-phase-targets", "gnn2-candidates", "gnn2-weak-targets")
            },
            "derived_file_checksums": {path.name: sha256(path) for path in files},
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(stage, output)
        return manifest


if __name__ == "__main__":
    print(json.dumps(build_dataset(), ensure_ascii=False, indent=2))
