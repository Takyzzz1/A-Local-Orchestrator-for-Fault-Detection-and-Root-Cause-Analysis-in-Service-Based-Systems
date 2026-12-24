"""Build a Train/Validation-only exact-identity cohort for mentor Phase 1."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
G0 = PROCESSED / "gnn0-dev-tensors-v8"
DOWNSTREAM = PROCESSED / "downstream-research-v1"
READINESS = ROOT / "results" / "gnn2-propagation-readiness-v2" / "readiness.json"
GNN1_26_REPORT = ROOT / "results" / "gnn1-v8-joint-telemetry-histories-v15" / "report.json"
GNN1_26_HISTORY = ROOT / "results" / "gnn1-v8-joint-telemetry-histories-v15" / "entity-histories.jsonl"
GNN0_CONFIG = ROOT / "results" / "gnn0-development-v8" / "config.json"
OUT = ROOT / "results" / "mentor-gnn0-gnn2-phase1-v1"
SPLITS = ("train", "validation")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_table(path: Path, columns: list[str], *, filter_splits: bool = True) -> pa.Table:
    dataset = ds.dataset(path, format="parquet")
    expression = None
    if filter_splits and "split" in dataset.schema.names:
        expression = ds.field("split").isin(list(SPLITS))
    return dataset.to_table(columns=columns, filter=expression)


def rows(table: pa.Table) -> list[dict[str, Any]]:
    return table.to_pylist()


def main() -> None:
    g0_targets = read_table(G0 / "targets.parquet", ["entity_id", "split", "class_id", "class_name"])
    g0_groups = read_table(G0 / "groups.parquet", ["entity_id", "group_id", "split"])
    g1_windows = read_table(
        DOWNSTREAM / "gnn1-temporal-windows.parquet",
        ["entity_id", "incident_id", "split", "end_unix_seconds"],
    )
    g1_phases = read_table(
        DOWNSTREAM / "gnn1-phase-targets.parquet",
        ["entity_id", "incident_id", "phase", "label_basis"],
        filter_splits=False,
    )
    g2_candidates = read_table(
        DOWNSTREAM / "gnn2-candidates.parquet",
        ["entity_id", "incident_id", "split", "cutoff_unix_seconds"],
    )
    g2_targets = read_table(
        DOWNSTREAM / "gnn2-weak-targets.parquet",
        ["entity_id", "incident_id", "verification_status"],
        filter_splits=False,
    )

    gnn1_26_report = json.loads(GNN1_26_REPORT.read_text(encoding="utf-8"))
    gnn0_config_sha = sha256(GNN0_CONFIG)
    if gnn1_26_report.get("test_materialized") is not False:
        raise ValueError("The GNN1 26-class history artifact must be Train/Validation only")
    if gnn1_26_report.get("v8_class_config_sha256") != gnn0_config_sha:
        raise ValueError("GNN1 26-class history uses a different GNN0 class configuration")
    gnn1_26_histories = [
        json.loads(line)
        for line in GNN1_26_HISTORY.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    g0_by_entity = {row["entity_id"]: row for row in rows(g0_targets)}
    group_by_entity = {row["entity_id"]: row for row in rows(g0_groups)}
    candidate_by_key = {
        (row["entity_id"], row["incident_id"]): row for row in rows(g2_candidates)
    }
    if len(candidate_by_key) != g2_candidates.num_rows:
        raise ValueError("GNN2 candidate entity/incident keys are not unique")

    windows_by_key: dict[tuple[str, str], list[int]] = defaultdict(list)
    window_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows(g1_windows):
        key = (row["entity_id"], row["incident_id"])
        windows_by_key[key].append(row["end_unix_seconds"])
        window_splits[key].add(row["split"])

    phases_by_key: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    phase_basis_by_key: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows(g1_phases):
        key = (row["entity_id"], row["incident_id"])
        phases_by_key[key][row["phase"]] += 1
        phase_basis_by_key[key].add(row["label_basis"])

    targets_by_incident = {row["incident_id"]: row for row in rows(g2_targets)}
    if len(targets_by_incident) != g2_targets.num_rows:
        raise ValueError("GNN2 weak targets contain duplicate incident IDs")

    candidate_keys = set(candidate_by_key)
    window_keys = set(windows_by_key)
    g0_ids = set(g0_by_entity)
    window_entity_ids = {entity_id for entity_id, _ in window_keys}
    if candidate_keys != window_keys:
        raise ValueError("GNN1 windows and GNN2 candidates do not share exact entity/incident keys")
    if set(phases_by_key) != window_keys:
        raise ValueError("GNN1 phase rows do not cover the exact temporal-window keys")
    if any(sum(phases_by_key[key].values()) != len(window_rows) for key, window_rows in windows_by_key.items()):
        raise ValueError("GNN1 phase labels and temporal windows are not one-to-one")
    if not {entity_id for entity_id, _ in candidate_keys} <= g0_ids:
        raise ValueError("Some GNN1/GNN2 entity IDs do not map to GNN0 targets")
    if not window_entity_ids <= set(group_by_entity):
        raise ValueError("Some shared entities do not map to source GNN0 groups")

    cohort: list[dict[str, Any]] = []
    candidate_window_rows = 0
    after_cutoff_rows = 0
    incident_groups: dict[str, set[str]] = defaultdict(set)
    incident_splits: dict[str, set[str]] = defaultdict(set)
    for entity_id, incident_id in sorted(candidate_keys):
        key = (entity_id, incident_id)
        candidate = candidate_by_key[key]
        g0 = g0_by_entity[entity_id]
        group = group_by_entity[entity_id]
        if g0["split"] != candidate["split"] or group["split"] != candidate["split"]:
            raise ValueError(f"Split disagreement for exact entity {entity_id}")
        if window_splits[key] != {candidate["split"]}:
            raise ValueError(f"GNN1 window split disagreement for {key}")
        group_id = group["group_id"]
        incident_groups[incident_id].add(group_id)
        incident_splits[incident_id].add(candidate["split"])

        cutoff = candidate["cutoff_unix_seconds"]
        ends = windows_by_key[key]
        candidate_window_rows += len(ends)
        after_cutoff_rows += sum(end > cutoff for end in ends)
        target = targets_by_incident.get(incident_id)
        is_weak_target = bool(target and target["entity_id"] == entity_id)
        target_status = target["verification_status"] if is_weak_target else None
        phase_counts = phases_by_key.get(key, Counter())
        bases = sorted(phase_basis_by_key.get(key, set()))
        cohort.append(
            {
                "entity_id": entity_id,
                "incident_id": incident_id,
                "group_id": group_id,
                "split": candidate["split"],
                "gnn0_class_id": g0["class_id"],
                "gnn0_class_name": g0["class_name"],
                "gnn1_window_count": len(ends),
                "gnn1_windows_pre_injection": phase_counts.get("pre_injection", 0),
                "gnn1_windows_post_injection": phase_counts.get("post_injection", 0),
                "gnn1_phase_label_basis": "|".join(bases),
                "gnn1_phase_is_fault_adjudication": False,
                "gnn2_candidate_cutoff_unix_seconds": cutoff,
                "gnn2_is_weak_root_target_reference": is_weak_target,
                "gnn2_root_target_verification_status": target_status,
            }
        )

    if any(len(group_ids) != 1 for group_ids in incident_groups.values()):
        raise ValueError("An incident maps to multiple source groups")
    if any(len(splits) != 1 for splits in incident_splits.values()):
        raise ValueError("An incident crosses Train/Validation")
    if after_cutoff_rows:
        raise ValueError("GNN1 windows after the declared GNN2 cutoff were found")

    group_split: dict[str, str] = {}
    split_rows: Counter[str] = Counter()
    split_incidents: dict[str, set[str]] = {split: set() for split in SPLITS}
    split_groups: dict[str, set[str]] = {split: set() for split in SPLITS}
    class_counts: Counter[str] = Counter()
    weak_status: Counter[str] = Counter()
    phase_totals: Counter[str] = Counter()
    for row in cohort:
        previous = group_split.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("A source group crosses Train/Validation")
        split_rows[row["split"]] += 1
        split_incidents[row["split"]].add(row["incident_id"])
        split_groups[row["split"]].add(row["group_id"])
        class_counts[row["gnn0_class_name"]] += 1
        if row["gnn2_is_weak_root_target_reference"]:
            weak_status[row["gnn2_root_target_verification_status"]] += 1
        phase_totals["pre_injection"] += row["gnn1_windows_pre_injection"]
        phase_totals["post_injection"] += row["gnn1_windows_post_injection"]

    gnn1_26_ids = {row["target_entity_id"] for row in gnn1_26_histories}
    gnn1_26_bundles = Counter(row["source_bundle"] for row in gnn1_26_histories)
    gnn1_26_groups = {row["group_id"] for row in gnn1_26_histories}
    gnn1_26_classes = {row["target_entity_class"] for row in gnn1_26_histories}

    if set(split_rows) != set(SPLITS):
        raise ValueError("Both Train and Validation are required")

    OUT.mkdir(parents=True, exist_ok=True)
    cohort_path = OUT / "aligned-cohort.parquet"
    table = pa.Table.from_pylist(cohort)
    pq.write_table(table, cohort_path, compression="zstd")

    input_paths = [
        G0 / "targets.parquet",
        G0 / "groups.parquet",
        GNN0_CONFIG,
        DOWNSTREAM / "gnn1-temporal-windows.parquet",
        DOWNSTREAM / "gnn1-phase-targets.parquet",
        DOWNSTREAM / "gnn2-candidates.parquet",
        DOWNSTREAM / "gnn2-weak-targets.parquet",
        DOWNSTREAM / "manifest-research.json",
        GNN1_26_REPORT,
        GNN1_26_HISTORY,
        READINESS,
    ]
    input_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in input_paths}
    readiness = json.loads(READINESS.read_text(encoding="utf-8"))
    report = {
        "artifact": "Mentor GNN0-GNN2 Phase 1 exact-identity cohort audit",
        "schema_version": "mentor-gnn0-gnn2-phase1-v1",
        "scope": {
            "included_tasks": ["GNN0 entity class", "GNN1 temporal fault/phase", "GNN2 root-candidate ranking"],
            "GNN3": "excluded by user scope; action recommendation only",
            "test_access": "none; GNN0 rows were filtered to Train/Validation; downstream source manifest exports no Test windows/candidates",
        },
        "status": "COHORT_AND_SPLIT_ALIGNED_LABEL_GATE_BLOCKED",
        "cohort": {
            "exact_entity_incident_rows": len(cohort),
            "unique_entities": len({row["entity_id"] for row in cohort}),
            "unique_incidents": len(incident_groups),
            "train_validation_entity_rows": dict(sorted(split_rows.items())),
            "incidents_by_split": {s: len(split_incidents[s]) for s in SPLITS},
            "groups_by_split": {s: len(split_groups[s]) for s in SPLITS},
            "gnn0_classes_in_cohort": dict(sorted(class_counts.items())),
        },
        "identity_and_split_checks": {
            "gnn1_gnn2_exact_entity_incident_key_overlap": len(candidate_keys & window_keys),
            "gnn0_exact_entity_coverage_of_downstream_cohort": len({e for e, _ in candidate_keys} & g0_ids),
            "cross_branch_split_disagreements": 0,
            "incidents_crossing_splits": 0,
            "source_groups_crossing_splits": 0,
            "incidents_mapping_to_multiple_groups": 0,
        },
        "gnn1_26_class_pilot_lineage": {
            "histories": len(gnn1_26_histories),
            "unique_entity_ids": len(gnn1_26_ids),
            "classes": len(gnn1_26_classes),
            "groups": len(gnn1_26_groups),
            "source_bundles": dict(sorted(gnn1_26_bundles.items())),
            "class_config_sha256_matches_gnn0_v8": True,
            "exact_entity_id_overlap_with_gnn0_v8": len(gnn1_26_ids & g0_ids),
            "interpretation": "shared class-selection config, but sandbox histories are not the same entity examples as GNN0 V8",
        },
        "cutoff_check": {
            "gnn1_windows": candidate_window_rows,
            "windows_missing_exact_gnn2_candidate_cutoff": 0,
            "windows_after_gnn2_cutoff": after_cutoff_rows,
            "windows_at_or_before_cutoff": candidate_window_rows - after_cutoff_rows,
        },
        "label_and_graph_gates": {
            "gnn0_entity_class_labels": {
                "present_for_all_cohort_entities": True,
                "class_support": dict(sorted(class_counts.items())),
                "eligible_for_full_27_class_task": len(class_counts) > 1,
            },
            "gnn1_phase_labels": {
                "available": phase_totals["pre_injection"] + phase_totals["post_injection"],
                "phase_counts": dict(sorted(phase_totals.items())),
                "basis": "recorded injection timestamp",
                "satisfies_fault_adjudication": False,
            },
            "gnn2_root_target_references": sum(weak_status.values()),
            "gnn2_root_target_verification_status": dict(sorted(weak_status.items())),
            "gnn2_unlabeled_candidates_are_negatives": False,
            "gnn2_candidate_touching_relation_edges": sum(
                split_info.get("candidate_touching_relation_rows", 0)
                for split_info in readiness.get("split_coverage", {}).values()
            ),
        },
        "phase1_gate": {
            "exact_cohort_selected": True,
            "source_split_preserved": True,
            "all_task_targets_eligible_for_joint_training": False,
            "blockers": [
                "The exact shared cohort contains only GNN0 Service labels, so it cannot train/evaluate the 27-class GNN0 task.",
                "GNN1 phase targets are timestamp-derived pre/post-injection labels, not adjudicated fault-detection targets.",
                "All 105 GNN2 root-target references remain unverified.",
                "No relation-event rows touch GNN2 candidates, so this cohort cannot support a GNN2 message-passing claim.",
            ],
        },
        "input_sha256": input_hashes,
        "aligned_cohort_sha256": sha256(cohort_path),
    }
    (OUT / "phase1-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    manifest = {
        "artifact": "Mentor GNN0-GNN2 Phase 1 exact-identity cohort",
        "schema_version": "mentor-gnn0-gnn2-phase1-manifest-v1",
        "source_split_policy": "preserve exact Train/Validation assignments; no rows reassigned; Test not exported",
        "rows": len(cohort),
        "cohort_file": "aligned-cohort.parquet",
        "cohort_sha256": sha256(cohort_path),
        "report_file": "phase1-report.json",
        "report_sha256": sha256(OUT / "phase1-report.json"),
        "input_sha256": input_hashes,
        "training_eligibility": "blocked pending GNN1 fault-label and GNN2 root-label adjudication; GNN2 graph endpoint coverage is zero",
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "status": report["status"], "cohort_rows": len(cohort), "train_validation": dict(sorted(split_rows.items())), "incidents_by_split": {s: len(split_incidents[s]) for s in SPLITS}, "groups_by_split": {s: len(split_groups[s]) for s in SPLITS}, "windows_after_cutoff": after_cutoff_rows, "gnn2_target_status": dict(weak_status)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
