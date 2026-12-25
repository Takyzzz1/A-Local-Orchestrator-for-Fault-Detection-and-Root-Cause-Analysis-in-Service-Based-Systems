"""Reconcile authoritative RCAEval RE1-SS root labels to exact GNN2 candidates.

Outputs an evidence ledger under results/ only. Source labels, splits, datasets,
manifests and checkpoints are never changed. Every source read is filtered to the
existing Train/Validation IDs/groups; Test rows are not materialized.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "data/processed/unified-v3"
DEV = ROOT / "data/processed/gnn0-dev-tensors-v2"
DOWN = ROOT / "data/processed/downstream-research-v1"
RAW = ROOT / "data/raw/rcaeval-re1-ss"
QUAL = ROOT / "results/gnn12-full-cohort-v1/gnn2-qualification.json"
OUTDIR = ROOT / "results/gnn2-root-label-reconciliation-v1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows_sha256(rows: list[dict]) -> str:
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    if not V3.is_dir() or not DEV.is_dir():
        raise RuntimeError(
            "This historical reconciliation is retired: its exact candidate "
            "entity IDs are tied to Unified V3/Tensor V2. V5 uses different "
            "source-versioned entity IDs, so substituting V5 would invalidate "
            "the root-cause mapping. The existing reconciliation result is "
            "retained as historical evidence."
        )
    split_rows = pq.read_table(
        V3 / "splits.parquet", columns=["capture_id", "group_id", "split"],
        filters=[("split", "in", ["train", "validation"])],
    ).to_pylist()
    if any(r["split"] not in {"train", "validation"} for r in split_rows):
        raise RuntimeError("Unexpected split returned from Train/Validation filter")
    group_split: dict[str, str] = {}
    for r in split_rows:
        previous = group_split.setdefault(r["group_id"], r["split"])
        if previous != r["split"]:
            raise RuntimeError("A source group crosses Train and Validation")

    incidents_all = pq.read_table(
        V3 / "incidents.parquet",
        columns=["incident_id", "source_case_id", "collection_group_id", "application_family", "deployment_id",
                 "fault_start_time_unix_seconds", "fault_end_time_unix_seconds", "recovery_status", "provenance"],
        filters=[("collection_group_id", "in", list(group_split))],
    ).to_pylist()
    incidents = [r for r in incidents_all if (r["provenance"] or {}).get("source_id") == "RCAEval-RE1-SS"]
    if len(incidents) != 105:
        raise RuntimeError(f"Expected the existing 105-case Train/Validation RE1 cohort; found {len(incidents)}")
    incident_by_id = {r["incident_id"]: r for r in incidents}
    if len(incident_by_id) != len(incidents):
        raise RuntimeError("Duplicate source incident IDs")
    for incident in incidents:
        if incident["collection_group_id"] not in group_split:
            raise RuntimeError("Incident group is not in the exact development split map")
        incident["split"] = group_split[incident["collection_group_id"]]
    case_ids = [r["provenance"]["source_record_id"] for r in incidents]
    if any(not x for x in case_ids) or len(set(case_ids)) != len(case_ids):
        raise RuntimeError("Source case record IDs are missing or ambiguous")

    # The source case index is filtered by exact source_record_id; no other cases
    # (including any reserved split) are materialized.
    case_rows = pq.read_table(
        RAW / "cases-re1-ss-development.parquet",
        columns=["case", "dataset", "suite", "system", "system_name", "root_cause_service",
                 "fault", "fault_description", "inject_time", "has_root_cause_file"],
        filters=[("case", "in", case_ids)],
    ).to_pylist()
    case_by_source_id = {r["case"]: r for r in case_rows}
    if len(case_by_source_id) != len(case_ids) or set(case_by_source_id) != set(case_ids):
        raise RuntimeError("Not all Train/Validation incident source IDs resolve exactly in RCAEval case index")
    if any(not c["root_cause_service"] for c in case_rows):
        raise RuntimeError("RCAEval ground-truth root_cause_service is missing")

    targets = pq.read_table(DEV / "targets.parquet", columns=["entity_id", "split", "class_name"]).to_pylist()
    if any(r["split"] not in {"train", "validation"} for r in targets):
        raise RuntimeError("Development target tensor includes a non-development split")
    target_by_id = {r["entity_id"]: r for r in targets}
    if len(target_by_id) != len(targets):
        raise RuntimeError("Duplicate entity ID in development target tensor")

    candidate_rows = pq.read_table(
        DOWN / "gnn2-candidates.parquet", columns=["incident_id", "entity_id", "split", "cutoff_unix_seconds"],
        filters=[("split", "in", ["train", "validation"])],
    ).to_pylist()
    candidate_rows = [r for r in candidate_rows if r["incident_id"] in incident_by_id]
    if any(r["split"] != incident_by_id[r["incident_id"]]["split"] for r in candidate_rows):
        raise RuntimeError("Candidate split disagrees with exact incident group split")
    if {r["incident_id"] for r in candidate_rows} != set(incident_by_id):
        raise RuntimeError("Candidate file does not cover every development incident")

    weak_rows = pq.read_table(
        DOWN / "gnn2-weak-targets.parquet",
        filters=[("incident_id", "in", list(incident_by_id))],
    ).to_pylist()
    weak_by_incident = {r["incident_id"]: r for r in weak_rows}
    if len(weak_by_incident) != len(weak_rows):
        raise RuntimeError("Duplicate legacy weak target per incident")

    candidate_ids = {r["entity_id"] for r in candidate_rows}
    entity_rows = pq.read_table(
        V3 / "entities.parquet",
        columns=["entity_id", "display_name", "representation", "identity_resolution_status",
                 "source_case_id", "collection_group_id", "deployment_id", "provenance"],
        filters=[("entity_id", "in", list(candidate_ids))],
    ).to_pylist()
    entity_by_id = {r["entity_id"]: r for r in entity_rows}
    if len(entity_by_id) != len(candidate_ids):
        raise RuntimeError("Exact candidate entity IDs do not resolve one-to-one")
    if any(target_by_id.get(eid, {}).get("class_name") != "Service" for eid in candidate_ids):
        raise RuntimeError("Candidate inventory contains a non-Service entity; closed-world labels would be unsafe")

    # Confirm the candidate inventory exhausts the same-case Train/Validation
    # Service entities present in the development target tensor.
    all_target_ids = list(target_by_id)
    development_entities = pq.read_table(
        V3 / "entities.parquet", columns=["entity_id", "source_case_id"],
        filters=[("entity_id", "in", all_target_ids)],
    ).to_pylist()
    if len(development_entities) != len(all_target_ids):
        raise RuntimeError("Development target/entity exact join is incomplete")
    case_sources = {r["source_case_id"] for r in incidents}
    if any(not source for source in case_sources):
        raise RuntimeError("Incident source_case_id missing")
    case_source_to_id = {r["source_case_id"]: r["incident_id"] for r in incidents}
    service_inventory: dict[str, set[str]] = defaultdict(set)
    for e in development_entities:
        t = target_by_id[e["entity_id"]]
        if t["class_name"] == "Service" and e["source_case_id"] in case_source_to_id:
            service_inventory[e["source_case_id"]].add(e["entity_id"])
    candidate_inventory: dict[str, set[str]] = defaultdict(set)
    for c in candidate_rows:
        source_case = incident_by_id[c["incident_id"]]["source_case_id"]
        candidate_inventory[source_case].add(c["entity_id"])
    if service_inventory != candidate_inventory:
        raise RuntimeError("GNN2 candidates are not an exhaustive exact same-case Service inventory")

    feature_rows = pq.read_table(
        DOWN / "gnn1-temporal-windows.parquet",
        columns=["entity_id", "incident_id", "split", "end_unix_seconds", "observed_counts"],
        filters=[("split", "in", ["train", "validation"])],
    ).to_pylist()
    feature_rows = [r for r in feature_rows if r["incident_id"] in incident_by_id]
    windows_by_candidate: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in feature_rows:
        windows_by_candidate[(row["incident_id"], row["entity_id"])].append(row)

    root_entity_by_incident: dict[str, str] = {}
    case_output = []
    labels_output = []
    for incident_id, incident in incident_by_id.items():
        source_case = incident["provenance"]["source_record_id"]
        case = case_by_source_id[source_case]
        if incident["source_case_id"] != f"rcaeval-re1-ss::{source_case}":
            raise RuntimeError("Incident source_case_id does not match exact namespaced source_record_id")
        if incident["fault_start_time_unix_seconds"] != case["inject_time"]:
            raise RuntimeError("Incident fault start does not match source benchmark injection timestamp")
        case_candidates = [r for r in candidate_rows if r["incident_id"] == incident_id]
        if not case_candidates:
            raise RuntimeError("Incident has no candidate rows")
        if any(r["cutoff_unix_seconds"] < case["inject_time"] for r in case_candidates):
            raise RuntimeError("Candidate feature cutoff precedes the source injection timestamp")
        source_entities = [entity_by_id[r["entity_id"]] for r in case_candidates]
        if any(e["source_case_id"] != incident["source_case_id"] for e in source_entities):
            raise RuntimeError("Candidate endpoint is not in the exact source case lineage")
        roots = [e for e in source_entities if e["display_name"] == case["root_cause_service"]]
        if len(roots) != 1:
            raise RuntimeError(f"Root cause service did not map to exactly one candidate: {source_case}")
        root_id = roots[0]["entity_id"]
        root_entity_by_incident[incident_id] = root_id
        if weak_by_incident.get(incident_id, {}).get("entity_id") != root_id:
            raise RuntimeError("Existing weak target disagrees with authoritative source root mapping")

        case_label_rows = []
        for candidate in sorted(case_candidates, key=lambda r: r["entity_id"]):
            entity = entity_by_id[candidate["entity_id"]]
            eligible_windows = [
                w for w in windows_by_candidate.get((incident_id, candidate["entity_id"]), [])
                if w["end_unix_seconds"] <= candidate["cutoff_unix_seconds"]
            ]
            latest = max(eligible_windows, key=lambda w: w["end_unix_seconds"]) if eligible_windows else None
            feature_supported = bool(latest and any(latest["observed_counts"] or []))
            is_root = candidate["entity_id"] == root_id
            row = {
                "incident_id": incident_id,
                "source_case_id": incident["source_case_id"],
                "source_case_record_id": source_case,
                "split": incident["split"],
                "group_id": incident["collection_group_id"],
                "application_family": incident["application_family"],
                "deployment_id": incident["deployment_id"],
                "entity_id": candidate["entity_id"],
                "entity_class": "Service",
                "display_name_exact_source_value": entity["display_name"],
                "representation": entity["representation"],
                "identity_resolution_status": entity["identity_resolution_status"],
                "candidate_cutoff_unix_seconds": candidate["cutoff_unix_seconds"],
                "candidate_cutoff_offset_from_injection_seconds": candidate["cutoff_unix_seconds"] - case["inject_time"],
                "latest_pre_cutoff_window_end_unix_seconds": latest["end_unix_seconds"] if latest else "",
                "candidate_feature_supported": feature_supported,
                "root_cause_service_source_value": case["root_cause_service"],
                "root_cause_candidate": int(is_root),
                "label_basis": "RCAEval-RE1-SS cases.root_cause_service; exact case lineage + exact display value",
                "label_verification": "source_ground_truth_exact_mapping",
                "negative_scope": "non-root Service in complete same-case Service candidate inventory",
                "source_dataset_revision": incident["provenance"]["source_revision"],
                "source_case_index": "data/raw/rcaeval-re1-ss/cases-re1-ss-development.parquet",
            }
            labels_output.append(row)
            case_label_rows.append(row)

        case_output.append({
            "incident_id": incident_id,
            "source_case_id": incident["source_case_id"],
            "source_case_record_id": source_case,
            "split": incident["split"],
            "group_id": incident["collection_group_id"],
            "application_family": incident["application_family"],
            "deployment_id": incident["deployment_id"],
            "fault_type": case["fault"],
            "root_cause_service": case["root_cause_service"],
            "injection_timestamp_unix_seconds": case["inject_time"],
            "fault_start_matches_injection": True,
            "candidate_cutoff_offsets_from_injection_seconds": sorted({
                r["candidate_cutoff_offset_from_injection_seconds"] for r in case_label_rows
            }),
            "candidate_count": len(case_candidates),
            "root_candidate_count": sum(r["root_cause_candidate"] for r in case_label_rows),
            "feature_supported_candidate_count": sum(bool(r["candidate_feature_supported"]) for r in case_label_rows),
            "exact_source_case_and_service_entity_mapping": True,
        })

    OUTDIR.mkdir(parents=True, exist_ok=True)
    label_fields = list(labels_output[0])
    with (OUTDIR / "candidate-root-labels.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=label_fields)
        writer.writeheader()
        writer.writerows(labels_output)
    case_fields = list(case_output[0])
    with (OUTDIR / "incident-root-labels.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=case_fields)
        writer.writeheader()
        writer.writerows(case_output)

    by_split = {}
    for split in ("train", "validation"):
        selected_cases = [r for r in case_output if r["split"] == split]
        selected_labels = [r for r in labels_output if r["split"] == split]
        by_split[split] = {
            "incidents": len(selected_cases),
            "groups": len({r["group_id"] for r in selected_cases}),
            "candidate_rows": len(selected_labels),
            "root_positive_rows": sum(r["root_cause_candidate"] for r in selected_labels),
            "root_positive_feature_supported": sum(
                r["root_cause_candidate"] == 1 and r["candidate_feature_supported"] for r in selected_labels
            ),
            "all_candidate_features_supported": all(r["candidate_feature_supported"] for r in selected_labels),
            "one_application_family": len({r["application_family"] for r in selected_cases}) == 1,
            "one_deployment": (
                len({r["deployment_id"] for r in selected_cases if r["deployment_id"]}) == 1
                and all(r["deployment_id"] for r in selected_cases)
            ),
        }
    qualification = json.loads(QUAL.read_text(encoding="utf-8"))
    if qualification.get("train_incidents") != by_split["train"]["incidents"] or qualification.get("validation_incidents") != by_split["validation"]["incidents"]:
        raise RuntimeError("Reconciled case split counts disagree with GNN2 qualification artifact")

    raw_readme = RAW / "README.md"
    manifest = {
        "artifact": "GNN2 authoritative RCAEval root-label reconciliation v1",
        "generator": {
            "path": "scripts/build_gnn2_root_label_reconciliation_v1.py",
            "sha256": sha256(Path(__file__)),
        },
        "status": "SUPERVISION_RECOVERED_GRAPH_REMAINS_BLOCKED",
        "scope": "RCAEval RE1-SS development Train/Validation only",
        "test_rows_materialized": False,
        "source_ground_truth": {
            "dataset": "RCAEval RE1-SS",
            "license": "MIT",
            "source_revision": incidents[0]["provenance"]["source_revision"],
            "field": "cases.root_cause_service",
            "source_documentation": "data/raw/rcaeval-re1-ss/README.md documents root_cause_service as ground-truth root cause",
            "case_link": "exact incident provenance.source_record_id == cases.case",
            "entity_link": "exact source_case_id plus exact Service display_name; exactly one root candidate per incident",
        },
        "split_coverage": by_split,
        "total": {
            "incidents": len(case_output),
            "candidate_rows": len(labels_output),
            "root_positive_rows": sum(r["root_cause_candidate"] for r in labels_output),
            "unique_root_entities": len(set(root_entity_by_incident.values())),
            "exact_root_mappings": len(root_entity_by_incident),
            "ambiguous_or_missing_root_mappings": 0,
            "weak_target_agreement": sum(
                weak_by_incident[i]["entity_id"] == root_id for i, root_id in root_entity_by_incident.items()
            ),
            "split_group_overlap": len(
                {r["group_id"] for r in case_output if r["split"] == "train"}
                & {r["group_id"] for r in case_output if r["split"] == "validation"}
            ),
            "representations": dict(Counter(r["representation"] for r in labels_output)),
            "identity_resolution_statuses": dict(Counter(r["identity_resolution_status"] for r in labels_output)),
            "feature_supported_candidate_rows": sum(bool(r["candidate_feature_supported"]) for r in labels_output),
            "fault_start_equals_source_injection_for_all": all(r["fault_start_matches_injection"] for r in case_output),
            "candidate_cutoff_offsets_from_injection_seconds": dict(Counter(
                str(r["candidate_cutoff_offset_from_injection_seconds"]) for r in labels_output
            )),
        },
        "not_resolved": [
            "All candidates are source metric-subject representations with capture-scoped identity; no runtime-service identity is inferred.",
            "Existing qualification reports no exact time-valid entity adjacency; this ledger does not create graph edges.",
            "Train and Validation each contain a single application/deployment family, so cross-application/deployment generalization is not estimable.",
            "This is a benchmark-supervision ledger, not a model run and not a Unified V3 mutation.",
        ],
        "selected_input_lineage_sha256": {
            "development_split_rows": rows_sha256(split_rows),
            "development_re1_incident_rows": rows_sha256(incidents),
            "development_case_index_rows": rows_sha256(case_rows),
            "development_entity_rows_for_candidates": rows_sha256(entity_rows),
            "development_gnn2_candidate_rows": rows_sha256(candidate_rows),
            "development_gnn1_temporal_window_rows": rows_sha256(feature_rows),
            "development_legacy_weak_target_rows": rows_sha256(weak_rows),
        },
        "input_file_sha256": {
            "data/raw/rcaeval-re1-ss/README.md": sha256(raw_readme),
            "results/gnn12-full-cohort-v1/gnn2-qualification.json": sha256(QUAL),
        },
        "outputs": {
            "candidate-root-labels.csv": sha256(OUTDIR / "candidate-root-labels.csv"),
            "incident-root-labels.csv": sha256(OUTDIR / "incident-root-labels.csv"),
        },
    }
    (OUTDIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "split_coverage": by_split, "total": manifest["total"]}, indent=2))


if __name__ == "__main__":
    main()
