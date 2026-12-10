"""Build the local GNN1 V8 evidence-gap audit from development artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.dataset as ds

from validate_gnn1_fault_intake import ROOT, _read_target_classes
from logrca.adapters.rcaeval_re1ss import SOURCE_REVISION, _stable_id
from logrca.preprocessing.evidence import verify_local_evidence_file

SPLITS = ("train", "validation")
CONTRACT = ROOT / "results/gnn0-development-v8/config.json"
COHORT = ROOT / "data/processed/gnn12-full-cohort-v1"
RE1 = ROOT / "data/raw/rcaeval-re1-ss"
LOCAL = ROOT / "data/processed/local-runtime-captures"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def development_rows(path, columns):
    return ds.dataset(path).to_table(
        columns=columns, filter=ds.field("split").isin(SPLITS)
    ).to_pylist()


def fault_candidates():
    groups = development_rows(
        COHORT / "incident-groups.parquet", ["source_case_id", "split", "group_id"]
    )
    by_case = {row["source_case_id"].removeprefix("rcaeval-re1-ss::"): row for row in groups}
    if len(by_case) != len(groups):
        raise ValueError("RE1 case IDs must be unique")
    cases = ds.dataset(RE1 / "cases-re1-ss-development.parquet").to_table(
        columns=["case", "fault"], filter=ds.field("case").isin(list(by_case))
    ).to_pylist()
    if len(cases) != len(by_case) or {row["case"] for row in cases} != by_case.keys():
        raise ValueError("Missing or duplicate exact RE1 case IDs")
    source_splits = {
        row["capture_id"]: (row["group_id"], row["split"])
        for row in development_rows(
            RE1 / "development-splits.parquet", ["capture_id", "group_id", "split"]
        )
    }
    for case, row in by_case.items():
        capture_id = _stable_id("RCAEval/RE1-SS/capture", SOURCE_REVISION, case)
        expected = (row["group_id"].removeprefix("rcaeval-re1-ss::"), row["split"])
        if source_splits.get(capture_id) != expected:
            raise ValueError("GNN1 cohort disagrees with the original RE1 group split")
    return Counter((row["fault"], by_case[row["case"]]["split"]) for row in cases)


def local_incident_evidence():
    splits = development_rows(LOCAL / "splits.parquet", ["group_id", "split"])
    groups = {row["group_id"]: row["split"] for row in splits}
    incidents = ds.dataset(LOCAL / "incidents.parquet").to_table(
        columns=["source_case_id", "collection_group_id"],
        filter=ds.field("collection_group_id").isin(list(groups)),
    ).to_pylist()
    result = []
    for row in incidents:
        path = ROOT / "data/raw/local-runtime-captures" / row["source_case_id"]
        manifest = read_json(path / "manifest.json")
        if manifest["collection_group"] != row["collection_group_id"]:
            raise ValueError("Local capture group disagrees with processed lineage")
        for name in ("runtime.json", "entity-labels.json"):
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"Local capture evidence changed: {path.name}/{name}")
        runtime = read_json(path / "runtime.json")
        result.append({
            "capture": path.name,
            "split": groups[row["collection_group_id"]],
            "mapped_classes": sorted({item["kind"] for item in read_json(path / "entity-labels.json")["entities"]}),
            "probe_status_counts": dict(Counter(probe["status"] for probe in runtime["probes"])),
            "transitions": [event["state"] for event in runtime["transitions"]],
        })
    return sorted(result, key=lambda row: row["capture"])


def sandbox_deployment_candidates():
    result = []
    for path in sorted((ROOT / "results").glob("gnn3-aiopslab-sandbox-pilot-v*")):
        manifest = read_json(path / "manifest.json")
        if manifest["test_rows_materialized"] is not False:
            raise ValueError("Sandbox input must be development-only")
        records = verify_local_evidence_file(path, {
            "locator": manifest["records_file"], "sha256": manifest["records_sha256"],
        })
        split_manifest = verify_local_evidence_file(path, {
            "locator": manifest["source_split_manifest_file"],
            "sha256": manifest["source_split_manifest_sha256"],
        })
        groups = read_json(split_manifest)["groups_by_split"]
        if set(groups) - set(SPLITS) or set(groups.get("train", [])) & set(groups.get("validation", [])):
            raise ValueError("Invalid sandbox group split")
        for row in map(json.loads, records.read_text(encoding="utf-8-sig").splitlines()):
            if row["split"] not in SPLITS or row["group_id"] not in groups.get(row["split"], []):
                raise ValueError("Sandbox record disagrees with the source split")
            fault = read_json(verify_local_evidence_file(path, row["incident_evidence"]))
            window = read_json(verify_local_evidence_file(path, row["pre_window"]["evidence_ref"]))["window"]
            action = read_json(verify_local_evidence_file(path, row["action_evidence"]))
            samples = window["samples"]
            result.append({
                "bundle": path.name,
                "split": row["split"],
                "group": row["group_id"],
                "scenario": fault["problem_id"],
                "review": row["review"]["status"],
                "fault_command_succeeded": fault["returncode"] == 0,
                "deployment_uid_matches": (
                    bool(samples) and row["target_entity_id"] == fault["target_deployment_uid"]
                    and all(row["target_entity_id"] == sample["deployment"]["uid"] for sample in samples)
                ),
                "observed_zero_replicas_before_action": (
                    bool(samples) and all(sample["ready_replicas"] == 0 for sample in samples)
                    and fault["finished_at"] < window["start"] <= window["end"] < action["started_at"]
                ),
            })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    classes = _read_target_classes(CONTRACT)
    candidates = fault_candidates()
    local = local_incident_evidence()
    sandbox = sandbox_deployment_candidates()
    cohort = read_json(COHORT / "manifest.json")
    if not cohort["test_access"].startswith("none;"):
        raise ValueError("Expected a development-only cohort manifest")
    phase = cohort["gnn1_phase"]["coverage_by_split_and_phase"]
    phase_counts = {
        split: sum(cell["windows"] for key, cell in phase.items() if key.startswith(f"{split}:"))
        for split in SPLITS
    }
    intake_files = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "data/intake").rglob("*") if path.is_file()
    )
    if any(".template." not in Path(path).name for path in intake_files):
        raise ValueError("Review the new intake with validate_gnn1_fault_intake.py before rebuilding the gap audit")

    args.output.mkdir(parents=True, exist_ok=False)
    matrix = args.output / "class-fault-coverage.csv"
    with matrix.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["entity_class", "label_or_source_candidate", "split", "eligible_records",
                         "eligible_groups", "taxonomy_status", "missing_evidence"])
        for entity_class in classes:
            for split in SPLITS:
                writer.writerow([entity_class, "normal", split, 0, 0, "binary_target",
                                 "reviewed normal exposure with exact entity and cutoff-safe features"])
                writer.writerow([entity_class, "fault:unresolved", split, 0, 0, "taxonomy_missing",
                                 "reviewed exact-entity fault interval, applicable type and cutoff-safe features"])
                for fault in sorted({fault for fault, _ in candidates}):
                    writer.writerow([entity_class, f"re1-injection:{fault}", split, 0, 0, "source_candidate_only",
                                     "RE1 source identifies Service outside the V8 cohort"])
                for scenario in sorted({row["scenario"] for row in sandbox}):
                    missing = (
                        "controlled observation needs independent review, target interval and normal exposure"
                        if entity_class == "Deployment" else
                        "no exact target entity for this class in the sandbox source"
                    )
                    writer.writerow([entity_class, f"sandbox-scenario:{scenario}", split, 0, 0,
                                     "source_candidate_only", missing])

    inventory = {}
    for parent in ("data/raw", "data/processed", "data/intake", "results", "scripts", "src", "configs"):
        inventory[parent] = {
            child.name: dict(sorted(Counter(
                (path.suffix or "(none)").lower()
                for path in ([child] if child.is_file() else child.rglob("*"))
                if path.is_file() and "__pycache__" not in path.parts
            ).items()))
            for child in sorted((ROOT / parent).iterdir())
            if not child.name.startswith(".") and child.name != "__pycache__"
            and child.resolve() != args.output.resolve()
        }
    report = {
        "status": "BLOCKED_NO_ELIGIBLE_SUPERVISION",
        "training_authorized": False,
        "trained": False,
        "test_access": "none",
        "class_contract": CONTRACT.relative_to(ROOT).as_posix(),
        "class_contract_sha256": hashlib.sha256(CONTRACT.read_bytes()).hexdigest(),
        "entity_classes": classes,
        "eligible_records_by_split": dict.fromkeys(SPLITS, 0),
        "classes_with_normal_and_fault_in_both_splits": 0,
        "eligible_fault_taxonomy": [],
        "re1_injection_case_counts": {
            fault: {split: candidates[fault, split] for split in SPLITS}
            for fault in sorted({fault for fault, _ in candidates})
        },
        "phase_proxy_windows_by_split": phase_counts,
        "phase_proxy_entity_classes": sorted({name for cell in phase.values() for name in cell["by_entity_class"]}),
        "lifecycle_event_counts": {
            split: cohort["gnn1_lifecycle_event"]["qualified_coverage"][split]["examples"]
            for split in SPLITS
        },
        "local_incident_evidence": local,
        "sandbox_deployment_candidates": sandbox,
        "intake_files": intake_files,
        "inventory_by_directory_and_extension": inventory,
        "coverage_sha256": hashlib.sha256(matrix.read_bytes()).hexdigest(),
    }
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
