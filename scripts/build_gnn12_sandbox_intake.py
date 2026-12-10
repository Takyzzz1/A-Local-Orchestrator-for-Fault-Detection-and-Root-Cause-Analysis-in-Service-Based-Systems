"""Build GNN1/GNN2 coverage and candidate indexes from a reviewed-intake pilot."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from collect_gnn12_propagation_sandbox import (
    POD_CONTROL_SCENARIO, POD_SCENARIO, PROTOCOL, ROOT, verify_control, verify_trace,
)


def load_trace(bundle, filename, digest, control=False):
    path = bundle / filename
    if path.resolve().parent != bundle.resolve():
        raise ValueError("Trace file escapes bundle")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Trace SHA-256 mismatch: {filename}")
    row = json.loads(data)
    if row["split"] not in ("train", "validation"):
        raise ValueError("Unexpected split in controlled intake")
    (verify_control if control else verify_trace)(row)
    return row


def index_trace(row, pilot, control=False):
    common = {key: row[key] for key in ("incident_id", "group_id", "split", "scenario_id")}
    features, rankings = [], []
    phases = ("baseline", "control", "followup") if control else ("baseline", "fault", "recovery")
    for phase in phases:
        samples = row["samples"][phase]
        last = samples[-1]
        deployment_id = last["deployment_uid"]
        service_id = last["service_uid"]
        pod_scenario = pilot["scenario_id"] == POD_SCENARIO
        root_id = last["pods"][0]["uid"] if pod_scenario else deployment_id
        candidates = [
            {"entity_id": root_id, "entity_class": pilot["root_class"]},
            {"entity_id": service_id, "entity_class": pilot["affected_class_candidate"]},
        ]
        cutoff = row["cutoffs"][phase]
        for candidate in candidates:
            label = "fault" if phase == "fault" else "normal"
            features.append({
                **common, **candidate, "prediction_time": cutoff, "candidate_label": label,
                "window_evidence_pointer": f"/samples/{phase}",
                "review_status": row["review_status"],
            })
        if phase == "fault":
            for index, observation in enumerate(samples):
                ranking_cutoff = samples[index + 1]["observed_at"] if index + 1 < len(samples) else cutoff
                if observation["available_at"] >= ranking_cutoff:
                    raise ValueError("Ranking observation unavailable at its cutoff")
                observed_others = (
                    [{"entity_id": deployment_id, "entity_class": "Deployment"}]
                    if pod_scenario else
                    [{"entity_id": pod["uid"], "entity_class": pilot["observed_topology_class"]}
                     for pod in observation["pods"]]
                )
                rankings.append({
                    **common, "prediction_time": ranking_cutoff,
                    "candidate_entities": [*candidates, *observed_others],
                    "review_status": row["review_status"],
                    "candidate_root_id": root_id, "candidate_affected_ids": [service_id],
                    "selector_dependency": {
                        "source_entity_id": root_id, "target_entity_id": service_id,
                        "evidence_pointer": f"/samples/{phase}/{index}/selector_matches_template",
                        "available_at": observation["available_at"],
                    },
                })
    return features, rankings


def write_csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--pod-readiness", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    manifest = json.loads((args.bundle / "manifest.json").read_bytes())
    if (
        manifest["test_materialized"] is not False or manifest["errors"]
        or manifest["protocol_sha256"] != hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    ):
        raise ValueError("Expected a complete development bundle under the frozen protocol")
    config = (ROOT / protocol["class_config"]).read_bytes()
    if hashlib.sha256(config).hexdigest() != protocol["class_config_sha256"]:
        raise ValueError("Frozen V8 class contract changed")
    classes = json.loads(config)["class_selection"]["selected_classes"]
    if len(set(classes)) != len(classes) or len(classes) != 27:
        raise ValueError("Expected exactly 27 entity classes")

    pilot = protocol["pilot"]
    if args.pod_readiness:
        pilot = {**pilot, "root_class": "Pod", "scenario_id": POD_SCENARIO}
    features, rankings = [], []
    by_split = Counter()
    seen_groups, seen_entities = set(), set()
    splits = ("train", "validation")
    control_counts = Counter()
    bundles = [(args.bundle, manifest, False)]
    if args.controls:
        control_manifest = json.loads((args.controls / "manifest.json").read_bytes())
        if (
            control_manifest["test_materialized"] is not False or control_manifest["errors"]
            or control_manifest["protocol_sha256"] != manifest["protocol_sha256"]
            or control_manifest["status"] != "no_injection_controls_pending_independent_review"
        ):
            raise ValueError("Expected complete development controls under the frozen protocol")
        bundles.append((args.controls, control_manifest, True))

    for bundle, source_manifest, control in bundles:
        scenario = pilot["scenario_id"]
        if control:
            scenario = POD_CONTROL_SCENARIO if args.pod_readiness else "no-injection-control"
        source_counts = control_counts if control else by_split
        for filename, digest in source_manifest["files"].items():
            row = load_trace(bundle, filename, digest, control)
            if row["scenario_id"] != scenario or row["review_status"] != "pending_independent_review":
                raise ValueError("Expected pending candidates for the frozen pilot or controls")
            ids = {
                entity_id for window in row["samples"].values() for item in window
                for entity_id in (item["deployment_uid"], item["service_uid"], *(pod["uid"] for pod in item["pods"]))
            }
            if row["group_id"] in seen_groups or ids & seen_entities:
                raise ValueError("Duplicate group or entity reuse across captures")
            if row["incident_id"] != row["group_id"]:
                raise ValueError("Expected one incident per isolated sandbox group")
            seen_groups.add(row["group_id"])
            seen_entities.update(ids)
            source_counts[row["split"]] += 1
            feature_rows, ranking_rows = index_trace(row, pilot, control)
            for item in feature_rows + ranking_rows:
                item["source_bundle_role"] = "normal_controls" if control else "fault_scenarios"
                item["source_file"] = filename
                item["source_sha256"] = digest
            features.extend(feature_rows)
            rankings.extend(ranking_rows)

        if any(source_counts[split] != pilot[f"{split}_groups"] for split in splits):
            raise ValueError("Collected groups differ from the predeclared pilot split")
    args.output.mkdir(parents=True, exist_ok=False)
    counts = Counter((r["entity_class"], r["candidate_label"], r["split"]) for r in features)
    group_counts = {}
    for row in features:
        cell = (row["entity_class"], row["candidate_label"], row["split"])
        group_counts.setdefault(cell, set()).add(row["group_id"])
    write_csv(args.output / "gnn1-coverage.csv",
              ["entity_class", "target", "split", "candidate_decisions", "candidate_groups", "eligible_decisions"],
              ((name, target, split, counts[name, label, split],
                len(group_counts.get((name, label, split), set())), 0)
               for name in classes for target, label in (("normal", "normal"), (pilot["scenario_id"], "fault"))
               for split in splits))
    write_csv(args.output / "gnn2-coverage.csv",
              ["root_class", "scenario", "split", "candidate_groups", "root_in_candidate_set", "selector_dependency_seen", "eligible_groups"],
              ((name, pilot["scenario_id"], split, *([by_split[split]] * 3 if name == pilot["root_class"] else [0, 0, 0]), 0)
               for name in classes for split in splits))
    for name, rows in (
        ("gnn1-candidates.jsonl", features), ("gnn2-candidates.jsonl", rankings),
    ):
        with (args.output / name).open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in args.output.iterdir()}
    (args.output / "manifest.json").write_text(json.dumps({
        "status": "blocked_pending_independent_review",
        "training_authorized": False, "test_materialized": False,
        "source_manifest_sha256": hashlib.sha256((args.bundle / "manifest.json").read_bytes()).hexdigest(),
        "class_config_sha256": protocol["class_config_sha256"],
        "candidate_groups": dict(by_split),
        "control_groups": {split: control_counts[split] for split in splits},
        "control_manifest_sha256": (
            hashlib.sha256((args.controls / "manifest.json").read_bytes()).hexdigest()
            if args.controls else None
        ),
        "eligible_gnn1_decisions": dict.fromkeys(splits, 0),
        "eligible_gnn2_incidents": dict.fromkeys(splits, 0),
        "files": files,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
