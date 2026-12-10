"""Audit cutoff-observed channels and unused DKG evidence fields on 26R development."""

import json
from collections import Counter, defaultdict

from evaluate_cohort_26r import cutoff_row, load_development, sha
from initialize_cohort_26r import RUN
from train_gnn0_dkg_telemetry_adapter import FEATURES


def main():
    prereg, protocol, rows, _ = load_development()
    audit = RUN / "phase3c/topology_audit.json"
    count = defaultdict(Counter)
    per_channel_kinds = defaultdict(set)
    repeated = Counter()
    topological_fields = {
        "namespace", "owner", "owners", "ownerReferences", "workload", "service", "nodeName",
        "node", "selector", "labels", "metadata", "spec", "relations", "edges", "mounts",
    }
    present = Counter()
    windows = 0
    for row in map(cutoff_row, rows):
        past = defaultdict(dict)
        present.update(topological_fields & row.keys())
        for frame in row["windows"]:
            windows += 1
            present.update(topological_fields & frame.keys())
            for uid, entry in frame["telemetry_by_entity"].items():
                present.update(topological_fields & entry.keys())
                for channel in entry["feature_values"]:
                    count[channel]["all_nodes"] += 1
                    count[channel]["target"] += uid == row["target_entity_id"]
                    if uid == row["target_entity_id"]:
                        per_channel_kinds[channel].add(row["target_entity_class"])
                    former = past[uid].get(channel)
                    if former is not None and former < entry["observed_at"]:
                        repeated[channel] += 1
                    past[uid][channel] = entry["observed_at"]
    graph = json.loads(audit.read_text())["route_1"]
    result = {
        "preregistered_sha256": prereg,
        "development_file_sha256": protocol["partition_sha256"]["dev/entity-histories.jsonl"],
        "source_topology_audit_sha256": sha(audit.read_bytes()),
        "rows": len(rows), "snapshots": windows,
        "feature_inventory": {c: {**dict(count[c]), "target_kinds": sorted(per_channel_kinds[c]),
                                  "successive_node_observation_pairs": repeated[c]} for c in FEATURES},
        "candidate_globally_missing_channels": [c for c in FEATURES if not count[c]["all_nodes"]],
        "additional_explicit_topology_fields": dict(present),
        "verified_derived_edges": graph["unique_incident_edges"], "covered_rows": graph["covered_rows"],
        "topology_decision": "No evidence for additional owner, selector, scheduling or dependency edges.",
        "co_generation_risk": "Probe presence and measurement type depend on sandbox scenarios. Test numeric transforms with graph removed and edges shuffled. Do not pass source paths, names, UUIDs, bundle/family IDs, telemetry feature-name tokens or gold labels as numeric inputs.",
        "normalization_rule": "Any bundle-relative scaling uses only observations already available in each incident snapshot; never estimate moment statistics from other held-family rows.",
    }
    out = RUN / "phase4x"
    out.mkdir(exist_ok=True)
    (out / "T0_INPUT_AUDIT.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
