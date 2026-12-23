"""Build cutoff-scoped incident topology from exact joint sandbox observations."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from logrca.preprocessing.dkg_joint_topology import frame_graph
REQUIRED = {"Gateway", "Ingress", "HorizontalPodAutoscaler", "Namespace", "NetworkPolicy"}
PHASES = ("normal", "fault", "recovery")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path, action="append")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    groups, snapshots = {}, []
    linked = defaultdict(set)
    sources, manifests, errors = [], {}, []
    for bundle in args.bundle:
        manifest_raw = (bundle / "manifest.json").read_bytes()
        manifest = json.loads(manifest_raw)
        if manifest["training_authorized"] is not False or manifest["test_materialized"] is not False:
            raise ValueError("Expected captured development topology")
        if bundle.name in manifests:
            raise ValueError("Bundle names must be unique")
        manifests[bundle.name] = hashlib.sha256(manifest_raw).hexdigest()
        errors.extend(manifest["errors"])
        sources.extend((bundle, filename, digest) for filename, digest in manifest["files"].items())
    interventions = Counter()
    for bundle, filename, digest in sources:
        path = bundle / filename
        if path.resolve().parent != bundle.resolve():
            raise ValueError("Evidence file escapes bundle")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("Topology evidence hash mismatch")
        trace = json.loads(payload)
        split, group = trace["split"], trace["group_id"]
        if split not in ("train", "validation") or group in groups:
            raise ValueError("Invalid split or duplicate group")
        groups[group] = split
        interventions[trace["intervention"], split] += 1
        if trace["review_status"] != "pending_independent_review":
            raise ValueError("Expected pending causal review")
        last = None
        for phase in PHASES:
            phase_data = trace["phases"][phase]
            frames = phase_data["frames"]
            confirmed = phase_data["confirmed"]
            if len(frames) != 3:
                raise ValueError("Expected three consecutive recorded snapshots per phase")
            for index, frame in enumerate(frames):
                if last is not None and last >= frame["observed_at"]:
                    raise ValueError("Out-of-order incident history")
                if frame["cutoff"] >= confirmed["observed_at"]:
                    raise ValueError("Outcome review must follow feature/snapshot cutoff")
                if phase == "fault" and not trace["injection"]["finished_at"] < frame["observed_at"]:
                    raise ValueError("Fault snapshot precedes the intervention")
                if phase == "recovery" and not trace["restore"]["finished_at"] < frame["observed_at"]:
                    raise ValueError("Recovery snapshot precedes restoration")
                if phase == "normal" and not frame["cutoff"] < trace["injection"]["started_at"]:
                    raise ValueError("Baseline snapshot crosses intervention")
                if phase == "fault" and not frame["cutoff"] < trace["restore"]["started_at"]:
                    raise ValueError("Fault snapshot crosses restoration")
                last = frame["cutoff"]
                graph = frame_graph(frame, group, (trace["deployment_uid"], trace["service_uid"], confirmed["uid"]))
                for edge in graph["edges"]:
                    for uid in (edge["source"], edge["target"]):
                        cls = graph["nodes"][uid]
                        if cls in REQUIRED and edge["relation"] != "CONTAINS":
                            linked[cls, split].add(group)
                        if cls == "Namespace" and edge["relation"] == "CONTAINS":
                            linked[cls, split].add(group)
                snapshots.append({
                    **graph, "split": split, "group_id": group, "phase": phase,
                    "source_bundle": bundle.name, "source_file": filename, "source_sha256": digest,
                    "source_pointer": f"/phases/{phase}/frames/{index}",
                })
    if not snapshots:
        raise ValueError("No complete development graph captures")
    args.output.mkdir(parents=True, exist_ok=False)
    blob = "".join(json.dumps(snapshot) + "\n" for snapshot in snapshots).encode()
    (args.output / "joint-incident-snapshots.jsonl").write_bytes(blob)
    (args.output / "report.json").write_text(json.dumps({
        "status": "observed_topology_only", "training_authorized": False, "test_materialized": False,
        "groups_by_split": dict(Counter(groups.values())), "snapshots": len(snapshots),
        "capture_errors": errors,
        "intervention_groups": {
            name: {split: interventions[name, split] for split in ("train", "validation")}
            for name in ("gateway", "ingress", "networkpolicy")
        },
        "target_edge_groups": {
            name: {split: len(linked[name, split]) for split in ("train", "validation")}
            for name in sorted(REQUIRED)
        },
        "source_manifests_sha256": manifests,
        "snapshot_sha256": hashlib.sha256(blob).hexdigest(),
        "causal_edges_reviewed": 0,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
