"""Check replayed workload nodes and edges against direct UID observations."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from logrca.preprocessing.dkg_runtime import DkgEvidenceGraph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads((args.histories / "report.json").read_bytes())
    if source["test_materialized"] is not False:
        raise ValueError("Workload audit requires development data")
    rows = Counter()
    failures = []
    groups = {}
    for name, sha in source["source_manifests_sha256"].items():
        if not name.startswith(("gnn12-pod-entity-history-", "gnn12-deployment-entity-history-")):
            continue
        bundle = ROOT / "results" / name
        raw = (bundle / "manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Manifest changed")
        manifest = json.loads(raw)
        if manifest["test_materialized"] is not False:
            raise ValueError("Unexpected Test data")
        graph = DkgEvidenceGraph(bundle)
        for filename, digest in manifest["files"].items():
            trace = json.loads((bundle / filename).read_bytes())
            split, group = trace["split"], trace["group_id"]
            if split not in ("train", "validation") or group in groups:
                raise ValueError("Unexpected split or repeated workload group")
            groups[group] = split
            timeline = sorted((sample["available_at"], phase, i, sample)
                              for phase, samples in trace["samples"].items() for i, sample in enumerate(samples))
            for _, phase, i, _ in timeline:
                graph.ingest_kubernetes_snapshot(split=split, group_id=group, evidence_ref={
                    "locator": f"{filename}#/samples/{phase}/{i}", "sha256": digest,
                })
            for available, phase, i, sample in timeline:
                cutoff = math.nextafter(available, math.inf)
                snapshot = graph.snapshot(split=split, group_id=group, as_of=cutoff)
                pods = {pod["uid"] for pod in sample["pods"]}
                expected = {sample["deployment_uid"], sample["service_uid"]} | pods
                pairs = {(sample["deployment_uid"], uid, "OWNS_POD") for uid in pods}
                pairs |= {(sample["service_uid"], uid, "READY_BACKEND")
                          for uid in sample["ready_service_endpoint_pod_uids"]}
                actual = {(edge["source_entity_id"], edge["target_entity_id"], edge["relation_type"])
                          for edge in snapshot["edges"]}
                ok = (expected == {n["entity_id"] for n in snapshot["nodes"]} and pairs == actual
                      and all(edge["available_at"] <= available for edge in snapshot["edges"]))
                rows[split, "total"] += 1
                rows[split, "exact"] += int(ok)
                if not ok:
                    failures.append({"group": group, "split": split, "phase": phase, "sample": i})
    if not rows:
        raise ValueError("No workload replay cutoffs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({
            "scope": "Deployment/Service/Pod controlled workload replay, direct source topology",
            "test_materialized": False, "groups_by_split": dict(Counter(groups.values())),
            "cutoffs": {split: {key: rows[split, key] for key in ("total", "exact")}
                        for split in ("train", "validation")},
            "failures": failures,
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
