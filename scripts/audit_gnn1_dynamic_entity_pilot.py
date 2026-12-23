"""Replay cutoff-scoped pilot Kubernetes graphs for the dynamic GNN1 path."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from collect_gnn12_propagation_sandbox import verify_trace
from logrca.preprocessing.dkg_runtime import DkgEvidenceGraph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest_raw = (args.bundle / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest["test_materialized"] is not False or manifest["errors"]:
        raise ValueError("Expected a complete Train/Validation collection")
    graph = DkgEvidenceGraph(args.bundle)
    frames = []
    groups = set()
    for name, sha in sorted(manifest["files"].items()):
        path = args.bundle / name
        if path.resolve().parent != args.bundle.resolve():
            raise ValueError("Source file escapes bundle")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Sandbox trace checksum changed")
        trace = json.loads(raw)
        split, group = trace["split"], trace["group_id"]
        if split not in ("train", "validation") or group in groups:
            raise ValueError("Split or group identity is invalid")
        groups.add(group)
        verify_trace(trace)
        for phase in ("baseline", "fault", "recovery"):
            for index, _ in enumerate(trace["samples"][phase]):
                graph.ingest_kubernetes_snapshot(
                    split=split, group_id=group, evidence_ref={
                        "locator": f"{name}#/samples/{phase}/{index}", "sha256": sha,
                    },
                )
        for phase in ("baseline", "fault", "recovery"):
            cutoff = trace["cutoffs"][phase]
            frame = graph.snapshot(split=split, group_id=group, as_of=cutoff)
            counts = Counter(edge["relation_type"] for edge in frame["edges"])
            frames.append({
                "group_id": group, "split": split, "phase": phase, "cutoff": cutoff,
                "node_classes": dict(Counter(node["entity_class"] for node in frame["nodes"])),
                "topology_edges": dict(counts),
            })
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({
            "status": "topology_replayed_feature_history_and_labels_pending",
            "training_authorized": False, "test_materialized": False,
            "source_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
            "frames": frames,
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
