"""Index source-backed incident graphs and evidence gaps for the V8 cohort."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from logrca.preprocessing.dkg_runtime import DkgEvidenceGraph
from build_gnn12_sandbox_outcomes_intake import controller_candidates, namespace_candidates

SPLITS = ("train", "validation")
RESULTS = ROOT / "results"
TOPOLOGY_BUNDLES = ("gnn12-pod-metrics-sandbox-v2", "gnn12-deploy-api-metrics-v1")


def read_json(path):
    return json.loads(path.read_bytes())


def checked_bytes(path, sha256):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"Checksum mismatch: {path}")
    return content


def connected_classes(classes, links):
    pending = set(classes)
    components = []
    while pending:
        stack = [min(pending)]
        component = set()
        while stack:
            name = stack.pop()
            if name in pending:
                pending.remove(name)
                component.add(name)
                stack.extend(links[name] & pending)
        components.append(sorted(component))
    return sorted(components, key=lambda values: (-len(values), values))


def evidence_sources():
    sources = {}
    for bundle in sorted(RESULTS.glob("gnn12-*")):
        if "-intake-" in bundle.name or "-input-" in bundle.name:
            continue
        manifest_path = bundle / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = read_json(manifest_path)
        if manifest.get("test_materialized") is not False:
            continue
        manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        for filename, sha in manifest.get("files", {}).items():
            path = bundle / filename
            if path.resolve().parent != bundle.resolve():
                raise ValueError("Source path escapes evidence directory")
            sources[manifest_sha, filename, sha] = path
    return sources


def candidate_graph(row, source, classes, group_splits):
    split, group = row["split"], row["group_id"]
    if split not in SPLITS or group_splits.setdefault(group, split) != split:
        raise ValueError("Incident group crosses development splits")
    if row["review_status"] != "pending_independent_review":
        raise ValueError("Expected pending incident candidates")
    cutoff = row["prediction_time"]
    if not math.isfinite(cutoff):
        raise ValueError("Incident cutoff must be finite")
    nodes = {item["entity_id"]: item["entity_class"] for item in row["candidate_entities"]}
    if (
        len(nodes) != len(row["candidate_entities"]) or row["candidate_root_id"] not in nodes
        or not set(nodes.values()) <= classes
    ):
        raise ValueError("Ambiguous entity identity or root outside the exact candidate set")
    edges = []
    selector = row.get("selector_dependency")
    path = row.get("candidate_dependency_path")
    if selector:
        edges.append((selector["source_entity_id"], selector["target_entity_id"], "selector_dependency",
                      selector["available_at"], selector["evidence_pointer"]))
    if path:
        edges.extend((left, right, "candidate_dependency", row["dependency_available_at"],
                      row.get("window_evidence_pointer")) for left, right in zip(path, path[1:]))
    if any(left == right or left not in nodes or right not in nodes
           or not math.isfinite(available) or available >= cutoff
           for left, right, _, available, _ in edges):
        raise ValueError("Candidate edge endpoints or availability disagree with the cutoff")
    return {
        "graph_kind": "pending_incident_dependency",
        "split": split, "group_id": group, "incident_id": row["incident_id"], "cutoff": cutoff,
        "nodes": nodes, "proposed_root": row["candidate_root_id"],
        "edges": [
            {"source": left, "target": right, "basis": basis, "available_at": available,
             "evidence_pointer": pointer}
            for left, right, basis, available, pointer in edges
        ],
        "source_file": source.relative_to(ROOT).as_posix(), "source_sha256": row["source_sha256"],
    }


def replay_topology():
    for name in TOPOLOGY_BUNDLES:
        bundle = RESULTS / name
        manifest = read_json(bundle / "manifest.json")
        if manifest["test_materialized"] is not False or manifest["errors"]:
            raise ValueError("Expected development-only topology evidence")
        graph = DkgEvidenceGraph(bundle)
        for filename, digest in sorted(manifest["files"].items()):
            path = bundle / filename
            if path.resolve().parent != bundle.resolve():
                raise ValueError("Topology path escapes the evidence bundle")
            trace = json.loads(checked_bytes(path, digest))
            split, group = trace["split"], trace["group_id"]
            for phase, observations in trace["samples"].items():
                for index, _ in enumerate(observations):
                    graph.ingest_kubernetes_snapshot(
                        split=split, group_id=group,
                        evidence_ref={"locator": f"{filename}#/samples/{phase}/{index}", "sha256": digest},
                    )
            for phase, cutoff in trace["cutoffs"].items():
                snapshot = graph.snapshot(split=split, group_id=group, as_of=cutoff)
                yield {
                    "graph_kind": "observed_kubernetes_topology",
                    "split": split, "group_id": group, "incident_id": trace["incident_id"],
                    "phase": phase, "cutoff": cutoff,
                    "nodes": {node["entity_id"]: node["entity_class"] for node in snapshot["nodes"]},
                    "edges": [
                        {"source": edge["source_entity_id"], "target": edge["target_entity_id"],
                         "basis": edge["relation_type"], "available_at": edge["available_at"],
                         "evidence_pointer": edge["evidence_ref"]["locator"].partition("#")[2]}
                        for edge in snapshot["edges"]
                    ],
                    "source_file": path.relative_to(ROOT).as_posix(), "source_sha256": digest,
                }


def replay_controller_and_namespace():
    for name, build in (
        ("gnn12-controller-api-metrics-v1", controller_candidates),
        ("gnn12-namespace-api-metrics-v1", namespace_candidates),
    ):
        bundle = RESULTS / name
        manifest = read_json(bundle / "manifest.json")
        if manifest["test_materialized"] is not False:
            raise ValueError("Expected development-only resource evidence")
        for filename, digest in sorted(manifest["files"].items()):
            path = bundle / filename
            if path.resolve().parent != bundle.resolve():
                raise ValueError("Resource source path escapes evidence bundle")
            trace = json.loads(checked_bytes(path, digest))
            if trace["split"] not in SPLITS:
                raise ValueError("Resource trace split is not Train or Validation")
            labels, _ = build(trace)
            for label in labels:
                phase = label["window_evidence_pointer"].removeprefix("/")
                outcome = trace[phase]
                parent = label["entity_id"]
                pods = outcome.get("pods", [])
                if parent in pods or len(set(pods)) != len(pods):
                    raise ValueError("Conflicting controller or child Pod identity")
                yield {
                    "graph_kind": ("observed_controller_topology" if build is controller_candidates
                                   else "isolated_namespace_observation"),
                    "split": trace["split"], "group_id": trace["group_id"],
                    "incident_id": label["incident_id"], "phase": phase,
                    "cutoff": label["prediction_time"],
                    "nodes": {parent: label["entity_class"], **dict.fromkeys(pods, "Pod")},
                    "edges": [
                        {"source": parent, "target": pod, "basis": "OWNS_POD",
                         "available_at": outcome["available_at"], "evidence_pointer": f"/{phase}/pods"}
                        for pod in pods
                    ],
                    "source_file": path.relative_to(ROOT).as_posix(), "source_sha256": digest,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contract_path = RESULTS / "gnn0-development-v8/config.json"
    contract = contract_path.read_bytes()
    contract_sha = hashlib.sha256(contract).hexdigest()
    classes = set(json.loads(contract)["class_selection"]["selected_classes"]) - {"Host"}
    if len(classes) != 26:
        raise ValueError("Expected 26 V8 candidate classes, with Host unmaterialized")
    sources = evidence_sources()
    groups, candidates, source_identities = {}, [], {}
    for bundle in sorted(RESULTS.glob("gnn12-v8-*-intake-v1")):
        manifest = read_json(bundle / "manifest.json")
        if manifest["test_materialized"] is not False or manifest["class_config_sha256"] != contract_sha:
            raise ValueError("Candidate intake class contract or development split mismatch")
        filename = "gnn2-candidates.jsonl"
        for row in map(json.loads, checked_bytes(bundle / filename, manifest["files"][filename]).splitlines()):
            key = (manifest["source_manifest_sha256"], row["source_file"], row["source_sha256"])
            path = sources[key]
            if key not in source_identities:
                raw = json.loads(checked_bytes(path, row["source_sha256"]))
                source_identities[key] = (raw["group_id"], raw["split"])
            if source_identities[key] != (row["group_id"], row["split"]):
                raise ValueError("Candidate group or split differs from source evidence")
            candidates.append(candidate_graph(row, path, classes, groups))

    graphs = [*candidates, *replay_topology(), *replay_controller_and_namespace()]
    availability = defaultdict(set)
    incident_support = defaultdict(set)
    links = defaultdict(set)
    pair_groups = defaultdict(set)
    for graph in graphs:
        split, group = graph["split"], graph["group_id"]
        if split not in SPLITS or groups.setdefault(group, split) != split:
            raise ValueError("A topology group crosses development splits")
        for entity_class in graph["nodes"].values():
            availability[entity_class, split].add(group)
        for edge in graph["edges"]:
            source = graph["nodes"][edge["source"]]
            target = graph["nodes"][edge["target"]]
            if source != target:
                links[source].add(target)
                links[target].add(source)
                for name in (source, target):
                    incident_support[name, split].add(group)
                key = graph["graph_kind"], source, target, edge["basis"], split
                pair_groups[key].add(group)

    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "incident-graphs.jsonl").open("x", encoding="utf-8") as stream:
        for graph in graphs:
            stream.write(json.dumps(graph) + "\n")
    with (args.output / "class-edge-coverage.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["entity_class", "split", "candidate_graph_groups", "groups_with_incident_edge"])
        for name in sorted(classes):
            for split in SPLITS:
                writer.writerow([name, split, len(availability[name, split]), len(incident_support[name, split])])
    with (args.output / "edge-catalog.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["graph_kind", "source_class", "target_class", "basis", "split", "groups"])
        for key, values in sorted(pair_groups.items()):
            writer.writerow([*key, len(values)])
    report = {
        "status": "evidence_index_only", "training_authorized": False, "test_materialized": False,
        "class_config_sha256": contract_sha, "host_status": "insufficient_evidence",
        "snapshots_by_kind": dict(Counter(graph["graph_kind"] for graph in graphs)),
        "classes_with_edges_in_both_splits": sorted(
            name for name in classes if all(incident_support[name, split] for split in SPLITS)
        ),
        "classes_without_graph_nodes": sorted(
            name for name in classes if not any(availability[name, split] for split in SPLITS)
        ),
        "summary_components_across_incidents_only": connected_classes(classes, links),
        "verified_causal_edges": 0,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
