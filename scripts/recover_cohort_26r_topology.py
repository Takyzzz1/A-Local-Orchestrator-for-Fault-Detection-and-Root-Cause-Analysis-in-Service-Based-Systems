"""Recover and audit URI-backed topology on locked COHORT-26R development data."""

import csv
import json
import re
from collections import Counter, defaultdict

import pyarrow.parquet as pq

from evaluate_cohort_26r import cutoff_row, load_development, sha
from initialize_cohort_26r import ROOT, RUN, family, row_key

OUT = RUN / "phase3c"
NAME = r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?"
NS = re.compile(rf"/api/v1/namespaces/(?P<name>{NAME})")
RESOURCE = re.compile(rf"(?:/api/v1|/apis/[a-z0-9.-]+/v[0-9][a-z0-9]*)"
                      rf"/namespaces/(?P<namespace>{NAME})/(?P<resource>[a-z]+)/(?P<name>{NAME})")
VOLUME = re.compile(r"(?P<pod>/api/v1/namespaces/[^/]+/pods/[^/#]+)#/spec/volumes/[0-9]+")
TIER = "tier-derived-from-verified-file"


def snapshot_edges(snapshot):
    """Apply CONTAINS/MOUNTED_BY semantics using only exact URI-based evidence."""
    by_path = defaultdict(set)
    entries = snapshot["telemetry_by_entity"]
    for uid, entry in entries.items():
        path = entry.get("source_locator")
        if path and entry["available_at"] < snapshot["cutoff"]:
            by_path[path].add(uid)
    edges = []
    for path, candidates in sorted(by_path.items()):
        if len(candidates) != 1:
            continue
        uid = next(iter(candidates))
        resource = RESOURCE.fullmatch(path)
        volume = VOLUME.fullmatch(path)
        if resource:
            parents = by_path.get(f"/api/v1/namespaces/{resource['namespace']}", set())
            relation = "CONTAINS"
        elif volume and entries[uid].get("measurement_scope") == "parent Pod API read for the exact nested volume":
            parents = by_path.get(volume["pod"], set())
            relation = "MOUNTED_BY"
        else:
            continue
        if len(parents) == 1:
            parent = next(iter(parents))
            if parent != uid:
                source, target = (parent, uid) if relation == "CONTAINS" else (uid, parent)
                edges.append((source, target, relation))
    return edges


def line_matches(directory, filename, group_col, node_col, wanted_groups, wanted_nodes, wanted_names):
    path = directory / filename
    parquet = pq.ParquetFile(path)
    columns = list(dict.fromkeys(c for c in [group_col, node_col, "display_name", "source_case_id"]
                                if c and c in parquet.schema_arrow.names))
    hits = defaultdict(set)
    group_nodes = defaultdict(set)
    if columns:
        for batch in parquet.iter_batches(columns=columns, batch_size=32768):
            for row in batch.to_pylist():
                group, uid = row.get(group_col), row.get(node_col)
                if group in wanted_groups:
                    hits["group"].add(group)
                    if uid is not None:
                        group_nodes[group].add(uid)
                if uid in wanted_nodes:
                    hits["uid"].add(uid)
                if row.get("display_name") in wanted_names:
                    hits["name"].add(row["display_name"])
                if row.get("source_case_id") in wanted_groups:
                    hits["source_case_id"].add(row["source_case_id"])
    return {"table": path.relative_to(ROOT).as_posix(), "rows": parquet.metadata.num_rows,
            "matched_groups": len(hits["group"]), "matched_uids": len(hits["uid"]),
            "matched_name_tokens_unscoped": len(hits["name"]), "matched_source_case_ids": len(hits["source_case_id"])}, group_nodes


def equivalent_incident_nodes(candidates, cohort_nodes):
    return [key for key, nodes in cohort_nodes.items() if candidates.get(key[2]) == nodes]


def main():
    prereg, protocol, original, _ = load_development()
    rows = [cutoff_row(row) for row in original]
    per_kind = defaultdict(Counter)
    fields = {section: Counter() for section in ("row", "window", "observation")}
    nodes_by_incident = defaultdict(set)
    node_names = set()
    topology = []
    edges = set()
    relation_summary = Counter()
    configured_windows = Counter()
    for row in rows:
        fields["row"].update(row.keys())
        incident = (row["source_bundle"], row["source_file"], row["group_id"])
        kind = per_kind[row["target_entity_class"]]
        kind["rows"] += 1
        totals = Counter()
        for window, snapshot in enumerate(row["windows"]):
            fields["window"].update(snapshot.keys())
            nodes_by_incident[incident].update(snapshot["telemetry_by_entity"])
            for entry in snapshot["telemetry_by_entity"].values():
                fields["observation"].update(entry.keys())
                path = entry.get("source_locator") or ""
                match = RESOURCE.fullmatch(path) or NS.fullmatch(path)
                if match:
                    node_names.add(match["name"])
                if NS.fullmatch(path):
                    configured_windows["namespace_object_observations"] += 1
                if RESOURCE.fullmatch(path):
                    configured_windows["namespaced_resource_observations"] += 1
                if VOLUME.fullmatch(path):
                    configured_windows["nested_volume_observations"] += 1
            for source, target, relation in snapshot_edges(snapshot):
                topology.append([*row_key(row), window, source, target, relation, snapshot["cutoff"],
                                 row["source_sha256"], TIER])
                totals[relation] += 1
                kind[f"target_incident_{relation}"] += row["target_entity_id"] in (source, target)
                edges.add((incident, source, target, relation))
                relation_summary[relation] += 1
        kind["rows_with_any_edge"] += bool(totals)
        for relation, count in totals.items():
            kind[f"graph_edge_instances_{relation}"] += count

    root = ROOT / "data/processed"
    expected_groups = {key[2] for key in nodes_by_incident}
    expected_nodes = set.union(*nodes_by_incident.values())
    tier_b = {}
    for version in range(5, 9):
        folder = root / f"gnn0-dev-tensors-v{version}"
        group_stats, group_nodes = line_matches(folder, "groups.parquet", "group_id", "entity_id",
                                               expected_groups, expected_nodes, node_names)
        edge_stats, _ = line_matches(folder, "graph-edges.parquet", None, "source_entity_id",
                                     expected_groups, expected_nodes, node_names)
        target_stats, _ = line_matches(folder, "graph-edges.parquet", None, "target_entity_id",
                                       expected_groups, expected_nodes, node_names)
        tier_b[folder.name] = {"group": group_stats, "edge_source": edge_stats, "edge_target": target_stats,
                               "complete_incident_node_sets": len(equivalent_incident_nodes(group_nodes, nodes_by_incident))}
    folder = root / "unified-v8"
    entity_stats, group_nodes = line_matches(folder, "entities.parquet", "collection_group_id", "entity_id",
                                            expected_groups, expected_nodes, node_names)
    split_stats, _ = line_matches(folder, "splits.parquet", "group_id", "capture_id",
                                  expected_groups, expected_nodes, node_names)
    tier_b[folder.name] = {"group": entity_stats, "split": split_stats,
                           "complete_incident_node_sets": len(equivalent_incident_nodes(group_nodes, nodes_by_incident))}
    folder = root / "gnn12-full-cohort-v1"
    group_stats, _ = line_matches(folder, "incident-groups.parquet", "group_id", "incident_id",
                                 expected_groups, expected_nodes, node_names)
    node_stats, group_nodes = line_matches(folder, "gnn2-candidate-feature-support.parquet", "group_id", "entity_id",
                                          expected_groups, expected_nodes, node_names)
    tier_b[folder.name] = {"group": group_stats, "nodes": node_stats,
                           "complete_incident_node_sets": len(equivalent_incident_nodes(group_nodes, nodes_by_incident))}
    OUT.mkdir(parents=True, exist_ok=True)
    edge_file = OUT / "derived_edges.csv"
    with edge_file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "group_id", "target_entity_id", "prediction_time", "window", "source_uid",
                         "target_uid", "relation", "cutoff", "trace_sha256_claim", "graph_provenance"])
        writer.writerows(topology)
    report = {
        "preregistered_sha256": prereg, "development_sha256": protocol["partition_sha256"]["dev/entity-histories.jsonl"],
        "development_rows": len(rows), "families": len({family(row["source_bundle"]) for row in rows}),
        "incident_keys": len(nodes_by_incident), "node_uids": len(expected_nodes),
        "route_1": {"fields": fields, "locator_observations": configured_windows, "per_kind": per_kind,
                    "row_window_edge_occurrences": relation_summary,
                    "unique_incident_edges": dict(Counter(edge[3] for edge in edges)),
                    "covered_rows": sum(v["rows_with_any_edge"] for v in per_kind.values()),
                    "covered_incidents": len({incident for incident, *_ in edges}),
                    "edge_sha256": sha(edge_file.read_bytes()), "graph_provenance": TIER},
        "route_2": tier_b,
    }
    (OUT / "topology_audit.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps({k: v for k, v in report["route_1"].items() if k != "per_kind"}, indent=2))
    print("Tier B complete incident sets:", {k: v["complete_incident_node_sets"] for k, v in tier_b.items()})


if __name__ == "__main__":
    main()
