"""Audit graph availability without loading sealed COHORT-26R rows."""

import json
from collections import Counter

import pyarrow.parquet as pq

from evaluate_cohort_26r import load_development, sha
from initialize_cohort_26r import ROOT, RUN, family

OUT = RUN / "PHASE3_GRAPH_GATE.json"


def main():
    prereg, protocol, rows, _ = load_development()
    development = RUN / "phase2b/diagnostics.json"
    prior = json.loads(development.read_text(encoding="utf-8"))
    if prior["preregistered_sha256"] != prereg:
        raise ValueError("Phase 2B lineage inventory uses a different preregistration")

    observed_uids = set()
    node_instances = set()
    windows = 0
    edge_fields = Counter()
    for row in rows:
        incident = (row["source_bundle"], row["source_file"], row["group_id"])
        for snapshot in row["windows"]:
            windows += 1
            observed_uids.update(snapshot["telemetry_by_entity"])
            node_instances.update((incident, uid) for uid in snapshot["telemetry_by_entity"])
            edge_fields.update(set(snapshot) - {"cutoff", "source_pointer", "telemetry_by_entity"})

    datasets = {}
    root = ROOT / "data/processed"
    for path in sorted(root.rglob("*.parquet")):
        if path.name not in {"relations.parquet", "graph-edges.parquet", "gnn2-candidates.parquet",
                             "kg-relation-events.parquet", "kg-snapshots.parquet"}:
            continue
        table = pq.ParquetFile(path)
        endpoints = [name for name in ("source_entity_id", "target_entity_id", "entity_id")
                     if name in table.schema_arrow.names]
        hits = dict.fromkeys(endpoints, 0)
        if endpoints:
            for batch in table.iter_batches(columns=endpoints, batch_size=65536):
                for index, name in enumerate(endpoints):
                    hits[name] += sum(uid in observed_uids for uid in batch.column(index).to_pylist())
        rel = path.relative_to(ROOT).as_posix()
        datasets[rel] = {"rows": table.metadata.num_rows, "exact_dev_uid_hits": hits,
                         "phase2b_key_audit": prior["lineage"]["parquet"].get(rel)}
    if edge_fields or any(any(item["exact_dev_uid_hits"].values()) for item in datasets.values()):
        raise RuntimeError("Potential graph lineage found; verify source hash, full key, and cutoff before training")

    report = {
        "preregistered_sha256": prereg,
        "development_history_sha256": protocol["partition_sha256"]["dev/entity-histories.jsonl"],
        "phase2b_lineage_source_sha256": sha(development.read_bytes()),
        "development_rows": len(rows),
        "development_families": len({family(row["source_bundle"]) for row in rows}),
        "telemetry_windows": windows,
        "target_entity_uids": len({row["target_entity_id"] for row in rows}),
        "observed_entity_uids": len(observed_uids),
        "incident_scoped_observed_nodes": len(node_instances),
        "incident_source_keys": len({incident for incident, _ in node_instances}),
        "verified_dkg_edges": 0,
        "development_rows_with_verified_graph": 0,
        "native_snapshot_edge_fields": dict(edge_fields),
        "scanned_relation_and_candidate_tables": datasets,
        "architecture": "torch_geometric.nn.GATv2Conv",
        "phase2_telemetry": "diagnostic references only; excluded from the main P0 table",
        "experiments": dict.fromkeys(("P0 GNN0", "P0 GNN1", "GNN2", "GNN-P", "GNN3",
                                     "graph overfit", "graph normalization", "graph vs edge-free",
                                     "ASHA", "P2 Joint", "P3 Late Fusion"), "NOT RUN"),
    }
    OUT.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps({k: v for k, v in report.items() if k != "scanned_relation_and_candidate_tables"}, indent=2))
    print(f"Tables checked: {len(datasets)}")


if __name__ == "__main__":
    main()
