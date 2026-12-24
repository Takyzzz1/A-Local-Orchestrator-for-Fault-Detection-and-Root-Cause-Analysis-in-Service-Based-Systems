"""Export the processed-only repository graph as a separate tier-C cohort."""

import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from evaluate_cohort_26r import load_development, sha
from initialize_cohort_26r import ROOT, RUN

OUT = ROOT / "results/gnn012-common-dkg-26r2-v1"
SOURCE = ROOT / "data/processed/gnn0-dev-tensors-v8"
TIER = "tier-C"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, indent=2) + "\n").encode())


def main():
    old_sha, original, old, _ = load_development()
    if (RUN / "preregistered-v2.json").exists():
        raise FileExistsError("v2 is already frozen")
    source = json.loads((SOURCE / "dataset_manifest.json").read_text())
    for name, expected in source["output_sha256"].items():
        if name in {"features.parquet", "targets.parquet", "groups.parquet", "graph-edges.parquet"}:
            if digest(SOURCE / name) != expected:
                raise ValueError(f"Tensor hash mismatch: {name}")
    edges_path = OUT / "processed-dkg/edge-evidence.jsonl"
    graph = json.loads((OUT / "processed-dkg/manifest.json").read_text())
    if digest(edges_path) != graph["sha256"]["edge-evidence.jsonl"]:
        raise ValueError("Derived edge hash mismatch")
    edges = [dict(json.loads(line), graph_provenance=TIER) for line in edges_path.read_text().splitlines()]
    groups = Counter(edge["group_id"] for edge in edges)
    if not groups:
        raise ValueError("No accepted edges")
    node_groups = {r["entity_id"]: r for r in pq.read_table(SOURCE / "groups.parquet").to_pylist()
                   if r["group_id"] in groups and r["split"] in {"train", "validation"}}
    targets = {r["entity_id"]: r["class_name"]
               for r in pq.read_table(SOURCE / "targets.parquet", columns=["entity_id", "class_name"]).to_pylist()
               if r["entity_id"] in node_groups}
    names = json.loads((SOURCE / "feature-spec.json").read_text())["feature_names"]
    # Allowlist numeric shape counts, excluding raw kind, text, names and label columns.
    columns = [i for i, name in enumerate(names)
               if name.startswith(("observation.manifest_", "observation.metadata_"))]
    records = []
    old_uids = {uid for row in old for window in row["windows"] for uid in window["telemetry_by_entity"]}
    old_groups = {row["group_id"] for row in old}
    for batch in pq.ParquetFile(SOURCE / "features.parquet").iter_batches(batch_size=8192,
            columns=["entity_id", "split", "feature_values", "feature_value_mask"]):
        for row in batch.to_pylist():
            uid = row["entity_id"]
            if uid not in node_groups:
                continue
            info = node_groups[uid]
            if row["split"] != info["split"]:
                raise ValueError("Tensor splits disagree")
            kind = targets[uid]
            records.append({"entity_id": uid, "repository_family": info["group_id"], "legacy_split": row["split"],
                            "kind": kind, "label_source": "source-declared-kind", "graph_provenance": TIER,
                            "values": [row["feature_values"][i] if row["feature_value_mask"][i] else 0.0 for i in columns],
                            "mask": [row["feature_value_mask"][i] for i in columns]})
    if len(records) != len(node_groups):
        raise ValueError("Graph node index fails to align")
    if set(node_groups) & old_uids or set(groups) & old_groups:
        raise ValueError("Potential cross-cohort match requires full-key review")
    # Repository hashes are independent source groups from the original adapter.
    # Hold out 20% of repository families by fixed salted SHA order.
    ordered = sorted(groups, key=lambda key: sha(("1305:" + key).encode()))
    sealed = set(ordered[:round(len(ordered) * 0.2)])
    dev = set(ordered) - sealed
    summary = {}
    hashes = {}
    for name, partition in (("dev", dev), ("sealed", sealed)):
        selected = [r for r in records if r["repository_family"] in partition]
        rels = [edge for edge in edges if edge["group_id"] in partition]
        folder = OUT / name
        folder.mkdir()
        pq.write_table(pa.Table.from_pylist(selected), folder / "nodes.parquet")
        pq.write_table(pa.Table.from_pylist(rels), folder / "edges.parquet")
        keys = folder / "keys.jsonl"
        keys.write_bytes("".join(json.dumps([r["repository_family"], r["entity_id"]]) + "\n"
                                 for r in sorted(selected, key=lambda r: r["entity_id"])).encode())
        for file in folder.iterdir():
            hashes[file.relative_to(OUT).as_posix()] = digest(file)
        summary[name] = {"rows": len(selected), "repository_families": len(partition), "edges": len(rels)}
    counts = Counter(r["kind"] for r in records)
    report = {
        "cohort": "COHORT-26R2", "graph_provenance": TIER, "built_at": datetime.now().astimezone().isoformat(),
        "rows": len(records), "repository_families": len(groups), "edges": len(edges),
        "partitions": summary, "kind_counts": dict(counts),
        "features": [names[i] for i in columns], "source_graph_sha256": digest(edges_path),
        "source_tensor_manifest_sha256": digest(SOURCE / "dataset_manifest.json"),
        "partition_sha256": hashes, "prior_cohort_sha256": original["cohort_sha256"],
        "old_development_key_matches": 0, "old_development_rows_checked": len(old),
        "old_development_node_matches": 0, "old_development_nodes_checked": len(old_uids),
        "label_agreement": None, "unmatched_rebuilt_rows": len(records),
        "full_1400_comparison": "Row-level crosswalk was restricted to the original 1120 development keys to preserve the old holdout.",
        "incident_fault_status": "No cutoff-valid dependency graph matched to the RCAEval phase table; static declarative graphs do not carry fault labels.",
    }
    write_json(OUT / "manifest.json", report)
    write_json(RUN / "PHASE3D_COHORT.json", report)
    manifest_sha = digest(OUT / "manifest.json")
    protocol = {
        "revision": 2, "cohort_manifest_sha256": manifest_sha, "predecessor_sha256": old_sha,
        "reason": "Processed data supplies declarative graph lineage and no exact original development key match; decision made before training.",
        "scope": "Tier-C GNN0 transport/feasibility evidence only. Primary COHORT-26R results and original holdout remain separate.",
        "graph_provenance": TIER,
        "development": {"repository_families": len(dev), "outer": "LOFO by independent source repository",
                        "inner": "GroupKFold by repository, up to three folds",
                        "A1": "Within-cohort closed label space; keep all rows and group by repository.",
                        "label_scope": sorted(counts)},
        "holdout": {"repository_families": len(sealed), "seed": 1305, "manifest_key_sha256": hashes["sealed/keys.jsonl"],
                    "selection": "First 20% of repository families ordered by salted SHA-256",
                    "access": "No use for training, diagnostics or selection; one-time check only on user-authorized frozen configurations."},
        "metrics": original["metrics"], "budget": original["budget"],
        "confidence": original["confidence"], "acceptance": original["acceptance"],
        "fault": "NOT RUN on static 26R2 graph; no aligned fault labels and cutoff-scoped graph.",
    }
    write_json(RUN / "preregistered-v2.json", protocol)
    frozen = digest(RUN / "preregistered-v2.json")
    (RUN / "PREREGISTERED_V2_SHA256.txt").write_bytes(f"{frozen}  preregistered-v2.json\n".encode())
    print(json.dumps({"partitions": summary, "rows": len(records), "edges": len(edges),
                      "manifest_sha256": manifest_sha, "protocol_sha256": frozen}, indent=2))


if __name__ == "__main__":
    main()
