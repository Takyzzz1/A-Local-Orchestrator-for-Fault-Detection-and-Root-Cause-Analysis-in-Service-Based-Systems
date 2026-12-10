"""Build a checksum-bound Train/Validation static-edge graph from GNN0 tensors."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def connectivity_report(node_indices: np.ndarray, edges: list[tuple[int, int]]) -> dict[str, int]:
    if node_indices.size == 0:
        return {
            "nodes": 0, "directed_edges": len(edges),
            "undirected_edges_for_connectivity": 0, "connected_components_undirected": 0,
            "isolated_nodes": 0, "nodes_with_edges": 0, "largest_component_nodes": 0,
        }
    parent = np.arange(int(node_indices.max()) + 1, dtype=np.int64)
    size = np.ones(len(parent), dtype=np.int64)

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = int(parent[value])
        return value

    pairs = {tuple(sorted(pair)) for pair in edges if pair[0] != pair[1]}
    for left, right in pairs:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            if size[root_left] < size[root_right]:
                root_left, root_right = root_right, root_left
            parent[root_right] = root_left
            size[root_left] += size[root_right]
    roots = [find(int(index)) for index in node_indices]
    counts: dict[int, int] = {}
    for root in roots:
        counts[root] = counts.get(root, 0) + 1
    incident = {node for pair in pairs for node in pair}
    return {
        "nodes": int(node_indices.size),
        "directed_edges": len(edges),
        "undirected_edges_for_connectivity": len(pairs),
        "connected_components_undirected": len(counts),
        "isolated_nodes": int(node_indices.size - len(incident)),
        "nodes_with_edges": len(incident),
        "largest_component_nodes": max(counts.values(), default=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite graph artifact: {args.output}")

    manifest_path = args.data / "dataset_manifest.json"
    data_manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not str(data_manifest.get("dataset_id", "")).endswith("-v8"):
        raise ValueError("This builder is scoped to the reviewed GNN0 V8 tensor schema")
    for name in ("features.parquet", "targets.parquet", "groups.parquet", "graph-edges.parquet"):
        expected = data_manifest.get("output_sha256", {}).get(name)
        if not expected or sha256(args.data / name) != expected:
            raise ValueError(f"Tensor checksum mismatch: {name}")

    feature_rows = pq.read_table(
        args.data / "features.parquet", columns=["entity_id", "split"]
    ).to_pylist()
    group_rows = pq.read_table(
        args.data / "groups.parquet", columns=["entity_id", "split", "group_id"]
    ).to_pylist()
    if len(feature_rows) != len(group_rows):
        raise ValueError("Feature and group tensors have different row counts")
    entity_to_index: dict[str, int] = {}
    split_by_entity: dict[str, str] = {}
    group_by_entity: dict[str, str] = {}
    for index, (feature, group) in enumerate(zip(feature_rows, group_rows, strict=True)):
        entity_id = feature["entity_id"]
        if entity_id != group["entity_id"] or feature["split"] != group["split"]:
            raise ValueError("Feature and group row identities do not align")
        if entity_id in entity_to_index:
            raise ValueError("Duplicate GNN0 entity ID")
        if feature["split"] not in {"train", "validation"}:
            raise ValueError("Unexpected split; Test rows are not eligible")
        entity_to_index[entity_id] = index
        split_by_entity[entity_id] = feature["split"]
        group_by_entity[entity_id] = group["group_id"]

    table = pq.read_table(args.data / "graph-edges.parquet")
    edge_rows = table.to_pylist()
    edges_by_split = {"train": [], "validation": []}
    evidence_rows = []
    rejected = 0
    for row in edge_rows:
        source_id, target_id = row["source_entity_id"], row["target_entity_id"]
        source_index = entity_to_index.get(source_id)
        target_index = entity_to_index.get(target_id)
        valid = (
            row["edge_status"] == "declarative_static_candidate"
            and row["relation_type"] == "declares"
            and bool(row["evidence_ids"])
            and row["valid_from_unix_seconds"] is None
            and row["valid_to_unix_seconds"] is None
            and row["both_endpoints_feature_backed"] is True
            and source_index is not None and target_index is not None
            and row["source_index"] == source_index
            and row["target_index"] == target_index
            and split_by_entity[source_id] == row["split"]
            and split_by_entity[target_id] == row["split"]
            and group_by_entity[source_id] == group_by_entity[target_id]
        )
        if not valid:
            rejected += 1
            continue
        edges_by_split[row["split"]].append((source_index, target_index))
        evidence_rows.append({
            "source_entity_id": source_id,
            "target_entity_id": target_id,
            "relation_type": row["relation_type"],
            "split": row["split"],
            "group_id": group_by_entity[source_id],
            "evidence_ids": row["evidence_ids"],
        })

    args.output.mkdir(parents=True)
    node_indices_by_split: dict[str, np.ndarray] = {}
    for split in ("train", "validation"):
        node_indices = np.asarray(
            [index for index, row in enumerate(feature_rows) if row["split"] == split],
            dtype=np.int64,
        )
        node_indices_by_split[split] = node_indices
        edges = np.asarray(edges_by_split[split], dtype=np.int64).reshape(-1, 2).T
        np.savez_compressed(
            args.output / f"{split}-adjacency.npz",
            node_indices=node_indices,
            edge_index=edges,
        )
    evidence_path = args.output / "edge-evidence.jsonl"
    evidence_path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in evidence_rows),
        encoding="utf-8",
    )
    version = data_manifest["dataset_id"].rsplit("-v", 1)[-1]
    report = {
        "artifact_id": f"LogRCA-GNN0-V{version}-static-declarative-graph-v1",
        "status": "development_only",
        "source_tensor_artifact": str(data_manifest["dataset_id"]),
        "source_tensor_manifest_sha256": sha256(manifest_path),
        "test_access": f"none; tensor V{version} contains Train and Validation only",
        "edge_policy": (
            "Only evidence-backed, same-group, same-split static declares relations with exact aligned endpoint IDs "
            "and both feature-backed endpoints; all temporal, unverified and Test rows are excluded."
        ),
        "candidate_relation_rows": len(edge_rows),
        "validated_static_edges": len(evidence_rows),
        "excluded_relation_rows": rejected,
        "validated_static_edges_by_split": {
            split: len(edges_by_split[split]) for split in ("train", "validation")
        },
        "connectivity_by_split": {
            split: connectivity_report(node_indices_by_split[split], edges_by_split[split])
            for split in ("train", "validation")
        },
        "test_materialized": False,
    }
    report_path = args.output / "graph-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    names = ["train-adjacency.npz", "validation-adjacency.npz", "edge-evidence.jsonl", "graph-report.json"]
    graph_manifest = {
        "artifact_id": report["artifact_id"],
        "sha256": {name: sha256(args.output / name) for name in names},
    }
    (args.output / "manifest.json").write_text(
        json.dumps(graph_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": "graph_built",
        "train_nodes": int(sum(row["split"] == "train" for row in feature_rows)),
        "validation_nodes": int(sum(row["split"] == "validation" for row in feature_rows)),
        "train_edges": len(edges_by_split["train"]),
        "validation_edges": len(edges_by_split["validation"]),
        "rejected_candidate_edges": rejected,
        "test_materialized": False,
    }))


if __name__ == "__main__":
    main()
