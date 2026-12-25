"""Recover declared numeric shape features masked out of the legacy tensors."""

import json
import math

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from build_cohort_26r2_processed import OUT, ROOT, RUN, digest, write_json
from evaluate_cohort_gatv2 import read_26r2

PATCH = RUN / "PREREGISTERED_V2_FEATURES.json"
PATCH_HASH = RUN / "PREREGISTERED_V2_FEATURES_SHA256.txt"


def build():
    if PATCH.exists():
        raise FileExistsError("Feature amendment is already locked")
    source = ROOT / "data/processed/unified-v8"
    development = OUT / "dev/nodes.parquet"
    manifest = json.loads((OUT / "manifest.json").read_text())
    if digest(development) != manifest["partition_sha256"]["dev/nodes.parquet"]:
        raise ValueError("Development node table changed")
    obs = source / "observations.parquet"
    source_manifest = json.loads((source / "dataset_manifest.json").read_text())
    if digest(obs) != source_manifest["sha256"]["observations.parquet"]:
        raise ValueError("Unified observations checksum mismatch")
    nodes = pq.read_table(development).to_pylist()
    node_map = {r["entity_id"]: r for r in nodes}
    if any(any(row["mask"]) for row in nodes):
        raise ValueError("This amendment only repairs the verified all-missing tensor")
    observations = pq.read_table(obs, columns=["entity_id", "collection_group_id", "values", "observation_mask"],
                                 filters=[("signal_kind", "=", "declarative_manifest_structure"),
                                          ("entity_id", "in", list(node_map))]).to_pylist()
    channels = [name.removeprefix("observation.") for name in manifest["features"]]
    exact = {}
    for obs_row in observations:
        uid = obs_row["entity_id"]
        if obs_row["collection_group_id"] != node_map[uid]["repository_family"]:
            raise ValueError("Observation repository ID mismatch")
        values = dict(obs_row["values"])
        masks = dict(obs_row["observation_mask"])
        observed = [masks.get(k) == "observed" and type(values.get(k)) in (float, int)
                    and math.isfinite(values[k]) for k in channels]
        record = {"entity_id": uid, "values": [values[k] if ok else 0.0 for k, ok in zip(channels, observed)],
                  "mask": observed}
        if uid in exact and exact[uid] != record:
            raise ValueError("Conflicting manifest structure for one exact UID")
        exact[uid] = record
    artifact = OUT / "dev/recovered-shape.parquet"
    filled = [exact.get(row["entity_id"], {"entity_id": row["entity_id"], "values": row["values"],
                                          "mask": row["mask"]}) for row in nodes]
    if not any(any(row["mask"]) for row in filled):
        raise ValueError("No exact processed shape data recovered")
    pq.write_table(pa.Table.from_pylist(filled), artifact)
    report = {"reason": "Integrity repair: every allowlisted legacy tensor feature slot was missing in development.",
              "graph_provenance": "tier-C", "predecessor_sha256": digest(RUN / "preregistered-v2.json"),
              "development_feature_sha256": digest(artifact), "unified_observations_sha256": digest(obs),
              "features": manifest["features"], "dev_rows": len(filled),
              "rows_with_observed_value": sum(any(row["mask"]) for row in filled),
              "holdout_unchanged": True,
              "holdout_transform": "At authorized evaluation use the identical exact UID and repository join against the same unified observation checksum."}
    write_json(PATCH, report)
    PATCH_HASH.write_bytes(f"{digest(PATCH)}  {PATCH.name}\n".encode())
    print(json.dumps(report, indent=2))


def read_repaired_26r2():
    records, classes = read_26r2()
    if digest(PATCH) != PATCH_HASH.read_text().split()[0]:
        raise ValueError("Locked amendment hash mismatch")
    protocol = json.loads(PATCH.read_text())
    if protocol["predecessor_sha256"] != digest(RUN / "preregistered-v2.json"):
        raise ValueError("Original v2 scope changed")
    artifact = OUT / "dev/recovered-shape.parquet"
    if digest(artifact) != protocol["development_feature_sha256"]:
        raise ValueError("Recovered inputs hash mismatch")
    features = {r["entity_id"]: r for r in pq.read_table(artifact).to_pylist()}
    groups = {}
    for row in pq.read_table(OUT / "dev/nodes.parquet", columns=["entity_id", "repository_family"]).to_pylist():
        groups.setdefault(row["repository_family"], []).append(row["entity_id"])
    result = []
    for name, history, labels in records:
        frame, = history
        ids = groups[name]
        matrix = torch.tensor([features[uid]["values"] + features[uid]["mask"] for uid in ids], dtype=torch.float32)
        result.append((name, (type(frame)(matrix, frame.edge_index, frame.target_rows),), labels))
    return result, classes


if __name__ == "__main__":
    build()
