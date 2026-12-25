"""Audit whether downstream-research data can support propagation-aware GNN2."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow.parquet as pq


DEFAULT_DATA = Path("data/processed/downstream-research-v1")
DEFAULT_OUTPUT = Path("results/gnn2-propagation-readiness-v1/readiness.json")
SPLITS = ("train", "validation")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_readiness_audit(
    candidates: Sequence[Mapping[str, Any]],
    targets: Sequence[Mapping[str, Any]],
    relation_events: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    input_sha256: Mapping[str, str],
) -> dict[str, Any]:
    for row in candidates:
        if row.get("split") not in SPLITS or not row.get("entity_id"):
            raise ValueError("Candidate rows require an allowed split and exact entity ID")
    for row in relation_events:
        if row.get("split") not in SPLITS:
            raise ValueError("Relation rows must be Train/Validation-only")

    candidate_pairs = {
        (str(row["incident_id"]), str(row["entity_id"])) for row in candidates
    }
    coverage: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        split_candidates = [row for row in candidates if row["split"] == split]
        split_edges = [row for row in relation_events if row["split"] == split]
        candidate_ids = {str(row["entity_id"]) for row in split_candidates}
        endpoint_ids = {
            str(endpoint)
            for row in split_edges
            for endpoint in (row["source_entity_id"], row["target_entity_id"])
        }
        coverage[split] = {
            "candidate_rows": len(split_candidates),
            "unique_candidate_entities": len(candidate_ids),
            "relation_event_rows": len(split_edges),
            "unique_relation_endpoints": len(endpoint_ids),
            "exact_candidate_endpoint_overlap": len(candidate_ids & endpoint_ids),
            "candidate_touching_relation_rows": sum(
                row["source_entity_id"] in candidate_ids
                or row["target_entity_id"] in candidate_ids
                for row in split_edges
            ),
            "candidate_to_candidate_relation_rows": sum(
                row["source_entity_id"] in candidate_ids
                and row["target_entity_id"] in candidate_ids
                for row in split_edges
            ),
        }

    verification_counts = Counter(
        str(row.get("verification_status", "missing")) for row in targets
    )
    exact_target_candidate_pairs = sum(
        (str(row["incident_id"]), str(row["entity_id"])) in candidate_pairs
        for row in targets
    )
    blockers = []
    if not any(
        coverage[split]["exact_candidate_endpoint_overlap"] > 0
        for split in SPLITS
    ):
        blockers.append(
            "No exact GNN2 candidate entity IDs occur as relation-event endpoints."
        )
    if not any(
        coverage[split]["candidate_touching_relation_rows"] > 0
        for split in SPLITS
    ):
        blockers.append("No relation-event rows touch a GNN2 candidate.")
    if not targets or verification_counts.get("verified", 0) != len(targets):
        blockers.append("Root targets are not all independently verified.")
    test_access = str(manifest.get("test_access", ""))
    if "no Test" not in test_access:
        blockers.append("The source manifest does not confirm Test exclusion.")

    return {
        "artifact": "GNN2 propagation data-readiness audit",
        "status": "BLOCKED" if blockers else "REVIEW_REQUIRED",
        "training_authorized": False,
        "training_authorization_note": (
            "This preflight does not validate incident-scoped edge lineage, "
            "cutoff-safe propagation paths, or adjudicated root labels."
        ),
        "blockers": blockers,
        "split_coverage": coverage,
        "root_target_coverage": {
            "rows": len(targets),
            "verification_status_counts": dict(sorted(verification_counts.items())),
            "exact_incident_entity_candidate_pairs": exact_target_candidate_pairs,
        },
        "relation_time_basis_counts": dict(
            sorted(
                Counter(
                    str(row.get("time_basis", "missing"))
                    for row in relation_events
                ).items()
            )
        ),
        "source_manifest_test_access": test_access,
        "input_sha256": dict(input_sha256),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    candidate_path = args.data_dir / "gnn2-candidates.parquet"
    target_path = args.data_dir / "gnn2-weak-targets.parquet"
    relation_path = args.data_dir / "kg-relation-events.parquet"
    manifest_path = args.data_dir / "manifest-research.json"
    inputs = {
        path.name: sha256(path)
        for path in (candidate_path, target_path, relation_path, manifest_path)
    }
    audit = build_readiness_audit(
        candidates=pq.read_table(candidate_path).to_pylist(),
        targets=pq.read_table(target_path).to_pylist(),
        relation_events=pq.read_table(relation_path).to_pylist(),
        manifest=json.loads(manifest_path.read_text(encoding="utf-8")),
        input_sha256=inputs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
