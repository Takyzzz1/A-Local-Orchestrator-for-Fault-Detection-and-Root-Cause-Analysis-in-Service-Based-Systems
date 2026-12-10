"""Audit whether exact source object kinds are available in the frozen GNN0 DKG cohort.

This is a type-resolution coverage audit, not a model accuracy result. It checks
the exact target UID in each cutoff-scoped source frame and never uses the class
label as an input to a classifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from train_gnn0_dkg_structural_adapter import pointer_get

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
DEFAULT_OUTPUT = DEFAULT_DATASET / "runs/gnn0-source-type-coverage-v1.json"
ALIASES = {"Service": "KubernetesService"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Immutable output exists: {args.output}")
    report = json.loads((args.dataset / "report.json").read_bytes())
    history_path = args.dataset / "entity-histories.jsonl"
    blob = history_path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != report["history_sha256"] or report["test_materialized"] is not False:
        raise ValueError("History checksum or frozen split contract failed")
    rows = [json.loads(line) for line in blob.splitlines() if line.strip()]
    results_root = (ROOT / "results").resolve()
    manifests = {}
    traces = {}
    by_split = defaultdict(Counter)
    by_class = defaultdict(Counter)
    disagreements = []
    for row in rows:
        bundle_name = row["source_bundle"]
        bundle = (results_root / bundle_name).resolve()
        if bundle.parent != results_root:
            raise ValueError("Source bundle escaped results directory")
        if bundle_name not in manifests:
            manifest_blob = (bundle / "manifest.json").read_bytes()
            if hashlib.sha256(manifest_blob).hexdigest() != report["source_manifests_sha256"][bundle_name]:
                raise ValueError(f"Source manifest hash mismatch: {bundle_name}")
            manifests[bundle_name] = json.loads(manifest_blob)
        key = (bundle_name, row["source_file"])
        if key not in traces:
            trace_path = (bundle / row["source_file"]).resolve()
            if trace_path.parent != bundle or manifests[bundle_name]["files"].get(row["source_file"]) != row["source_sha256"]:
                raise ValueError(f"Source lineage mismatch: {bundle_name}/{row['source_file']}")
            trace_blob = trace_path.read_bytes()
            if hashlib.sha256(trace_blob).hexdigest() != row["source_sha256"]:
                raise ValueError(f"Source record hash mismatch: {bundle_name}/{row['source_file']}")
            traces[key] = json.loads(trace_blob)
        trace = traces[key]
        kinds = []
        for window in row["windows"]:
            frame = pointer_get(trace, window["source_pointer"])
            objects = frame.get("objects", []) if isinstance(frame, dict) else []
            matches = [obj for obj in objects if isinstance(obj, dict) and obj.get("uid") == row["target_entity_id"]]
            if len(matches) > 1:
                raise ValueError("Duplicate exact UID in source frame")
            if matches:
                kind = matches[0].get("kind")
                if isinstance(kind, str) and kind.strip():
                    kinds.append(ALIASES.get(kind.strip(), kind.strip()))
        expected = row["target_entity_class"]
        kind_counts = Counter(kinds)
        exact = kind_counts.get(expected, 0)
        covered = bool(kinds)
        consistent = covered and len(kind_counts) == 1
        matched = exact > 0
        bucket = by_split[row["split"]]
        bucket["rows"] += 1
        bucket["kind_covered"] += int(covered)
        bucket["kind_consistent_across_windows"] += int(consistent)
        bucket["source_kind_matches_label"] += int(matched)
        by_class[expected]["rows"] += 1
        by_class[expected]["kind_covered"] += int(covered)
        by_class[expected]["source_kind_matches_label"] += int(matched)
        if covered and (not matched or not consistent):
            disagreements.append({"split": row["split"], "group_id": row["group_id"],
                                  "target_entity_id": row["target_entity_id"],
                                  "label": expected, "observed_kinds": dict(kind_counts)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "artifact": "GNN0 exact source kind coverage audit",
        "status": "diagnostic_source_type_resolution_not_model_accuracy",
        "history_sha256": report["history_sha256"],
        "dataset_rows": len(rows),
        "by_split": {split: {**counts,
                             "kind_coverage_fraction": counts["kind_covered"] / counts["rows"],
                             "source_kind_match_fraction": counts["source_kind_matches_label"] / counts["rows"]}
                     for split, counts in by_split.items()},
        "by_class": {name: {**counts, "kind_coverage_fraction": counts["kind_covered"] / counts["rows"],
                             "source_kind_match_fraction": counts["source_kind_matches_label"] / counts["rows"]}
                     for name, counts in sorted(by_class.items())},
        "disagreement_examples": disagreements[:100],
        "disagreement_count": len(disagreements),
        "policy": "Use an observed exact kind only as source-type resolution. Do not count it as learned GNN0 accuracy or as an input feature in this closed-set classification benchmark.",
        "test_materialized": False,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "by_split": result["by_split"],
                      "disagreement_count": len(disagreements)}, indent=2))


if __name__ == "__main__":
    main()
