"""Extend the feature census with verified development transport bundles."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def update(rows, bundles):
    indexed = {row["entity_class"]: row for row in rows}
    if len(indexed) != len(rows) or len(indexed) != 27:
        raise ValueError("Expected the 27-class feature census")
    for bundle in bundles:
        manifest = json.loads((bundle / "manifest.json").read_bytes())
        if manifest["training_authorized"] is not False or manifest["test_materialized"] is not False:
            raise ValueError("Expected pending development features")
        payload = (bundle / "runtime-features.jsonl").read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest["output_sha256"]:
            raise ValueError("Runtime features checksum mismatch")
        decisions = list(map(json.loads, payload.splitlines()))
        counts = Counter()
        groups = defaultdict(set)
        group_splits = {}
        for item in decisions:
            cls, split, group = item["entity_class"], item["split"], item["group_id"]
            if (
                cls not in indexed or cls not in manifest["classes"] or split not in ("train", "validation")
                or group_splits.setdefault(group, split) != split
            ):
                raise ValueError("Invalid class or split in runtime bundle")
            if len(item["measurements"]) != 3 or any(
                sample["available_at"] >= item["prediction_time"] for sample in item["measurements"]
            ):
                raise ValueError("Missing three cutoff-safe measurements")
            counts[cls, split] += 1
            groups[cls, split].add(group)
        if len(decisions) != manifest["feature_rows"]:
            raise ValueError("Runtime feature count mismatch")
        for cls in manifest["classes"]:
            row = indexed[cls]
            if any(int(row[f"{split}_verified_feature_windows"]) for split in ("train", "validation")):
                raise ValueError("Runtime input class already has features in the starting census")
            for split in ("train", "validation"):
                group_count = len(groups[cls, split])
                if group_count != manifest["groups_by_split"][split]:
                    raise ValueError("Incomplete class and split coverage in runtime bundle")
                for column, increment in (
                    (f"{split}_verified_feature_windows", counts[cls, split]),
                    (f"{split}_candidate_groups", group_count),
                ):
                    row[column] = str(int(row[column]) + increment)
            if manifest["model_feature_columns"] == ["kubectl_read_seconds"]:
                row["outcome_evidence"] += " | separate measured kubectl read timings"
                row["next_feature_collection"] = (
                    "add resource-specific telemetry beyond kubectl API-read timing and replicate independent groups"
                )
            else:
                row["outcome_evidence"] += " | separate measured transport timings"
                row["next_feature_collection"] = (
                    "replicate transport telemetry across independent groups and separate control scenarios"
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("bundles", type=Path, nargs="+")
    args = parser.parse_args()
    if len(set(path.resolve() for path in args.bundles)) != len(args.bundles):
        raise ValueError("Runtime bundle supplied more than once")
    with args.prior.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        rows = update(list(reader), args.bundles)
        fields = reader.fieldnames
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
