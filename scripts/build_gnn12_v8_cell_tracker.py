"""Track four GNN1 evidence cells per V8 class across sandbox intake bundles."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "results/gnn0-development-v8/config.json"
PROTOCOL = ROOT / "configs/gnn12-sandbox-data-protocol-v1.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    class_config = CONFIG.read_bytes()
    checksum = hashlib.sha256(class_config).hexdigest()
    if checksum != protocol["class_config_sha256"]:
        raise ValueError("V8 class contract changed")
    classes = json.loads(class_config)["class_selection"]["selected_classes"]
    groups = defaultdict(set)
    roots = defaultdict(set)
    group_splits = {}
    splits = ("train", "validation")
    for bundle in args.bundles:
        manifest = json.loads((bundle / "manifest.json").read_bytes())
        if manifest["class_config_sha256"] != checksum or manifest["test_materialized"] is not False:
            raise ValueError("Expected a development-only V8 bundle")
        for task in ("gnn1", "gnn2"):
            filename = f"{task}-candidates.jsonl"
            data = (bundle / filename).read_bytes()
            if hashlib.sha256(data).hexdigest() != manifest["files"][filename]:
                raise ValueError(f"Intake checksum mismatch: {bundle / filename}")
            for row in map(json.loads, data.splitlines()):
                split, group = row["split"], row["group_id"]
                if split not in splits or group_splits.setdefault(group, split) != split:
                    raise ValueError("Group assigned to conflicting or unsupported split")
                if row["review_status"] != "pending_independent_review":
                    raise ValueError("Candidate tracker expects pending independent review")
                if task == "gnn1":
                    if row["entity_class"] not in classes or row["candidate_label"] not in ("normal", "fault"):
                        raise ValueError("Candidate outside the V8 class/target contract")
                    groups[row["entity_class"], split, row["candidate_label"]].add(group)
                else:
                    root = [item for item in row["candidate_entities"]
                            if item["entity_id"] == row["candidate_root_id"]]
                    if len(root) != 1 or root[0]["entity_class"] not in classes:
                        raise ValueError("Root candidate must resolve to one exact V8 entity")
                    roots[root[0]["entity_class"], split].add(group)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["entity_class", "split", "target", "candidate_groups",
                         "reviewed_groups", "minimum_reviewed_groups", "remaining_reviewed_groups",
                         "gnn2_root_candidate_groups_in_class_split"])
        for name in classes:
            for split in splits:
                floor = protocol[f"minimum_full_cohort_reviewed_groups_per_{split}_cell"]
                for target in ("normal", "fault"):
                    writer.writerow([name, split, target, len(groups[name, split, target]),
                                     0, floor, floor, len(roots[name, split])])


if __name__ == "__main__":
    main()
