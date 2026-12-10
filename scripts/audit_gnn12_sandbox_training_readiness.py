"""Evaluate pretraining readiness for the V8 sandbox candidate coverage."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from build_gnn12_v8_cell_tracker import CONFIG, PROTOCOL

SPLITS = ("train", "validation")
TARGETS = ("normal", "fault")


def readiness(rows, classes, protocol):
    keys = [(row["entity_class"], row["split"], row["target"]) for row in rows]
    expected = {(cls, split, target) for cls in classes for split in SPLITS for target in TARGETS}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Coverage must contain all V8 normal/fault Train/Validation cells exactly once")
    indexed = dict(zip(keys, rows))
    roots = {split: {} for split in SPLITS}
    missing = []
    candidate_classes = []
    for entity_class in classes:
        if all(int(indexed[entity_class, split, target]["candidate_groups"]) > 0
               for split in SPLITS for target in TARGETS):
            candidate_classes.append(entity_class)
        for split in SPLITS:
            floor = protocol[f"minimum_full_cohort_reviewed_groups_per_{split}_cell"]
            root_counts = set()
            for target in TARGETS:
                row = indexed[entity_class, split, target]
                if int(row["reviewed_groups"]) != 0:
                    raise ValueError("Sandbox candidate report cannot certify reviewed training records")
                candidates = int(row["candidate_groups"])
                if candidates < 0 or int(row["minimum_reviewed_groups"]) != floor:
                    raise ValueError("Invalid group counts or protocol mismatch")
                missing.append({
                    "entity_class": entity_class, "split": split, "target": target,
                    "candidate_groups": candidates, "reviewed_groups": 0,
                    "required_reviewed_groups": floor,
                    "minimum_additional_candidates": max(floor - candidates, 0),
                })
                root_counts.add(int(row["gnn2_root_candidate_groups_in_class_split"]))
            if len(root_counts) != 1 or min(root_counts) < 0:
                raise ValueError("Inconsistent GNN2 candidate counts")
            roots[split][entity_class] = root_counts.pop()
    return {
        "status": "BLOCKED",
        "training_authorized": False,
        "test_materialized": False,
        "gnn1": {
            "candidate_classes_both_labels_both_splits": candidate_classes,
            "eligible_classes_both_labels_both_splits": [],
            "eligible_records_by_split": dict.fromkeys(SPLITS, 0),
            "missing_class_label_split_cells": missing,
            "minimum_additional_candidate_group_cells_by_split": dict(Counter(
                {split: sum(item["minimum_additional_candidates"] for item in missing if item["split"] == split)
                 for split in SPLITS}
            )),
        },
        "gnn2": {
            "root_candidate_groups_by_class_and_split": roots,
            "eligible_root_incidents_by_split": dict.fromkeys(SPLITS, 0),
            "reviewed_propagation_edges": 0,
            "blocker": "No independently reviewed root cohort and no reviewed cutoff-time propagation edge set",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    config = CONFIG.read_bytes()
    if hashlib.sha256(config).hexdigest() != protocol["class_config_sha256"]:
        raise ValueError("Frozen class contract changed")
    classes = json.loads(config)["class_selection"]["selected_classes"]
    coverage = args.coverage.read_bytes()
    report = readiness(list(csv.DictReader(io.StringIO(coverage.decode("utf-8-sig")))), classes, protocol)
    report.update(coverage_sha256=hashlib.sha256(coverage).hexdigest(),
                  class_config_sha256=protocol["class_config_sha256"])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
