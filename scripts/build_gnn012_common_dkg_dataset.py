"""Create one immutable, split-preserving dataset package for the GNN0→DKG→GNN1→GNN2 run."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/gnn1-v8-joint-telemetry-histories-v15"
OUTPUT = ROOT / "results/gnn012-common-dkg-26-v1"
KEY = ("split", "group_id", "target_entity_id", "target_entity_class", "prediction_time",
       "source_bundle", "source_file", "source_sha256")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Immutable output already exists: {OUTPUT}")
    report = json.loads((SOURCE / "report.json").read_bytes())
    if report.get("test_materialized") is not False or report.get("status") != "histories_aligned_labels_pending_independent_review":
        raise ValueError("Expected the frozen Train/Validation-only 26-class DKG histories with pending review")
    history_path, labels_path = SOURCE / "entity-histories.jsonl", SOURCE / "label-review.csv"
    history_blob, labels_blob = history_path.read_bytes(), labels_path.read_bytes()
    if hashlib.sha256(history_blob).hexdigest() != report.get("history_sha256"):
        raise ValueError("History checksum differs from source report")
    items = [json.loads(line) for line in history_blob.splitlines() if line.strip()]
    if len(items) != 1400 or set(item["target_entity_class"] for item in items) != set(report["classes"]):
        raise ValueError("Expected exact 1,400-row cohort covering the frozen 26 classes")
    history_keys = {tuple(str(item[field]) for field in KEY) for item in items}
    if len(history_keys) != len(items):
        raise ValueError("Duplicate history identity")
    split_groups: dict[str, set[str]] = {"train": set(), "validation": set()}
    split_entities: dict[str, set[str]] = {"train": set(), "validation": set()}
    for item in items:
        split = item["split"]
        if split not in split_groups or len(item.get("windows", [])) != 3:
            raise ValueError("Unexpected split or temporal window count")
        split_groups[split].add(item["group_id"])
        split_entities[split].add(item["target_entity_id"])
    if split_groups["train"] & split_groups["validation"] or split_entities["train"] & split_entities["validation"]:
        raise ValueError("Train/Validation group or entity leakage")
    with labels_path.open(newline="", encoding="utf-8-sig") as stream:
        labels = list(csv.DictReader(stream))
    label_keys = {tuple(str(row[field]) for field in KEY) for row in labels}
    if len(labels) != len(items) or label_keys != history_keys:
        raise ValueError("Proposal labels do not exactly match shared history identities")
    if any(row["independent_review"] != "pending" for row in labels):
        raise ValueError("Source cohort changed: expected pending labels; preserve review status")

    OUTPUT.mkdir(parents=True)
    for name in ("entity-histories.jsonl", "label-review.csv", "report.json"):
        shutil.copy2(SOURCE / name, OUTPUT / name)
    manifest = {
        "artifact": "LogRCA shared DKG dataset for GNN0-DKG-GNN1-GNN2",
        "schema_version": "gnn012-common-dkg-26-v1",
        "parent_dataset": SOURCE.relative_to(ROOT).as_posix(),
        "test_materialized": False,
        "class_scope": report["classes"],
        "host_status": "excluded_insufficient_evidence",
        "rows_by_split": dict(Counter(item["split"] for item in items)),
        "groups_by_split": {split: len(groups) for split, groups in split_groups.items()},
        "shared_keys": ["target_entity_id", "group_id", "split", "prediction_time"],
        "task_targets": {
            "gnn0": "source DKG target_entity_class (entity class only)",
            "gnn1": "phase-derived normal/fault proposal; source witness exists but independent review is pending",
            "gnn2": "sandbox injection target proxy; causal review is pending",
        },
        "feature_views": {
            "gnn0": "3-window, seven-channel own-entity telemetry with log1p values and masks",
            "gnn1": "cutoff-scoped temporal DKG histories and masks",
            "gnn2": "incident candidate features, DKG evidence and GNN1 scores with group-OOF lineage",
        },
        "label_policy": "Do not promote proxy labels to authoritative labels. This package permits development-proxy experiments only.",
        "source_manifests_sha256": report["source_manifests_sha256"],
        "sha256": {name: sha(OUTPUT / name) for name in ("entity-histories.jsonl", "label-review.csv", "report.json")},
    }
    (OUTPUT / "shared-dataset-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "rows_by_split": manifest["rows_by_split"],
                      "groups_by_split": manifest["groups_by_split"], "classes": len(report["classes"]),
                      "test_materialized": False, "labels": "pending independent review"}, indent=2))


if __name__ == "__main__":
    main()
