"""Count exact-UID joint probes that are actually available before each model window."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gnn1_precutoff_telemetry import joint_probe_at  # noqa: E402
from train_gnn1_dynamic_reviewed import rows_key  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.dataset / "report.json").read_bytes())
    histories = {}
    with (args.dataset / "entity-histories.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            histories[rows_key(item)] = item
    review = {}
    with (args.dataset / "label-review.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            review[rows_key(row)] = row
    if set(histories) != set(review):
        raise SystemExit("History and review identities differ")

    source_cache, counts = {}, Counter()
    root = (ROOT / "results").resolve()
    for key, item in histories.items():
        row = review[key]
        if row["target_entity_class"] not in ("Gateway", "Ingress", "NetworkPolicy", "Namespace"):
            continue
        bundle = (root / row["source_bundle"]).resolve()
        if bundle.parent != root:
            raise SystemExit("Source bundle escapes results/")
        cache_key = (row["source_bundle"], row["source_file"])
        if cache_key not in source_cache:
            path = (bundle / row["source_file"]).resolve()
            if path.parent != bundle:
                raise SystemExit("Evidence path escapes source bundle")
            blob = path.read_bytes()
            if hashlib.sha256(blob).hexdigest() != row["source_sha256"]:
                raise SystemExit("Source evidence checksum mismatch")
            source_cache[cache_key] = json.loads(blob)
        trace = source_cache[cache_key]
        status = "missing"
        for window in item["windows"]:
            state = joint_probe_at(trace, item, float(window["cutoff"]))
            label = "missing" if state is None else ("healthy" if state else "fault")
            counts[(row["target_entity_class"], row["split"], row["proposed_label"], label)] += 1
            if state is not None:
                status = "observed"
        counts[(row["target_entity_class"], row["split"], row["proposed_label"], "records_with_probe_" + status)] += 1

    items = [
        {"target_entity_class": cls, "split": split, "label": label,
         "probe_state": state, "count": count}
        for (cls, split, label, state), count in sorted(counts.items())
    ]
    output = {
        "dataset": args.dataset.name,
        "history_sha256": report["history_sha256"],
        "test_materialized": False,
        "probe_state_counts_by_class_split_label": items,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
