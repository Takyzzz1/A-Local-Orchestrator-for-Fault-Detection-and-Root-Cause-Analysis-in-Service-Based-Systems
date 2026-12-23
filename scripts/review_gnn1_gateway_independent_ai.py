"""Blindly adjudicate the Gateway pilot from frozen, cutoff-safe HTTP witnesses."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


REVIEWER_ID = "Codex AI independent evidence review"


def resolve_pointer(value, pointer):
    current = value
    for token in pointer.lstrip("/").split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        current = current[int(token)] if isinstance(current, list) else current[token]
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    root = Path(__file__).resolve().parents[1]
    results = (root / "results").resolve()
    if dataset.parent != results:
        raise SystemExit("Dataset must be a direct child of results/")
    report = json.loads((dataset / "report.json").read_bytes())
    raw = (dataset / "label-review.csv").read_bytes()
    with (dataset / "label-review.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
        fields = list(rows[0]) if rows else []
    required = {"split", "group_id", "target_entity_id", "target_entity_class", "prediction_time",
                "proposed_label", "source_bundle", "source_file", "source_sha256", "label_pointer",
                "independent_review", "reviewer_id", "reviewed_at", "decision", "review_evidence"}
    if not required.issubset(fields) or not rows:
        raise SystemExit("Unexpected or empty review schema")

    reviewed_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    counts = defaultdict(int)
    groups = defaultdict(set)
    mismatches = []
    cache = {}
    for row in rows:
        if row["target_entity_class"] != "Gateway":
            continue
        counts["gateway_candidates"] += 1
        bundle_name = row["source_bundle"]
        bundle = (results / bundle_name).resolve()
        if bundle.parent != results:
            raise SystemExit(f"Source bundle escapes results/: {bundle_name}")
        if bundle_name not in cache:
            manifest_raw = (bundle / "manifest.json").read_bytes()
            expected = report.get("source_manifests_sha256", {}).get(bundle_name)
            if not expected or hashlib.sha256(manifest_raw).hexdigest() != expected:
                raise SystemExit(f"Source manifest checksum mismatch: {bundle_name}")
            cache[bundle_name] = json.loads(manifest_raw)
        manifest = cache[bundle_name]
        filename = row["source_file"]
        if manifest.get("files", {}).get(filename) != row["source_sha256"]:
            raise SystemExit(f"Frozen manifest does not match source file: {bundle_name}/{filename}")
        source = (bundle / filename).resolve()
        if source.parent != bundle:
            raise SystemExit("Evidence path escapes its source bundle")
        source_raw = source.read_bytes()
        if hashlib.sha256(source_raw).hexdigest() != row["source_sha256"]:
            raise SystemExit(f"Evidence checksum mismatch: {bundle_name}/{filename}")
        trace = json.loads(source_raw)
        if (trace.get("split"), trace.get("group_id")) != (row["split"], row["group_id"]):
            raise SystemExit(f"Exact split/group mismatch: {bundle_name}/{filename}")
        witness = resolve_pointer(trace, row["label_pointer"])
        cutoff = float(row["prediction_time"])
        observed = float(witness["observed_at"])
        available = float(witness["available_at"])
        direct = witness.get("direct_status")
        routed = witness.get("routed_status")

        # Decide from the frozen witness first; compare with the proposal only after.
        evidence_label = None
        if (witness.get("uid") == row["target_entity_id"]
                and witness.get("class") == "Gateway"
                and float(witness.get("prediction_time", float("nan"))) == cutoff
                and observed <= available < cutoff
                and direct == 200 and routed == 200):
            evidence_label = "normal"
        elif (witness.get("uid") == row["target_entity_id"]
              and witness.get("class") == "Gateway"
              and float(witness.get("prediction_time", float("nan"))) == cutoff
              and observed <= available < cutoff
              and direct == 200 and isinstance(routed, int) and 400 <= routed <= 599):
            evidence_label = "fault"

        evidence = (f"{bundle_name}/{filename}#{row['label_pointer']}; exact Gateway UID; "
                    f"direct HTTP {direct}; routed HTTP {routed}; observed_at={observed}; "
                    f"available_at={available} < prediction_time={cutoff}; "
                    "label independently derived from the captured direct/routed probe pair")
        row["reviewer_id"] = REVIEWER_ID
        row["reviewed_at"] = reviewed_at
        row["review_evidence"] = evidence
        if evidence_label == row["proposed_label"]:
            row["independent_review"] = "approved"
            row["decision"] = "approve"
            counts["approved"] += 1
            groups[(row["split"], evidence_label)].add(row["group_id"])
        else:
            row["independent_review"] = "rejected"
            row["decision"] = "reject"
            counts["rejected_or_unresolved"] += 1
            if evidence_label != row["proposed_label"]:
                mismatches.append({"group_id": row["group_id"], "split": row["split"],
                                   "uid": row["target_entity_id"], "proposed": row["proposed_label"],
                                   "independent_evidence_label": evidence_label,
                                   "pointer": row["label_pointer"]})

    if counts["gateway_candidates"] == 0:
        raise SystemExit("No Gateway rows found")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "label-review.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    coverage = {f"{split}:{label}": len(groups[(split, label)])
                for split in ("train", "validation") for label in ("normal", "fault")}
    (args.output / "review-report.json").write_text(json.dumps({
        "reviewer_id": REVIEWER_ID,
        "review_scope": "Gateway only; independent label derived from frozen exact-UID direct/routed HTTP witness",
        "dataset": dataset.name,
        "dataset_review_sha256": hashlib.sha256(raw).hexdigest(),
        "test_materialized": False,
        "gateway_candidates": counts["gateway_candidates"],
        "approved": counts["approved"],
        "rejected_or_unresolved": counts["rejected_or_unresolved"],
        "approved_groups_by_split_label": coverage,
        "pilot_floors": {"train": 3, "validation": 2},
        "full_cohort_floors": {"train": 20, "validation": 10},
        "mismatches": mismatches,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
