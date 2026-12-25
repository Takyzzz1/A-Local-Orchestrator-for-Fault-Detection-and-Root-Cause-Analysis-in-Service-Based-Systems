"""Blindly review infrastructure labels from exact, frozen pre-cutoff outcome witnesses."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


REVIEWER_ID = "Codex AI independent evidence review"
CLASSES = {"Gateway": "gateway", "Ingress": "ingress",
           "NetworkPolicy": "networkpolicy", "Namespace": "namespace"}


def pointer_get(value, pointer):
    current = value
    for token in pointer.lstrip("/").split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        current = current[int(token)] if isinstance(current, list) else current[token]
    return current


def independently_derive(row, trace, witness):
    cls = row["target_entity_class"]
    phase = row["label_pointer"].strip("/").split("/")[1]
    expected_label = "fault" if phase == "fault" else "normal"
    if phase not in ("normal", "fault", "recovery"):
        return None, "unsupported phase pointer"
    if trace.get("intervention") != CLASSES[cls]:
        return None, "intervention does not match target class"

    prediction = float(row["prediction_time"])
    observed, available = float(witness["observed_at"]), float(witness["available_at"])
    if (witness.get("uid") != row["target_entity_id"] or witness.get("class") != cls
            or float(witness.get("prediction_time", float("nan"))) != prediction
            or not observed <= available < prediction):
        return None, "exact UID/class or cutoff timing failed"

    injection, restore = trace.get("injection", {}), trace.get("restore", {})
    if cls == "Namespace":
        target_uid = witness.get("quota_uid")
    else:
        target_uid = witness.get("uid")
    if (not target_uid or injection.get("target_uid") != target_uid
            or restore.get("target_uid") != target_uid):
        return None, "intervention and restoration do not target the witnessed resource"
    if phase == "normal" and not prediction < float(injection.get("started_at", float("inf"))):
        return None, "normal witness overlaps fault injection"
    if phase == "fault" and not (float(injection.get("finished_at", float("inf"))) < observed
                                  < prediction < float(restore.get("started_at", float("-inf")))):
        return None, "fault witness is outside the intervention interval"
    if phase == "recovery" and not float(restore.get("finished_at", float("inf"))) < observed:
        return None, "recovery witness precedes restoration"

    healthy = expected_label == "normal"
    if cls in ("Gateway", "Ingress"):
        direct, routed = witness.get("direct_status"), witness.get("routed_status")
        valid = direct == 200 and (routed == 200 if healthy else routed in (404, 502, 503))
        evidence = f"direct HTTP {direct}; routed HTTP {routed}"
    elif cls == "NetworkPolicy":
        direct = witness.get("routed_status")
        valid = (witness.get("witness_status") == 200 and witness.get("backend_ready_endpoints") is True
                 and (direct == 200 if healthy else direct is None))
        evidence = (f"allowed witness HTTP {witness.get('witness_status')}; "
                    f"ready backend endpoints={witness.get('backend_ready_endpoints')}; "
                    f"tested path status={direct}")
    else:
        admitted, quota = witness.get("create_admitted"), witness.get("hard_configmap_limit")
        valid = admitted is healthy and quota == (10 if healthy else 0)
        evidence = f"ConfigMap admission={admitted}; observed hard quota={quota}"
    if not valid:
        return None, "class-specific outcome witness does not support this phase label"
    return expected_label, evidence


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
    source_report = json.loads((dataset / "report.json").read_bytes())
    review_path = dataset / "label-review.csv"
    review_blob = review_path.read_bytes()
    with review_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
        fields = list(rows[0]) if rows else []
    required = {"split", "group_id", "target_entity_id", "target_entity_class", "prediction_time",
                "proposed_label", "source_bundle", "source_file", "source_sha256", "label_pointer",
                "independent_review", "reviewer_id", "reviewed_at", "decision", "review_evidence"}
    if not rows or not required.issubset(fields):
        raise SystemExit("Unexpected or empty review schema")

    reviewer_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifests, counts, groups, mismatches, unresolved = {}, defaultdict(int), defaultdict(set), [], []
    for row in rows:
        cls = row["target_entity_class"]
        if cls not in CLASSES:
            continue
        counts[(cls, "candidates")] += 1
        bundle_name = row["source_bundle"]
        bundle = (results / bundle_name).resolve()
        if bundle.parent != results:
            raise SystemExit(f"Source bundle escapes results/: {bundle_name}")
        if bundle_name not in manifests:
            manifest_blob = (bundle / "manifest.json").read_bytes()
            expected = source_report.get("source_manifests_sha256", {}).get(bundle_name)
            if not expected or hashlib.sha256(manifest_blob).hexdigest() != expected:
                raise SystemExit(f"Frozen source manifest checksum mismatch: {bundle_name}")
            manifests[bundle_name] = json.loads(manifest_blob)
        manifest = manifests[bundle_name]
        filename = row["source_file"]
        if manifest.get("files", {}).get(filename) != row["source_sha256"]:
            raise SystemExit(f"Manifest file hash mismatch: {bundle_name}/{filename}")
        evidence_path = (bundle / filename).resolve()
        if evidence_path.parent != bundle:
            raise SystemExit("Evidence path escapes its source bundle")
        evidence_blob = evidence_path.read_bytes()
        if hashlib.sha256(evidence_blob).hexdigest() != row["source_sha256"]:
            raise SystemExit(f"Evidence checksum mismatch: {bundle_name}/{filename}")
        trace = json.loads(evidence_blob)
        if (trace.get("split"), trace.get("group_id")) != (row["split"], row["group_id"]):
            raise SystemExit(f"Group/split mismatch: {bundle_name}/{filename}")
        witness = pointer_get(trace, row["label_pointer"])
        derived, reason = independently_derive(row, trace, witness)
        evidence = (f"{bundle_name}/{filename}#{row['label_pointer']}; "
                    f"exact {cls} UID; {reason}; observed_at={witness.get('observed_at')}; "
                    f"available_at={witness.get('available_at')} < prediction_time={row['prediction_time']}")
        row["reviewer_id"] = REVIEWER_ID
        row["reviewed_at"] = reviewer_time
        row["review_evidence"] = evidence
        if derived == row["proposed_label"]:
            row["independent_review"] = "approved"
            row["decision"] = "approve"
            counts[(cls, "approved")] += 1
            groups[(cls, row["split"], derived)].add(row["group_id"])
        else:
            row["independent_review"] = "rejected" if derived else "unresolved"
            row["decision"] = "reject" if derived else "hold"
            counts[(cls, "rejected_or_unresolved")] += 1
            unresolved.append({"class": cls, "group_id": row["group_id"], "split": row["split"],
                               "proposal": row["proposed_label"], "derived": derived, "reason": reason})
            if derived:
                mismatches.append(unresolved[-1])

    scopes = sorted({row["target_entity_class"] for row in rows if row["target_entity_class"] in CLASSES})
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "label-review.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    by_cell = {
        f"{cls}:{split}:{label}": len(groups[(cls, split, label)])
        for cls in scopes for split in ("train", "validation") for label in ("normal", "fault")
    }
    summary = {cls: {key: counts[(cls, key)] for key in ("candidates", "approved", "rejected_or_unresolved")}
               for cls in scopes}
    (args.output / "review-report.json").write_text(json.dumps({
        "reviewer_id": REVIEWER_ID,
        "review_scope": "Gateway, Ingress, NetworkPolicy and Namespace; source-derived outcomes adjudicated before proposal comparison",
        "dataset": dataset.name,
        "dataset_review_sha256": hashlib.sha256(review_blob).hexdigest(),
        "test_materialized": False,
        "counts_by_class": summary,
        "approved_groups_by_class_split_label": by_cell,
        "full_cohort_floors": {"train": 20, "validation": 10},
        "mismatches": mismatches,
        "unresolved": unresolved,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
