"""Materialize temporal workload features for Container, Job and CronJob."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from build_gnn12_sandbox_outcomes_intake import job_candidates
from collect_gnn12_propagation_sandbox import PROTOCOL, ROOT

SCENARIO = "scheduled-container-exit-cronjob-outcome"
CLASSES = {"Container", "Job", "CronJob"}


def extract(trace):
    labels, _ = job_candidates(trace)
    rows = []
    for label in labels:
        cls = label["entity_class"]
        phase = label["candidate_label"]
        outcome = trace[phase]
        previous = outcome["started_at"]
        telemetry = outcome["runtime_metrics"]
        if len(telemetry) != 3:
            raise ValueError("Expected three pre-outcome measurements")
        features = []
        for item in telemetry:
            if (
                not previous < item["observed_at"] <= item["available_at"] < outcome["observed_at"]
                or item["pod_uid"] != outcome["pod_uid"] or item["container_id"] != outcome["container_id"]
                or any(type(item[key]) is not int or item[key] < 0 for key in ("cpu_ticks", "rss_bytes"))
            ):
                raise ValueError("Metric cutoff, identity, or numeric reading does not match the outcome")
            previous = item["available_at"]
            features.append({
                "observed_at": item["observed_at"], "available_at": item["available_at"],
                "feature_values": {"cpu_ticks": item["cpu_ticks"], "rss_bytes": item["rss_bytes"]},
            })
        rows.append({
            **{field: label[field] for field in (
                "entity_class", "entity_id", "split", "group_id", "incident_id", "prediction_time",
            )},
            "measurement_container_id": outcome["container_id"],
            "measurements": features,
        })
    if {row["entity_class"] for row in rows} != CLASSES:
        raise ValueError("Expected exact Container, Job and CronJob identities")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    contract = (ROOT / protocol["class_config"]).read_bytes()
    if hashlib.sha256(contract).hexdigest() != protocol["class_config_sha256"]:
        raise ValueError("Frozen V8 class contract changed")
    if not CLASSES <= set(json.loads(contract)["class_selection"]["selected_classes"]):
        raise ValueError("Feature entities are outside the V8 cohort")
    manifest_data = (args.bundle / "manifest.json").read_bytes()
    manifest = json.loads(manifest_data)
    if (
        manifest["scenario_id"] != SCENARIO or manifest["status"] != "pending_independent_review"
        or manifest["training_authorized"] is not False or manifest["test_materialized"] is not False
    ):
        raise ValueError("Expected pending Train/Validation CronJob evidence")
    rows, seen_groups, seen_entities = [], set(), set()
    by_split = Counter()
    for filename, digest in sorted(manifest["files"].items()):
        path = args.bundle / filename
        if path.resolve().parent != args.bundle.resolve():
            raise ValueError("Source file escapes the bundle")
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError("Source evidence checksum mismatch")
        trace = json.loads(blob)
        group, split = trace["group_id"], trace["split"]
        if split not in ("train", "validation") or group in seen_groups:
            raise ValueError("Duplicate group or non-development split")
        extracted = extract(trace)
        identities = {row["entity_id"] for row in extracted}
        if len(identities) != len(extracted) or seen_entities & identities:
            raise ValueError("Duplicate entity identity across source traces")
        seen_groups.add(group)
        seen_entities.update(identities)
        by_split[split] += 1
        for row in extracted:
            row.update(source_file=filename, source_sha256=digest)
        rows.extend(extracted)
    if by_split != {split: protocol["pilot"][f"{split}_groups"] for split in ("train", "validation")}:
        raise ValueError("Development group count does not match the protocol")
    args.output.mkdir(parents=True, exist_ok=False)
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (args.output / "workload-features.jsonl").write_bytes(payload)
    (args.output / "manifest.json").write_text(json.dumps({
        "status": "features_materialized_labels_pending_review",
        "training_authorized": False, "test_materialized": False,
        "groups_by_split": dict(by_split), "feature_rows": len(rows),
        "model_feature_columns": ["cpu_ticks", "rss_bytes"],
        "measurement_dependency": "Job and CronJob reuse their exact child Container measurements",
        "source_manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
        "output_sha256": hashlib.sha256(payload).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
