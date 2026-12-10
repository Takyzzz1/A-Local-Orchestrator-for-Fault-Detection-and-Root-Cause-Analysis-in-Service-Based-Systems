"""Materialize scoped API read timings with separate outcomes for V8 entities."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from functools import partial
from pathlib import Path

from build_gnn12_sandbox_intake import index_trace
from build_gnn12_sandbox_outcomes_intake import (
    access_candidates, config_candidates, controller_candidates, infrastructure_candidates,
    mount_candidates, namespace_candidates, storage_candidates,
)
from collect_gnn12_propagation_sandbox import PROTOCOL, ROOT, verify_trace

BUILDERS = {
    "sandbox-required-read-permission-loss": access_candidates,
    "namespace-configuration-admission-blocked": namespace_candidates,
    "required-fixture-key-missing": config_candidates,
    "controller-availability-loss": controller_candidates,
    "storage-provisioner-unavailable": storage_candidates,
    "persistent-volume-mount-unavailable": mount_candidates,
    "networkpolicy-traffic-regression": partial(infrastructure_candidates, scenario="networkpolicy-traffic-regression"),
}


def validate_measurements(measurements, cutoff):
    if len(measurements) != 3:
        raise ValueError("Three distinct reads are required")
    previous = 0
    for measurement in measurements:
        values = measurement["feature_values"]
        if (
            not previous <= measurement["observed_at"] < measurement["available_at"] < cutoff
            or set(values) != {"kubectl_read_seconds"}
            or type(values["kubectl_read_seconds"]) not in (float, int)
            or not math.isfinite(values["kubectl_read_seconds"]) or values["kubectl_read_seconds"] <= 0
        ):
            raise ValueError("Invalid timing or feature outside the allowlist/cutoff")
        previous = measurement["available_at"]


def extract(trace, scenario, pilot):
    if scenario == pilot["scenario_id"]:
        if trace["scenario_id"] != scenario or trace["review_status"] != "pending_independent_review":
            raise ValueError("Expected matching pending workload evidence")
        verify_trace(trace)
        candidates, _ = index_trace(trace, pilot)
    else:
        candidates, _ = BUILDERS[scenario](trace)
    features = []
    for item in candidates:
        parts = item["window_evidence_pointer"].split("/")[1:]
        uid = item["entity_id"]
        if scenario == pilot["scenario_id"]:
            timings = trace["api_metrics_by_phase"][parts[-1]][uid]
        else:
            value = trace
            for part in parts:
                value = value[int(part)] if isinstance(value, list) else value[part]
            timings = value["api_metrics_by_entity"][uid]
        validate_measurements(timings, item["prediction_time"])
        features.append({
            **{key: item[key] for key in ("entity_class", "entity_id", "group_id", "split", "prediction_time")},
            "measurements": timings,
        })
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol_raw = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_raw.decode("utf-8-sig"))
    contract = (ROOT / protocol["class_config"]).read_bytes()
    if hashlib.sha256(contract).hexdigest() != protocol["class_config_sha256"]:
        raise ValueError("Frozen V8 class contract changed")
    classes = set(json.loads(contract)["class_selection"]["selected_classes"])
    manifest_raw = (args.bundle / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    if (
        manifest["training_authorized"] is not False or manifest["test_materialized"] is not False
        or manifest.get("errors")
    ):
        raise ValueError("Expected complete development evidence")
    pilot = protocol["pilot"]
    scenario = manifest.get("scenario_id", pilot["scenario_id"])
    if scenario not in BUILDERS and (
        scenario != pilot["scenario_id"]
        or manifest.get("protocol_sha256") != hashlib.sha256(protocol_raw).hexdigest()
    ):
        raise ValueError("Unknown sandbox outcome scenario")
    seen_entities, seen_groups, rows = set(), set(), []
    groups_by_split = Counter()
    for filename, digest in sorted(manifest["files"].items()):
        path = args.bundle / filename
        if path.resolve().parent != args.bundle.resolve():
            raise ValueError("Evidence path escapes the bundle")
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError("Evidence SHA-256 mismatch")
        trace = json.loads(blob)
        group, split = trace["group_id"], trace["split"]
        if split not in ("train", "validation") or group in seen_groups:
            raise ValueError("Group repeated or unsupported split")
        batch = extract(trace, scenario, pilot)
        ids = {row["entity_id"] for row in batch}
        if seen_entities & ids or not {row["entity_class"] for row in batch} <= classes:
            raise ValueError("Identity reuse across groups or class outside the frozen cohort")
        seen_groups.add(group)
        seen_entities.update(ids)
        groups_by_split[split] += 1
        for row in batch:
            row.update(source_file=filename, source_sha256=digest)
        rows.extend(batch)
    names = sorted({row["entity_class"] for row in rows})
    for cls in names:
        for split in ("train", "validation"):
            ids = {row["group_id"] for row in rows if row["entity_class"] == cls and row["split"] == split}
            if len(ids) != pilot[f"{split}_groups"]:
                raise ValueError(f"Incomplete independent group coverage for {cls}/{split}")
    if not names:
        raise ValueError("Empty API feature bundle")
    args.output.mkdir(parents=True, exist_ok=False)
    output = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (args.output / "runtime-features.jsonl").write_bytes(output)
    (args.output / "manifest.json").write_text(json.dumps({
        "status": "features_materialized_labels_pending_review",
        "training_authorized": False, "test_materialized": False,
        "feature_rows": len(rows), "classes": names, "scenario_id": scenario,
        "groups_by_split": {split: pilot[f"{split}_groups"] for split in ("train", "validation")},
        "total_groups_by_split": dict(groups_by_split),
        "model_feature_columns": ["kubectl_read_seconds"],
        "source_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "output_sha256": hashlib.sha256(output).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
