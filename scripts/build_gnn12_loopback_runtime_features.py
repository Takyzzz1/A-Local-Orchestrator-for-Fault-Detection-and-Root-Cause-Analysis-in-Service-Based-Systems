"""Build temporal loopback features with label evidence kept at separate cutoffs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from build_gnn12_sandbox_outcomes_intake import infrastructure_candidates, route_candidates, tls_candidates
from collect_gnn12_propagation_sandbox import PROTOCOL, ROOT

SCENARIOS = {
    "tls-certificate-name-mismatch": (
        tls_candidates, {"Certificate", "Application", "Task"},
        ("tcp_connect_seconds", "tls_handshake_seconds"),
    ),
    "loopback-route-target-path-mismatch": (
        route_candidates, {"Route"}, ("routed_response_seconds",),
    ),
    "gateway-traffic-regression": (
        lambda row: infrastructure_candidates(row, "gateway-traffic-regression"),
        {"Gateway"}, ("routed_response_seconds",),
    ),
    "ingress-traffic-regression": (
        lambda row: infrastructure_candidates(row, "ingress-traffic-regression"),
        {"Ingress"}, ("routed_response_seconds",),
    ),
}


def extract(trace, scenario):
    build, classes, features = SCENARIOS[scenario]
    labels, _ = build(trace)
    rows = []
    for label in labels:
        phase = label["window_evidence_pointer"][1:]
        source = trace[phase]
        observed = source["observed_at"]
        measurements = source["runtime_metrics"]
        if len(measurements) != 3:
            raise ValueError("Expected three independent telemetry observations per cutoff")
        previous = 0
        for sample in measurements:
            values = sample["feature_values"]
            if (
                not previous <= sample["observed_at"] <= sample["available_at"]
                < observed < label["prediction_time"]
                or set(values) != set(features)
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                       for value in values.values())
            ):
                raise ValueError("Invalid telemetry times, cutoff, or feature columns")
            previous = sample["available_at"]
        rows.append({
            **{key: label[key] for key in ("entity_id", "entity_class", "group_id", "split", "prediction_time")},
            "measurements": measurements,
        })
    if {row["entity_class"] for row in rows} != classes:
        raise ValueError("Unexpected exact entity classes")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    contract = (ROOT / protocol["class_config"]).read_bytes()
    if hashlib.sha256(contract).hexdigest() != protocol["class_config_sha256"]:
        raise ValueError("Frozen V8 class contract changed")
    manifest_blob = (args.bundle / "manifest.json").read_bytes()
    manifest = json.loads(manifest_blob)
    if (
        manifest["test_materialized"] is not False or manifest["training_authorized"] is not False
        or manifest["status"] != "pending_independent_review" or manifest["scenario_id"] not in SCENARIOS
    ):
        raise ValueError("Expected pending Train/Validation source evidence")
    scenario = manifest["scenario_id"]
    classes = set(json.loads(contract)["class_selection"]["selected_classes"])
    if not SCENARIOS[scenario][1] <= classes:
        raise ValueError("Scenario is outside the V8 class contract")

    rows, groups, entities = [], set(), set()
    by_split = Counter()
    for filename, digest in sorted(manifest["files"].items()):
        path = args.bundle / filename
        if path.resolve().parent != args.bundle.resolve():
            raise ValueError("Source path escapes bundle")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Source checksum mismatch")
        trace = json.loads(data)
        if trace["split"] not in ("train", "validation") or trace["group_id"] in groups:
            raise ValueError("Duplicate group or invalid split")
        candidates = extract(trace, scenario)
        ids = {row["entity_id"] for row in candidates}
        if entities & ids:
            raise ValueError("Exact entity reused across groups")
        entities.update(ids)
        groups.add(trace["group_id"])
        by_split[trace["split"]] += 1
        for row in candidates:
            row.update(source_file=filename, source_sha256=digest)
        rows.extend(candidates)
    if by_split != {split: protocol["pilot"][f"{split}_groups"] for split in ("train", "validation")}:
        raise ValueError("Source group counts differ from the protocol")
    args.output.mkdir(parents=True, exist_ok=False)
    blob = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (args.output / "runtime-features.jsonl").write_bytes(blob)
    (args.output / "manifest.json").write_text(json.dumps({
        "status": "features_materialized_labels_pending_review",
        "scenario_id": scenario, "training_authorized": False, "test_materialized": False,
        "classes": sorted(SCENARIOS[scenario][1]), "feature_rows": len(rows),
        "groups_by_split": dict(by_split), "model_feature_columns": list(SCENARIOS[scenario][2]),
        "source_manifest_sha256": hashlib.sha256(manifest_blob).hexdigest(),
        "output_sha256": hashlib.sha256(blob).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
