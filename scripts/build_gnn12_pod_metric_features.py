"""Materialize measured Pod features separately from pending label evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

from collect_gnn12_propagation_sandbox import PROTOCOL, ROOT, POD_SCENARIO, verify_trace
from build_gnn12_sandbox_outcomes_intake import infrastructure_candidates

HPA_SCENARIO = "hpa-stale-scale-target"

CPU = {"": Decimal(1), "m": Decimal("0.001"), "u": Decimal("0.000001"), "n": Decimal("0.000000001")}
MEM = {"": 1, "Ki": 1024, "Mi": 1024**2, "Gi": 1024**3}


def quantity(value, scales):
    parsed = re.fullmatch(r"(\d+(?:\.\d+)?)([A-Za-z]*)", value)
    if not parsed or parsed[2] not in scales:
        raise ValueError(f"Unsupported resource quantity: {value}")
    return float(Decimal(parsed[1]) * scales[parsed[2]])


def extract(trace):
    if trace["scenario_id"] != POD_SCENARIO or trace["review_status"] != "pending_independent_review":
        raise ValueError("Expected pending same-UID Pod evidence")
    verify_trace(trace)
    features = []
    for phase in ("baseline", "fault", "recovery"):
        metric = trace["pod_metrics"][phase]
        samples = trace["samples"][phase]
        target, = samples[-1]["pods"]
        cutoff = trace["cutoffs"][phase]
        if (
            target["uid"] != metric["pod_uid"]
            or not samples[-2]["available_at"] <= metric["window_start"] < metric["observed_at"]
            <= metric["available_at"] <= samples[-1]["observed_at"] < cutoff
        ):
            raise ValueError("Metric identity, phase or availability crosses observation cutoff")
        features.append({
            "entity_id": target["uid"], "entity_class": "Pod", "split": trace["split"],
            "group_id": trace["group_id"], "prediction_time": cutoff,
            "window_start": metric["window_start"], "observed_at": metric["observed_at"],
            "available_at": metric["available_at"], "evidence_locator": metric["source_locator"],
            "feature_values": {
                "cpu_cores": quantity(metric["cpu"], CPU),
                "working_set_memory_bytes": quantity(metric["memory"], MEM),
            },
        })
    return features


def extract_hpa(trace):
    labels, _ = infrastructure_candidates(trace, HPA_SCENARIO)
    output = []
    for phase, label in zip(("normal", "fault", "recovery"), labels, strict=True):
        outcome = trace[phase]
        metric = outcome["workload_metric"]
        if (
            not metric["pod_uid"]
            or not outcome["initial_outcome_available_at"] <= metric["window_start"] < metric["observed_at"]
            <= metric["available_at"] <= outcome["observed_at"] < label["prediction_time"]
        ):
            raise ValueError("HPA workload metric crosses the decision cutoff")
        output.append({
            **{field: label[field] for field in (
                "entity_id", "entity_class", "split", "group_id", "prediction_time",
            )},
            "observed_workload_pod_uid": metric["pod_uid"],
            "window_start": metric["window_start"], "observed_at": metric["observed_at"],
            "available_at": metric["available_at"], "evidence_locator": metric["source_locator"],
            "feature_values": {
                "cpu_cores": quantity(metric["cpu"], CPU),
                "working_set_memory_bytes": quantity(metric["memory"], MEM),
            },
        })
    if len({row["observed_workload_pod_uid"] for row in output}) != 1:
        raise ValueError("HPA workload Pod changed between phases")
    return output


def join_coverage(features, intake):
    index = json.loads((intake / "manifest.json").read_bytes())
    if index["test_materialized"] is not False or index["training_authorized"] is not False:
        raise ValueError("Expected pending development candidates")
    counts = {}
    keys = {(row["source_sha256"], row["split"], row["group_id"],
             row["entity_id"], row["prediction_time"]) for row in features}
    for task in ("gnn1", "gnn2"):
        name = f"{task}-candidates.jsonl"
        blob = (intake / name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != index["files"][name]:
            raise ValueError("Candidate index hash mismatch")
        candidates = list(map(json.loads, blob.splitlines()))
        details = {"train": 0, "validation": 0}
        for record in candidates:
            uid = record["entity_id"] if task == "gnn1" else record["candidate_root_id"]
            if (record["source_sha256"], record["split"], record["group_id"], uid,
                    record["prediction_time"]) in keys:
                details[record["split"]] += 1
        counts[task] = details
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--intake", type=Path)
    parser.add_argument("--hpa", action="store_true", help="Use independent HPA target workload metrics")
    parser.add_argument("--train-groups", type=int,
                        help="Expected Train groups (defaults to the frozen pilot count)")
    parser.add_argument("--validation-groups", type=int,
                        help="Expected Validation groups (defaults to the frozen pilot count)")
    args = parser.parse_args()
    protocol_raw = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_raw.decode("utf-8-sig"))
    contract = (ROOT / protocol["class_config"]).read_bytes()
    if hashlib.sha256(contract).hexdigest() != protocol["class_config_sha256"]:
        raise ValueError("Frozen class contract changed")
    source = (args.bundle / "manifest.json").read_bytes()
    manifest = json.loads(source)
    if (
        manifest["test_materialized"] is not False or manifest["training_authorized"] is not False
        or manifest.get("errors")
        or (manifest.get("scenario_id") != HPA_SCENARIO if args.hpa
            else manifest.get("protocol_sha256") != hashlib.sha256(protocol_raw).hexdigest())
    ):
        raise ValueError("Expected a complete development bundle under the frozen protocol")
    features, groups, entities = [], {}, set()
    for filename, checksum in sorted(manifest["files"].items()):
        path = args.bundle / filename
        if path.resolve().parent != args.bundle.resolve():
            raise ValueError("Evidence path escapes bundle")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("Source evidence hash mismatch")
        trace = json.loads(data)
        group, split = trace["group_id"], trace["split"]
        if split not in ("train", "validation") or group in groups:
            raise ValueError("Invalid split or duplicate group")
        rows = extract_hpa(trace) if args.hpa else extract(trace)
        entity = rows[0]["entity_id"]
        if entity in entities:
            raise ValueError("Pod identity reused between groups")
        groups[group] = split
        entities.add(entity)
        for row in rows:
            row.update(source_file=filename, source_sha256=checksum)
        features.extend(rows)
    counts = {split: sum(s == split for s in groups.values()) for split in ("train", "validation")}
    expected = {
        "train": args.train_groups if args.train_groups is not None else protocol["pilot"]["train_groups"],
        "validation": (args.validation_groups if args.validation_groups is not None
                       else protocol["pilot"]["validation_groups"]),
    }
    if any(value < 1 for value in expected.values()):
        parser.error("Expected group counts must both be positive")
    if counts != expected:
        raise ValueError("Unexpected development group counts")
    paired = join_coverage(features, args.intake) if args.intake else None
    if paired and any(paired["gnn1"][split] != 3 * count for split, count in counts.items()):
        raise ValueError("Incomplete label-evidence join for Pod decision cutoffs")
    args.output.mkdir(parents=True, exist_ok=False)
    payload = "".join(json.dumps(record) + "\n" for record in features).encode()
    (args.output / ("hpa-workload-features.jsonl" if args.hpa else "pod-features.jsonl")).write_bytes(payload)
    (args.output / "manifest.json").write_text(json.dumps({
        "status": "features_materialized_labels_pending_review",
        "training_authorized": False, "test_materialized": False,
        "groups_by_split": counts, "feature_rows": len(features),
        "source_manifest_sha256": hashlib.sha256(source).hexdigest(),
        "output_sha256": hashlib.sha256(payload).hexdigest(),
        "model_feature_columns": ["cpu_cores", "working_set_memory_bytes"],
        "pending_candidate_matches_by_split": paired,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
