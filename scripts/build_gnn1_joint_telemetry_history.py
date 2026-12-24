"""Join exact Kubernetes telemetry and topology histories to pending outcome evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from logrca.preprocessing.dkg_runtime import DkgEvidenceGraph
from logrca.preprocessing.dkg_runtime_history import CRON, ROUTE, TLS, RUNTIME_SCENARIOS
from logrca.training.gnn1_dynamic_entity import (
    DynamicEntityAnomalyModel, EntityObservation, EntityWindow, build_entity_history,
)
from collect_gnn12_propagation_sandbox import POD_SCENARIO, verify_trace
from build_gnn12_sandbox_outcomes_intake import (
    access_candidates, config_candidates, controller_candidates, job_candidates, mount_candidates,
    route_candidates, storage_candidates, tls_candidates,
)

CLASSES = {"gateway": "Gateway", "ingress": "Ingress", "networkpolicy": "NetworkPolicy",
           "hpa": "HorizontalPodAutoscaler", "namespace": "Namespace"}
RELATIONS = ("CONTAINS", "OWNS_RESOURCE", "SCALE_TARGET", "SELECTS_POD", "CONFIG_INPUT",
             "MOUNTED_BY", "SUPPORTS_VOLUME")
PHASES = ("normal", "fault", "recovery")
SECONDARY_TARGETS = {"Role": "ServiceAccount", "RoleBinding": "ServiceAccount",
                     "StorageClass": "PersistentVolumeClaim", "PersistentVolume": "Volume"}
TIMING_SOURCES = ("api_read_seconds", "kubectl_read_seconds")
RUNTIME_FEATURES = ("tcp_connect_seconds", "tls_handshake_seconds", "routed_response_seconds",
                    "cpu_ticks", "rss_bytes")
MODEL_COLUMNS = tuple(
    column
    for source in TIMING_SOURCES
    for column in (f"log1p_{source}", f"{source}_observed")
)
EXTENDED_MODEL_COLUMNS = MODEL_COLUMNS + tuple(
    column for source in RUNTIME_FEATURES for column in (f"log1p_{source}", f"{source}_observed")
)


def encode_timing_history(history, source):
    return encode_history(history, (source,), MODEL_COLUMNS)


def encode_history(history, sources, model_columns):
    """Use separate measured feature channels and masks."""
    indexes = [model_columns.index(f"log1p_{source}") for source in sources]
    result = []
    for frame in history:
        raw = frame.node_features
        if raw.ndim != 2 or raw.shape[1] != len(indexes) or not torch.isfinite(raw).all() or (raw < 0).any():
            raise ValueError("Expected finite, nonnegative measured features")
        encoded = raw.new_zeros((len(raw), len(model_columns)))
        for raw_column, value_column in enumerate(indexes):
            encoded[:, value_column] = torch.log1p(raw[:, raw_column])
            encoded[:, value_column + 1] = 1
        result.append(replace(frame, node_features=encoded))
    return tuple(result)


def outcome_check(trace, phase):
    outcome = trace["phases"][phase]["confirmed"]
    healthy = phase != "fault"
    if outcome["class"] in ("StatefulSet", "DaemonSet"):
        if outcome != trace[phase]:
            raise ValueError("Controller witness differs from source outcome")
        controller_candidates(trace)
        return outcome, "normal" if healthy else "fault"
    if outcome["class"] in ("ConfigMap", "Secret"):
        if outcome != trace[phase] or trace["root_class"] != outcome["class"]:
            raise ValueError("Config witness differs from source outcome")
        config_candidates({**trace, "traces": [trace]}, (trace["root_class"],))
        return outcome, "normal" if healthy else "fault"
    if outcome["class"] in ("Role", "RoleBinding"):
        if outcome != trace[phase] or trace["root_class"] != outcome["class"]:
            raise ValueError("Access witness differs from exact source outcome")
        access_candidates({**trace, "traces": [trace]}, (trace["root_class"],))
        return outcome, "normal" if healthy else "fault"
    if outcome["class"] in ("StorageClass", "PersistentVolume"):
        if outcome != trace[phase] or phase not in ("normal", "fault"):
            raise ValueError("Storage witness differs from exact source outcome")
        if outcome["class"] == "StorageClass":
            storage_candidates(trace)
        else:
            mount_candidates(trace)
        return outcome, "normal" if healthy else "fault"
    intervention = trace["intervention"]
    state = outcome.get("routed_status")
    intervention_uid = outcome["quota_uid"] if intervention == "namespace" else outcome["uid"]
    if (
        outcome["class"] != CLASSES[trace["intervention"]]
        or outcome["service_uid"] != trace["service_uid"]
        or not outcome["observed_at"] <= outcome["available_at"] < outcome["prediction_time"]
        or any(trace[event]["target_uid"] != intervention_uid for event in ("injection", "restore"))
    ):
        raise ValueError("Outcome root identity, class, Service, or decision time disagrees")
    if intervention == "hpa":
        if healthy:
            valid = (
                outcome["target_name"] == "gnn12-http"
                and outcome["able_to_scale"] == outcome["scaling_active"] == "True"
                and bool(outcome["cpu_utilization"])
            )
        else:
            valid = (
                outcome["target_name"] == "gnn12-http-missing"
                and outcome["able_to_scale"] == "False" and outcome["reason"] == "FailedGetScale"
            )
    elif intervention == "namespace":
        valid = (
            outcome["uid"] == outcome["namespace_uid"] and outcome["create_admitted"] is healthy
            and outcome["hard_configmap_limit"] == (10 if healthy else 0)
        )
    elif intervention == "networkpolicy":
        valid = (outcome["witness_status"] == 200 and outcome["backend_ready_endpoints"]
                 and state == (200 if healthy else None))
    else:
        valid = outcome["direct_status"] == 200 and state in ((200,) if healthy else (404, 502, 503))
    if not valid:
        raise ValueError("Recorded outcome does not support the proposed label")
    decision = outcome["prediction_time"]
    if (
        phase == "normal" and decision >= trace["injection"]["started_at"]
        or phase == "fault" and not trace["injection"]["finished_at"] < decision < trace["restore"]["started_at"]
        or phase == "recovery" and decision <= trace["restore"]["finished_at"]
    ):
        raise ValueError("Outcome cutoff crosses the controlled intervention")
    return outcome, "normal" if healthy else "fault"


def join_phase(graph, trace, filename, digest, phase, target_class=None):
    outcome, label = outcome_check(trace, phase)
    split, group = trace["split"], trace["group_id"]
    windows, output = [], []
    cls, uid = outcome["class"], outcome["uid"]
    if target_class is not None:
        if SECONDARY_TARGETS.get(cls) != target_class:
            raise ValueError("Unsupported secondary outcome entity")
        if target_class == "ServiceAccount":
            uid = outcome["entities"][target_class]
        elif target_class == "PersistentVolumeClaim":
            uid = outcome["pvc_uid"]
        else:
            uid = f"{outcome['pod_uid']}#/spec/volumes/0"
        cls = target_class
    for index, frame in enumerate(trace["phases"][phase]["frames"]):
        if frame["cutoff"] >= outcome["observed_at"]:
            raise ValueError("Label witness must follow the telemetry cutoff")
        if "injection" in trace and phase == "fault" and frame["observed_at"] <= trace["injection"]["finished_at"]:
            raise ValueError("Fault frame precedes the fault intervention")
        if phase == "recovery" and frame["observed_at"] <= trace["restore"]["finished_at"]:
            raise ValueError("Recovery frame precedes restoration")
        locator = f"{filename}#/phases/{phase}/frames/{index}"
        graph.ingest_joint_kubernetes_snapshot(split=split, group_id=group, evidence_ref={
            "locator": locator, "sha256": digest,
        })
        snapshot = graph.snapshot(split=split, group_id=group, as_of=frame["cutoff"])
        nodes = {node["entity_id"]: node["entity_class"] for node in snapshot["nodes"]}
        telemetry = frame["telemetry_by_entity"]
        if set(telemetry) != set(nodes) or nodes.get(uid) != cls:
            raise ValueError("Complete exact telemetry and target UID required at each cutoff")
        for metric in telemetry.values():
            values = metric["feature_values"]
            if (
                not frame["available_at"] <= metric["observed_at"]
                or set(values) != {"api_read_seconds"} or values["api_read_seconds"] <= 0
            ):
                raise ValueError("Telemetry outside the allowlist or after the wrong topology observation")
        windows.append(EntityWindow(
            frame["observed_at"], frame["cutoff"],
            {node: EntityObservation(read["observed_at"], read["available_at"], read["feature_values"])
             for node, read in telemetry.items()},
        ))
        output.append({"cutoff": frame["cutoff"], "source_pointer": locator.partition("#")[2],
                       "telemetry_by_entity": telemetry})
    if len(windows) != 3:
        raise ValueError("Expected three exact telemetry windows")
    history = build_entity_history(graph, windows, split=split, group_id=group, target_ids=(uid,),
                                   feature_columns=("api_read_seconds",), relation_types=RELATIONS)
    features = {
        "split": split, "group_id": group, "target_entity_id": uid, "target_entity_class": cls,
        "prediction_time": outcome["prediction_time"], "windows": output,
        "source_file": filename, "source_sha256": digest,
    }
    review = {
        "split": split, "group_id": group, "target_entity_id": uid, "target_entity_class": cls,
        "prediction_time": outcome["prediction_time"], "proposed_label": label,
        "source_file": filename, "source_sha256": digest,
        "label_pointer": f"/phases/{phase}/confirmed",
        "automated_evidence_review": "consistent_with_captured_witness",
        "independent_review": "pending", "reviewer_id": "", "reviewed_at": "",
        "decision": "", "review_evidence": "",
    }
    return history, features, review


def join_workload_phase(graph, trace, filename, digest, phase):
    """Use observed workload fault and separate Service probe as individual targets."""
    split, group = trace["split"], trace["group_id"]
    observed = trace["samples"][phase]
    readings = trace["entity_histories"][phase]
    pod_case = trace["scenario_id"] == POD_SCENARIO
    expected_root = ("Pod", observed[-1]["pods"][0]["uid"]) if pod_case else (
        "Deployment", observed[-1]["deployment_uid"],
    )
    targets = (expected_root, ("KubernetesService", observed[-1]["service_uid"]))
    decision = trace["cutoffs"][phase]
    windows, items = [], []
    for index, (item, sample) in enumerate(zip(readings, observed, strict=True)):
        if not item["start"] < sample["observed_at"] <= sample["available_at"] < item["cutoff"] <= decision:
            raise ValueError("Workload topology or input crosses the decision cutoff")
        pointer = f"/samples/{phase}/{index}"
        graph.ingest_kubernetes_snapshot(
            split=split, group_id=group,
            evidence_ref={"locator": f"{filename}#{pointer}", "sha256": digest},
        )
        snapshot = graph.snapshot(split=split, group_id=group, as_of=item["cutoff"])
        nodes = {node["entity_id"]: node["entity_class"] for node in snapshot["nodes"]}
        telemetry = item["telemetry_by_entity"]
        if set(telemetry) != set(nodes) or any(nodes.get(uid) != cls for cls, uid in targets):
            raise ValueError("Workload feature entities do not match exact observed topology")
        if any(read["available_at"] > sample["observed_at"] for read in telemetry.values()):
            raise ValueError("Workload outcome was observed before the telemetry was available")
        windows.append(EntityWindow(
            item["start"], item["cutoff"],
            {uid: EntityObservation(read["observed_at"], read["available_at"], read["feature_values"])
             for uid, read in telemetry.items()},
        ))
        items.append({"cutoff": item["cutoff"], "source_pointer": pointer,
                      "telemetry_by_entity": telemetry})
    for cls, uid in targets:
        history = build_entity_history(
            graph, windows, split=split, group_id=group, target_ids=(uid,),
            feature_columns=("kubectl_read_seconds",), relation_types=("OWNS_POD",),
        )
        shared = {"split": split, "group_id": group, "target_entity_id": uid,
                  "target_entity_class": cls, "prediction_time": decision,
                  "source_file": filename, "source_sha256": digest}
        yield history, {**shared, "windows": items, "feature_column": "kubectl_read_seconds"}, {
            **shared, "proposed_label": "fault" if phase == "fault" else "normal",
            "label_pointer": f"/samples/{phase}/2",
            "automated_evidence_review": "consistent_with_captured_workload_or_probe",
            "independent_review": "pending", "reviewer_id": "", "reviewed_at": "",
            "decision": "", "review_evidence": "",
        }


def join_runtime_phase(graph, trace, filename, digest, scenario, phase):
    candidate_builder = {TLS: tls_candidates, ROUTE: route_candidates, CRON: job_candidates}[scenario]
    labels, _ = candidate_builder(trace)
    labels = [row for row in labels if row["window_evidence_pointer"] == f"/{phase}"]
    if not labels or len(trace[phase]["runtime_metrics"]) != 3:
        raise ValueError("Expected three explicit runtime observations and exact labels")
    split, group = trace["split"], trace["group_id"]
    windows, output = [], []
    for index in range(3):
        pointer = f"/{phase}/runtime_metrics/{index}"
        frame = graph.ingest_measured_runtime_snapshot(
            split=split, group_id=group, scenario=scenario,
            evidence_ref={"locator": filename + "#" + pointer, "sha256": digest},
        )
        observed_by_entity = {
            uid: {
                "observed_at": frame["observed_at"], "available_at": frame["available_at"],
                "feature_values": frame["feature_values"], "measurement_scope": "shared source workload/path",
            }
            for uid in frame["nodes"]
        }
        windows.append(EntityWindow(
            frame["observed_at"], frame["cutoff"],
            {uid: EntityObservation(read["observed_at"], read["available_at"], read["feature_values"])
             for uid, read in observed_by_entity.items()},
        ))
        output.append({"cutoff": frame["cutoff"], "source_pointer": pointer,
                       "telemetry_by_entity": observed_by_entity})
    columns = frame["feature_columns"]
    for label in labels:
        uid, cls = label["entity_id"], label["entity_class"]
        history = build_entity_history(
            graph, windows, split=split, group_id=group, target_ids=(uid,), feature_columns=columns,
            relation_types=("PRESENTS_CERTIFICATE", "REQUESTS_APPLICATION", "FORWARDS_TO_APPLICATION",
                            "SCHEDULED_JOB", "OWNS_JOB_POD", "RUNS_CONTAINER"),
        )
        shared = {"split": split, "group_id": group, "target_entity_id": uid,
                  "target_entity_class": cls, "prediction_time": label["prediction_time"],
                  "source_file": filename, "source_sha256": digest}
        yield history, {**shared, "windows": output, "feature_columns": list(columns)}, {
            **shared, "proposed_label": label["candidate_label"],
            "label_pointer": label["window_evidence_pointer"],
            "automated_evidence_review": "consistent_with_exact_runtime_outcome",
            "independent_review": "pending", "reviewer_id": "", "reviewed_at": "",
            "decision": "", "review_evidence": "",
        }


def candidate_coverage(review, target_classes, group_floors):
    counts = Counter()
    groups = defaultdict(set)
    entity_splits = {}
    for row in review:
        split = row["split"]
        entity = row["target_entity_id"]
        if entity_splits.setdefault(entity, split) != split:
            raise ValueError("Target entity appears in multiple splits")
        key = (row["target_entity_class"], split, row["proposed_label"])
        counts[key] += 1
        groups[key].add(row["group_id"])
    for cls in sorted(target_classes):
        for split, floor in group_floors.items():
            for label in ("fault", "normal"):
                key = (cls, split, label)
                group_count = len(groups[key])
                yield {
                    "entity_class": cls, "split": split, "target": label,
                    "candidate_histories": counts[key], "candidate_groups": group_count,
                    "approved_groups": 0, "benchmark_group_floor": floor,
                    "minimum_additional_candidate_groups": max(0, floor - group_count),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-features", action="store_true")
    args = parser.parse_args()
    class_path = ROOT / "results/gnn0-development-v8/config.json"
    class_config = class_path.read_bytes()
    cohort = json.loads(class_config)["class_selection"]["selected_classes"]
    if len(cohort) != 27 or len(set(cohort)) != 27 or "Host" not in cohort:
        raise ValueError("Expected the exact V8 entity class configuration")
    target_classes = set(cohort) - {"Host"}
    torch.manual_seed(1305)
    torch.set_num_threads(1)
    model_columns = EXTENDED_MODEL_COLUMNS if args.runtime_features else MODEL_COLUMNS
    models = [DynamicEntityAnomalyModel(len(model_columns), use_graph=flag).eval()
              for flag in (False, True)]
    independent_groups, features, review, failures, manifests = {}, [], [], [], {}
    for bundle in args.bundle:
        graph = DkgEvidenceGraph(bundle)
        raw = (bundle / "manifest.json").read_bytes()
        manifest = json.loads(raw)
        if manifest["test_materialized"] is not False or manifest["training_authorized"] is not False:
            raise ValueError("Expected unapproved Train/Validation evidence")
        if bundle.name in manifests:
            raise ValueError("Repeated source bundle")
        manifests[bundle.name] = hashlib.sha256(raw).hexdigest()
        failures.extend(manifest.get("errors", []))
        for filename, digest in sorted(manifest["files"].items()):
            path = bundle / filename
            if path.resolve().parent != bundle.resolve():
                raise ValueError("Telemetry file escapes source bundle")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Source telemetry hash mismatch")
            trace = json.loads(data)
            split, group = trace["split"], trace["group_id"]
            if (split not in ("train", "validation") or group in independent_groups
                    or trace["review_status"] != "pending_independent_review"):
                raise ValueError("Duplicate group, invalid split or unsupported review state")
            independent_groups[group] = split
            workload = "entity_histories" in trace
            runtime = manifest.get("scenario_id") in RUNTIME_SCENARIOS and args.runtime_features
            if workload:
                verify_trace(trace)
            if runtime:
                phases = PHASES if "recovery" in trace else ("normal", "fault")
            else:
                phases = ("baseline", "fault", "recovery") if workload else (
                    PHASES if "recovery" in trace["phases"] else ("normal", "fault")
                )
            for phase in phases:
                if runtime:
                    selected = join_runtime_phase(graph, trace, filename, digest, manifest["scenario_id"], phase)
                elif workload:
                    selected = join_workload_phase(graph, trace, filename, digest, phase)
                else:
                    root_class = trace["phases"][phase]["confirmed"]["class"]
                    secondary = SECONDARY_TARGETS.get(root_class)
                    targets = (None, secondary) if secondary else (None,)
                    selected = (join_phase(graph, trace, filename, digest, phase, target) for target in targets)
                for history, item, label in selected:
                    sources = item.get("feature_columns", [item.get("feature_column", "api_read_seconds")])
                    encoded = encode_history(history, sources, model_columns)
                    with torch.no_grad():
                        for model in models:
                            logits = model(encoded)
                            if logits.shape != (1,) or not torch.isfinite(logits).all():
                                raise ValueError("GNN1 forward smoke check failed")
                    if runtime:
                        features.append({**item, "source_bundle": bundle.name})
                    else:
                        features.append({**item, "feature_column": sources[0], "source_bundle": bundle.name})
                    review.append({**label, "source_bundle": bundle.name})
    if not features:
        raise ValueError("No complete histories found")
    materialized_classes = {row["target_entity_class"] for row in features}
    if not materialized_classes <= target_classes:
        raise ValueError("Target class outside the V8 development cohort")
    protocol = json.loads((ROOT / "configs/gnn12-sandbox-data-protocol-v1.json").read_bytes())
    coverage = list(candidate_coverage(review, target_classes, {
        split: protocol[f"minimum_full_cohort_reviewed_groups_per_{split}_cell"]
        for split in ("train", "validation")
    }))
    args.output.mkdir(parents=True, exist_ok=False)
    blob = "".join(json.dumps(item) + "\n" for item in features).encode()
    (args.output / "entity-histories.jsonl").write_bytes(blob)
    with (args.output / "label-review.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review[0]))
        writer.writeheader()
        writer.writerows(review)
    with (args.output / "class-label-split-coverage.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage[0]))
        writer.writeheader()
        writer.writerows(coverage)
    counts = Counter((item["target_entity_class"], item["split"], item["proposed_label"])
                     for item in review)
    covered = {
        cls for cls in materialized_classes
        if all(counts[cls, split, label] for split in ("train", "validation") for label in ("normal", "fault"))
    }
    (args.output / "report.json").write_text(json.dumps({
        "status": "histories_aligned_labels_pending_independent_review",
        "training_authorized": False, "test_materialized": False,
        "groups_by_split": dict(Counter(independent_groups.values())),
        "histories_by_split": dict(Counter(row["split"] for row in features)),
        "classes": sorted(materialized_classes),
        "v8_class_config_sha256": hashlib.sha256(class_config).hexdigest(),
        "classes_with_both_labels_in_both_splits": sorted(covered),
        "missing_classes_for_26_class_benchmark": sorted(target_classes - covered),
        "host_status": "insufficient_evidence",
        "telemetry_observations": sum(len(window["telemetry_by_entity"])
                                      for row in features for window in row["windows"]),
        "candidate_counts_by_class_split_label": [
            {"entity_class": cls, "split": split, "label": label, "count": count}
            for (cls, split, label), count in sorted(counts.items())
        ],
        "raw_feature_columns": sorted({source for row in features for source in (
            row.get("feature_columns") or [row["feature_column"]]
        )}),
        "model_feature_columns": list(model_columns),
        "feature_policy": (
            "Separate log1p numeric channel and presence mask per measurement type. "
            "An absent source has value and mask zero. No statistics are fitted."
        ),
        "smoke_models": ["GRU-only", "dynamic GATv2 + GRU"],
        "smoke_optimizer_steps": 0, "source_manifests_sha256": manifests,
        "history_sha256": hashlib.sha256(blob).hexdigest(), "capture_errors": failures,
        "approved_labels": 0,
        "training_blockers": [
            "No independently approved labels or audited supervised split support",
        ] + (["Incomplete 26-class temporal evidence"] if covered != target_classes else []),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
