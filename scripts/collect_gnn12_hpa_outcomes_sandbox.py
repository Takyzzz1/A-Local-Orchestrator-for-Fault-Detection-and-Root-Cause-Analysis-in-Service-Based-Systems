"""Collect HPA target-resolution evidence using real local resource metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from collect_gnn1_deployment_sandbox import IMAGE, kube
from collect_gnn12_propagation_sandbox import pod_telemetry

NAME = "gnn12-hpa"
SCENARIO = "hpa-stale-scale-target"


def create(group, manifest):
    return json.loads(kube("-n", group, "create", "-f", "-", "-o", "json", manifest=manifest))


def observe(group, healthy):
    deadline = time.monotonic() + 140
    while time.monotonic() < deadline:
        observed = time.time()
        obj = json.loads(kube("-n", group, "get", "hpa", NAME, "-o", "json"))
        status = obj.get("status", {})
        checks = {entry["type"]: entry for entry in status.get("conditions", [])}
        able = checks.get("AbleToScale", {})
        cpu = next((metric["resource"]["current"].get("averageUtilization")
                    for metric in (status.get("currentMetrics") or [])
                    if metric.get("resource", {}).get("name") == "cpu"), None)
        target = obj["spec"]["scaleTargetRef"]["name"]
        if (
            healthy and target == NAME and able.get("status") == "True"
            and checks.get("ScalingActive", {}).get("status") == "True" and cpu is not None
            or not healthy and target == f"{NAME}-absent" and able.get("status") == "False"
            and able.get("reason") == "FailedGetScale"
        ):
            available = time.time()
            cutoff = time.time()
            while cutoff <= available:
                cutoff = time.time()
            return {
                "uid": obj["metadata"]["uid"], "target_name": target,
                "able": able["status"], "reason": able["reason"], "cpu_utilization": cpu,
                "scaling_active": checks.get("ScalingActive", {}).get("status"),
                "observed_at": observed, "available_at": available, "prediction_time": cutoff,
            }
        time.sleep(2)
    raise RuntimeError(f"HPA state did not converge: {checks}")


def change(group, name):
    started = time.time()
    obj = json.loads(kube("-n", group, "patch", "hpa", NAME, "--type=merge", "-p",
                          json.dumps({"spec": {"scaleTargetRef": {"name": name}}}), "-o", "json"))
    return {"target_uid": obj["metadata"]["uid"], "started_at": started, "finished_at": time.time()}


def observe_with_metrics(group, healthy):
    outcome = observe(group, healthy)
    items = json.loads(kube("-n", group, "get", "pods", "-l", f"app={NAME}", "-o", "json"))["items"]
    live, = [item for item in items if not item["metadata"].get("deletionTimestamp")]
    uid = live["metadata"]["uid"]
    metric = pod_telemetry(group, uid, outcome["available_at"], workload_name=NAME)
    confirmed = observe(group, healthy)
    if confirmed["uid"] != outcome["uid"]:
        raise ValueError("HPA object changed during measurement")
    return {**confirmed, "initial_outcome_available_at": outcome["available_at"], "workload_metric": metric}


def collect(group, split, metrics=False):
    kube("create", "namespace", group)
    try:
        labels = {"app": NAME}
        target = create(group, {
            "apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": NAME},
            "spec": {"replicas": 1, "selector": {"matchLabels": labels}, "template": {
                "metadata": {"labels": labels}, "spec": {"containers": [{
                    "name": NAME, "image": IMAGE, "imagePullPolicy": "Never",
                    "resources": {"requests": {"cpu": "20m"}},
                }]},
            }},
        })
        create(group, {
            "apiVersion": "autoscaling/v2", "kind": "HorizontalPodAutoscaler", "metadata": {"name": NAME},
            "spec": {"scaleTargetRef": {"apiVersion": "apps/v1", "kind": "Deployment", "name": NAME},
                     "minReplicas": 1, "maxReplicas": 2,
                     "metrics": [{"type": "Resource", "resource": {"name": "cpu", "target": {
                         "type": "Utilization", "averageUtilization": 80,
                     }}}]},
        })
        capture = observe_with_metrics if metrics else observe
        normal = capture(group, True)
        injection = change(group, f"{NAME}-absent")
        fault = capture(group, False)
        restore = change(group, NAME)
        recovery = capture(group, True)
        return {"group_id": group, "split": split, "deployment_uid": target["metadata"]["uid"],
                "normal": normal, "fault": fault, "recovery": recovery, "injection": injection,
                "restore": restore, "review_status": "pending_independent_review"}
    finally:
        kube("delete", "namespace", group, "--wait=false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--workload-metrics", action="store_true")
    parser.add_argument("--train-groups", type=int, default=3,
                        help="Number of distinct Train namespaces to collect (default: 3 for pilot)")
    parser.add_argument("--validation-groups", type=int, default=2,
                        help="Number of distinct Validation namespaces to collect (default: 2 for pilot)")
    args = parser.parse_args()
    if args.train_groups < 1 or args.validation_groups < 1:
        parser.error("Train and Validation group counts must both be positive")
    if [n["metadata"]["name"] for n in json.loads(kube("get", "nodes", "-o", "json"))["items"]] != ["kind-control-plane"]:
        raise RuntimeError("Expected isolated kind")
    kube("top", "nodes")
    args.output.mkdir(parents=True, exist_ok=False)
    run = uuid4().hex[:8]
    jobs = [(f"gnn12-hpa-{run}-{split}-{index}", split, args.workload_metrics)
            for split, count in (("train", args.train_groups),
                                 ("validation", args.validation_groups))
            for index in range(count)]
    hashes = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for row in pool.map(lambda job: collect(*job), jobs):
            blob = (json.dumps(row, indent=2) + "\n").encode()
            name = row["group_id"] + ".json"
            (args.output / name).write_bytes(blob)
            hashes[name] = hashlib.sha256(blob).hexdigest()
            print(f"Collected {name}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "scenario_id": SCENARIO, "status": "pending_independent_review", "files": hashes,
        "test_materialized": False, "training_authorized": False,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
