"""Collect availability traces for StatefulSet and DaemonSet in local kind."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from collect_gnn1_deployment_sandbox import IMAGE, kube
from collect_gnn12_joint_topology_sandbox import api_proxy, capture_frame
from collect_gnn12_api_metrics import append_timings

NAME = "gnn12-controller"


def get(namespace, kind, name=NAME):
    return json.loads(kube("-n", namespace, "get", kind, name, "-o", "json"))


def observe(namespace, kind, ready):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        observed = time.time()
        obj = get(namespace, kind)
        uid = obj["metadata"]["uid"]
        status = obj["status"]
        pods = json.loads(kube("-n", namespace, "get", "pods", "-l", f"app={NAME}", "-o", "json"))["items"]
        live = [pod for pod in pods if not pod["metadata"].get("deletionTimestamp")
                and any(owner["uid"] == uid for owner in pod["metadata"].get("ownerReferences", []))]
        pod_ids = [pod["metadata"]["uid"] for pod in live]
        ready_pods = [pod["metadata"]["uid"] for pod in live
                      if any(c["type"] == "Ready" and c["status"] == "True"
                             for c in pod["status"].get("conditions", []))]
        reported = status.get("readyReplicas", 0) if kind == "statefulset" else status.get("numberReady", 0)
        if (status.get("observedGeneration") == obj["metadata"]["generation"]
                and len(pod_ids) == len(ready_pods) == reported == int(ready)):
            available = time.time()
            cutoff = time.time()
            while cutoff <= available:
                cutoff = time.time()
            return {
                "uid": uid, "class": obj["kind"], "pods": pod_ids, "ready_pods": ready_pods,
                "observed_at": observed, "available_at": available, "prediction_time": cutoff,
                "observed_ready_count": reported,
            }
        time.sleep(1)
    raise RuntimeError(f"Controller state did not converge: {kind} {status}")


def change(namespace, kind, ready):
    if kind == "statefulset":
        patch = {"spec": {"replicas": int(ready)}}
    else:
        patch = {"spec": {"template": {"spec": {"nodeSelector": {
            "gnn12.invalid/blocked": None if ready else "true",
        }}}}}
    started = time.time()
    obj = json.loads(kube("-n", namespace, "patch", kind, NAME, "--type=merge",
                          "-p", json.dumps(patch), "-o", "json"))
    return {"target_uid": obj["metadata"]["uid"], "started_at": started, "finished_at": time.time()}


def collect(namespace, split, kind, api_metrics=False, proxy=None):
    kube("create", "namespace", namespace)
    try:
        labels = {"app": NAME}
        spec = {
            "selector": {"matchLabels": labels},
            "template": {"metadata": {"labels": labels}, "spec": {"containers": [{
                "name": NAME, "image": IMAGE, "imagePullPolicy": "Never",
                "readinessProbe": {"tcpSocket": {"port": 11211}, "periodSeconds": 1},
            }]}},
        }
        if kind == "statefulset":
            kube("-n", namespace, "create", "-f", "-", manifest={
                "apiVersion": "v1", "kind": "Service", "metadata": {"name": NAME},
                "spec": {"clusterIP": "None", "selector": labels, "ports": [{"port": 11211}]},
            })
            spec.update(serviceName=NAME, replicas=1)
        kube("-n", namespace, "create", "-f", "-", manifest={
            "apiVersion": "apps/v1", "kind": "StatefulSet" if kind == "statefulset" else "DaemonSet",
            "metadata": {"name": NAME}, "spec": spec,
        })
        frames = {}
        early_availability = {}

        def capture(phase, healthy):
            initial = observe(namespace, kind, healthy)
            uid = initial["uid"]
            if not proxy:
                return append_timings(initial, {uid: (namespace, kind, NAME, uid)}, api_metrics)
            frames[phase] = [capture_frame(namespace, proxy) for _ in range(3)]
            outcome = observe(namespace, kind, healthy)
            if outcome["uid"] != uid or outcome["pods"] != initial["pods"]:
                raise ValueError("Controller or child identity changed during graph telemetry capture")
            if not initial["observed_at"] <= initial["available_at"] < frames[phase][0]["cutoff"] < outcome["observed_at"]:
                raise ValueError("Controller telemetry overlaps the label witness")
            early_availability[phase] = {field: initial[field] for field in (
                "uid", "class", "observed_at", "available_at", "observed_ready_count",
            )}
            return outcome

        normal = capture("normal", True)
        injection = change(namespace, kind, False)
        fault = capture("fault", False)
        restore = change(namespace, kind, True)
        recovery = capture("recovery", True)
        row = {"group_id": namespace, "split": split, "normal": normal, "fault": fault,
               "recovery": recovery, "injection": injection, "restore": restore,
               "review_status": "pending_independent_review"}
        if proxy:
            row["phases"] = {phase: {"frames": frames[phase], "confirmed": row[phase]} for phase in frames}
            row["early_controller_availability"] = early_availability
        return row
    finally:
        kube("delete", "namespace", namespace, "--wait=false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", required=True, action="store_true")
    parser.add_argument("--api-metrics", action="store_true")
    parser.add_argument("--entity-history", action="store_true")
    args = parser.parse_args()
    if args.api_metrics and args.entity_history:
        parser.error("Choose one telemetry mode")
    nodes = json.loads(kube("get", "nodes", "-o", "json"))["items"]
    if [node["metadata"]["name"] for node in nodes] != ["kind-control-plane"]:
        raise RuntimeError("Expected the dedicated local kind node")
    args.output.mkdir(parents=True, exist_ok=False)
    run = uuid4().hex[:8]
    jobs = [(f"gnn12-ctrl-{run}-{kind}-{split}-{index}", split, kind, args.api_metrics)
            for kind in ("statefulset", "daemonset")
            for split, count in (("train", 3), ("validation", 2))
            for index in range(count)]
    hashes = {}
    with api_proxy(args.entity_history) as proxy, ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(lambda job: collect(*job, proxy), jobs):
            path = args.output / (row["group_id"] + ".json")
            payload = (json.dumps(row, indent=2) + "\n").encode()
            path.write_bytes(payload)
            hashes[path.name] = hashlib.sha256(payload).hexdigest()
            print(f"Collected {row['group_id']}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "scenario_id": "controller-availability-loss",
        "status": "pending_independent_review", "test_materialized": False,
        "training_authorized": False, "files": hashes,
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
