"""Collect sandbox workload startup failures caused by missing fixture keys."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from collect_gnn1_deployment_sandbox import IMAGE, kube
from collect_gnn12_api_metrics import append_timings
from collect_gnn12_joint_topology_sandbox import api_proxy, capture_frame

NAME = "gnn12-fixture"
VALUE = "Zml4dHVyZQ=="


def read(namespace, kind, name):
    return json.loads(kube("-n", namespace, "get", kind, name, "-o", "json"))


def create(namespace, kind, name, **fields):
    kube("-n", namespace, "create", "-f", "-", manifest={
        "apiVersion": "v1", "kind": kind, "metadata": {"name": name}, **fields,
    })


def observe(namespace, kind, pod_name, ready):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        start = time.time()
        obj = read(namespace, kind, NAME)
        pod = read(namespace, "pod", pod_name)
        statuses = pod["status"].get("containerStatuses", [])
        state = statuses[0]["state"] if statuses else {}
        blocked = state.get("waiting", {})
        if (ready and statuses and statuses[0].get("ready") and "running" in state
                or not ready and blocked.get("reason") == "CreateContainerConfigError"
                and "key fixture" in blocked.get("message", "") and NAME in blocked.get("message", "")):
            available = time.time()
            cutoff = time.time()
            while cutoff <= available:
                cutoff = time.time()
            return {
                "config_uid": obj["metadata"]["uid"], "pod_uid": pod["metadata"]["uid"],
                "key_present": "fixture" in obj.get("data", {}),
                "pod_ready": ready, "waiting_reason": blocked.get("reason"),
                "observed_at": start, "available_at": available, "prediction_time": cutoff,
            }
        time.sleep(1)
    raise RuntimeError(f"Startup condition did not converge for {kind}: {state}")


def set_key(namespace, kind, value):
    started = time.time()
    obj = json.loads(kube("-n", namespace, "patch", kind, NAME, "--type=merge",
                          "-p", json.dumps({"data": {"fixture": value}}), "-o", "json"))
    return {"target_uid": obj["metadata"]["uid"], "started_at": started, "finished_at": time.time()}


def consumer(namespace, kind, name):
    ref = "configMapKeyRef" if kind == "ConfigMap" else "secretKeyRef"
    create(namespace, "Pod", name, spec={
        "restartPolicy": "Never",
        "containers": [{
            "name": "consumer", "image": IMAGE, "imagePullPolicy": "Never",
            "command": ["sh", "-c", 'test "$FIXTURE" = fixture && exec sleep 600'],
            "env": [{"name": "FIXTURE", "valueFrom": {ref: {"key": "fixture", "name": NAME}}}],
        }],
    })


def trace(namespace, kind, api_metrics=False, proxy=None):
    value = "fixture" if kind == "ConfigMap" else VALUE
    resource = kind.lower()
    create(namespace, kind, NAME, data={"fixture": value})
    healthy_pod = f"{resource}-baseline"
    blocked_pod = f"{resource}-under-test"
    consumer(namespace, kind, healthy_pod)
    frames = {}
    early_consumer_observations = {}

    def capture(phase, pod, healthy):
        initial = observe(namespace, resource, pod, healthy)
        uid = initial["config_uid"]
        if not proxy:
            return append_timings(initial, {uid: (namespace, resource, NAME, uid)}, api_metrics)
        frames[phase] = [capture_frame(namespace, proxy, ("configmaps", "secrets")) for _ in range(3)]
        outcome = observe(namespace, resource, pod, healthy)
        if (outcome["config_uid"], outcome["pod_uid"]) != (uid, initial["pod_uid"]):
            raise ValueError("Fixture or consumer UID changed during temporal capture")
        if not initial["observed_at"] <= initial["available_at"] < frames[phase][0]["cutoff"] < outcome["observed_at"]:
            raise ValueError("Consumer observation is not available before the first frame")
        early_consumer_observations[phase] = {
            field: initial[field] for field in
            ("config_uid", "pod_uid", "pod_ready", "waiting_reason", "observed_at", "available_at")
        }
        return {**outcome, "uid": uid, "class": kind}

    normal = capture("normal", healthy_pod, True)
    injection = set_key(namespace, resource, None)
    consumer(namespace, kind, blocked_pod)
    fault = capture("fault", blocked_pod, False)
    restore = set_key(namespace, resource, value)
    recovery = capture("recovery", blocked_pod, True)
    row = {"root_class": kind, "normal": normal, "fault": fault, "recovery": recovery,
           "injection": injection, "restore": restore}
    if proxy:
        row["phases"] = {phase: {"confirmed": row[phase], "frames": frames[phase]} for phase in frames}
        row["early_consumer_observations"] = early_consumer_observations
    return row


def collect(namespace, split, api_metrics=False, kind=None, proxy=None):
    kube("create", "namespace", namespace)
    try:
        common = {"group_id": namespace, "split": split, "review_status": "pending_independent_review"}
        if kind:
            return {**common, **trace(namespace, kind, api_metrics, proxy)}
        return {**common, "traces": [trace(namespace, kind, api_metrics) for kind in ("ConfigMap", "Secret")]}
    finally:
        kube("delete", "namespace", namespace, "--wait=false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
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
    kinds = ("ConfigMap", "Secret") if args.entity_history else (None,)
    jobs = [(f"gnn12-config-{run}-{str(kind).lower()}-{split}-{index}", split, args.api_metrics, kind)
            for kind in kinds for split, count in (("train", 3), ("validation", 2)) for index in range(count)]
    hashes = {}
    with api_proxy(args.entity_history) as proxy, ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(lambda job: collect(*job, proxy), jobs):
            path = args.output / (row["group_id"] + ".json")
            payload = (json.dumps(row, indent=2) + "\n").encode()
            path.write_bytes(payload)
            hashes[path.name] = hashlib.sha256(payload).hexdigest()
            print(f"Collected {row['group_id']}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "scenario_id": "required-fixture-key-missing",
        "status": "pending_independent_review", "test_materialized": False,
        "training_authorized": False, "files": hashes,
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
