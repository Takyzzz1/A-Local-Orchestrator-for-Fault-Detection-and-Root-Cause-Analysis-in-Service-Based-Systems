"""Collect reviewed-intake candidates in distinct local kind sandbox namespaces."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from collect_gnn1_deployment_sandbox import IMAGE, NAME, kube, scale, window
from collect_gnn12_api_metrics import resource_timings

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/gnn12-sandbox-data-protocol-v1.json"
SERVICE = "gnn12-backend"
CLIENT = "gnn12-client"
POD_SCENARIO = "pod-readiness-loss-service-unavailable"
POD_CONTROL_SCENARIO = "pod-readiness-no-injection-control"
PROBE = r"""exec 3<>/dev/tcp/gnn12-backend/11211 || exit 10
printf 'version\r\n' >&3
IFS= read -r -t 2 line <&3 || exit 10
[[ "$line" == VERSION* ]] || exit 11"""


def create(namespace, manifest):
    return json.loads(kube("-n", namespace, "create", "-f", "-", "-o", "json", manifest=manifest))


def wait_for_client(namespace):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        pod = json.loads(kube("-n", namespace, "get", "pod", CLIENT, "-o", "json"))
        if any(c["type"] == "Ready" and c["status"] == "True"
               for c in pod["status"].get("conditions", [])):
            return
        time.sleep(1)
    raise RuntimeError(f"Probe client did not start: {pod['status']}")


def snapshot(namespace, deployment_uid):
    start = time.time()
    resources = json.loads(kube(
        "-n", namespace, "get", "deployment,replicaset,pod,service,endpointslice", "-o", "json"
    ))["items"]
    deployment = next(item for item in resources if item["kind"] == "Deployment")
    service = next(item for item in resources if item["kind"] == "Service")
    client = next(item for item in resources if item["metadata"]["name"] == CLIENT and item["kind"] == "Pod")
    client_ready = any(
        condition["type"] == "Ready" and condition["status"] == "True"
        for condition in client["status"].get("conditions", [])
    )
    replicasets = {
        item["metadata"]["uid"] for item in resources if item["kind"] == "ReplicaSet"
        and any(owner["uid"] == deployment_uid for owner in item["metadata"].get("ownerReferences", []))
    }
    pods = [
        {
            "uid": item["metadata"]["uid"],
            "terminating": bool(item["metadata"].get("deletionTimestamp")),
            "ready": any(c["type"] == "Ready" and c["status"] == "True"
                         for c in item["status"].get("conditions", [])),
        }
        for item in resources if item["kind"] == "Pod"
        and any(owner["uid"] in replicasets for owner in item["metadata"].get("ownerReferences", []))
    ]
    service_uid = service["metadata"]["uid"]
    ready_endpoints = [
        endpoint["targetRef"]["uid"] for item in resources if item["kind"] == "EndpointSlice"
        and any(owner["uid"] == service_uid for owner in item["metadata"].get("ownerReferences", []))
        for endpoint in (item.get("endpoints") or [])
        if endpoint.get("conditions", {}).get("ready") and endpoint.get("targetRef", {}).get("uid")
    ]
    if not client_ready:
        raise RuntimeError("Probe client lost readiness")
    try:
        kube("-n", namespace, "exec", CLIENT, "--", "timeout", "4", "bash", "-c", PROBE)
        probe = "success"
    except subprocess.CalledProcessError as error:
        if not any(f"command terminated with exit code {code}" in error.stderr for code in (10, 124)):
            raise
        probe = "no_response"
    return {
        "observed_at": start,
        "available_at": time.time(),
        "deployment_uid": deployment["metadata"]["uid"],
        "service_uid": service_uid,
        "available_replicas": deployment["status"].get("availableReplicas", 0),
        "selector_matches_template": all(
            deployment["spec"]["template"]["metadata"]["labels"].get(key) == value
            for key, value in service["spec"]["selector"].items()
        ),
        "pods": pods,
        "ready_service_endpoint_pod_uids": sorted(set(ready_endpoints)),
        "probe": probe,
    }


def consistent_observation(item, replicas):
    ready = {pod["uid"] for pod in item["pods"] if pod["ready"] and not pod["terminating"]}
    return (
        item["available_replicas"] == replicas and item["selector_matches_template"]
        and item["probe"] == ("success" if replicas else "no_response")
        and len(ready) == replicas and set(item["ready_service_endpoint_pod_uids"]) == ready
    )


def observed_window(namespace, deployment_uid, replicas):
    samples = []
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        item = snapshot(namespace, deployment_uid)
        if consistent_observation(item, replicas):
            samples.append(item)
            if len(samples) == 3:
                return samples
        else:
            samples.clear()
        time.sleep(0.5)
    raise RuntimeError(f"Replica, endpoint and probe state did not converge: {item}")


def pod_telemetry(namespace, pod_uid, after, workload_name=NAME):
    deadline = time.monotonic() + 65
    while time.monotonic() < deadline:
        pods = json.loads(kube("-n", namespace, "get", "pods", "-l", f"app={workload_name}", "-o", "json"))["items"]
        if len(pods) != 1 or pods[0]["metadata"]["uid"] != pod_uid:
            raise ValueError("Pod identity changed while collecting CPU/memory")
        pod_name = pods[0]["metadata"]["name"]
        url = f"/apis/metrics.k8s.io/v1beta1/namespaces/{namespace}/pods/{pod_name}"
        try:
            metrics = json.loads(kube("get", "--raw", url))
        except subprocess.CalledProcessError as error:
            if "(NotFound)" not in error.stderr:
                raise
            time.sleep(2)
            continue
        available = time.time()
        measured = datetime.fromisoformat(metrics["timestamp"]).timestamp()
        span = metrics["window"]
        if not span.endswith("s"):
            raise ValueError(f"Unexpected metrics window: {span}")
        start = measured - float(span[:-1])
        if start >= after and measured <= available:
            still = json.loads(kube("-n", namespace, "get", "pod", pod_name, "-o", "json"))
            if still["metadata"]["uid"] != pod_uid or still["metadata"].get("deletionTimestamp"):
                raise ValueError("Pod replacement during metrics collection")
            usage = next(item["usage"] for item in metrics["containers"] if item["name"] == workload_name)
            return {"pod_uid": pod_uid, "source_locator": url, "window_start": start,
                    "observed_at": measured, "available_at": available, "cpu": usage["cpu"],
                    "memory": usage["memory"]}
        time.sleep(2)
    raise RuntimeError("No fresh Pod CPU/memory metric within the observed phase")


def observe_entity_history(namespace, deployment_uid, replicas, seed):
    targets = {
        deployment_uid: ("deployment", NAME),
        seed["service_uid"]: ("service", SERVICE),
    }
    pods = json.loads(kube("-n", namespace, "get", "pods", "-l", f"app={NAME}", "-o", "json"))["items"]
    pods = {pod["metadata"]["uid"]: pod["metadata"]["name"] for pod in pods
            if not pod["metadata"].get("deletionTimestamp")}
    targets.update({item["uid"]: ("pod", pods[item["uid"]]) for item in seed["pods"]
                    if not item["terminating"]})
    frames, readings = [], []
    for _ in range(3):
        start = time.time()
        telemetry = {
            uid: resource_timings(namespace, kind, name, uid, count=1)[0]
            for uid, (kind, name) in targets.items()
        }
        sample = snapshot(namespace, deployment_uid)
        if (
            not consistent_observation(sample, replicas) or sample["service_uid"] != seed["service_uid"]
            or {pod["uid"] for pod in sample["pods"]} != set(targets) - {deployment_uid, seed["service_uid"]}
        ):
            raise ValueError("Resource topology changed during temporal telemetry capture")
        cutoff = time.time()
        while cutoff <= sample["available_at"]:
            cutoff = time.time()
        frames.append(sample)
        readings.append({"start": start, "cutoff": cutoff, "telemetry_by_entity": telemetry})
    return frames, readings


def collect(group, split, scenario_id, control=False, metrics=False, api_metrics=False, entity_history=False):
    namespace = group
    pod_fault = scenario_id in (POD_SCENARIO, POD_CONTROL_SCENARIO)
    readiness = {"tcpSocket": {"port": 11211}}
    if pod_fault:
        readiness = {"exec": {"command": [
            "bash", "-c", "test ! -e /tmp/gnn12-unready && exec 3<>/dev/tcp/127.0.0.1/11211",
        ]}}
    kube("create", "namespace", namespace)
    try:
        labels = {"app": NAME}
        container = {"name": NAME, "image": IMAGE, "imagePullPolicy": "Never"}
        deployment = create(namespace, {
            "apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": NAME},
            "spec": {"replicas": 1, "selector": {"matchLabels": labels}, "template": {
                "metadata": {"labels": labels}, "spec": {"containers": [{
                    **container, "readinessProbe": {**readiness, "periodSeconds": 1},
                }]},
            }},
        })
        deployment_uid = deployment["metadata"]["uid"]
        create(namespace, {
            "apiVersion": "v1", "kind": "Service", "metadata": {"name": SERVICE},
            "spec": {"selector": labels, "ports": [{"port": 11211}]},
        })
        create(namespace, {
            "apiVersion": "v1", "kind": "Pod", "metadata": {"name": CLIENT},
            "spec": {"containers": [{**container, "command": ["sleep", "3600"]}]},
        })
        wait_for_client(namespace)
        samples = {}
        cutoffs = {}
        telemetry = {}
        api_by_phase = {}
        histories = {}
        phases = (
            (("baseline", 1), ("control", 1), ("followup", 1)) if control
            else (("baseline", 1), ("fault", 0), ("recovery", 1))
        )
        for phase, replicas in phases:
            if not pod_fault:
                window(namespace, replicas)
            samples[phase] = observed_window(namespace, deployment_uid, replicas)
            if entity_history:
                samples[phase], histories[phase] = observe_entity_history(
                    namespace, deployment_uid, replicas, samples[phase][-1],
                )
            if api_metrics:
                service_uid = samples[phase][-1]["service_uid"]
                api_by_phase[phase] = {
                    deployment_uid: resource_timings(namespace, "deployment", NAME, deployment_uid),
                    service_uid: resource_timings(namespace, "service", SERVICE, service_uid),
                }
                confirmed = snapshot(namespace, deployment_uid)
                if not consistent_observation(confirmed, replicas) or confirmed["service_uid"] != service_uid:
                    raise ValueError("Outcome changed during workload API sampling")
                samples[phase][-1] = confirmed
            if metrics:
                pod_uid, = {pod["uid"] for pod in samples[phase][-1]["pods"]}
                telemetry[phase] = pod_telemetry(namespace, pod_uid, samples[phase][-1]["available_at"])
                followup = snapshot(namespace, deployment_uid)
                if not consistent_observation(followup, replicas) or [
                    pod["uid"] for pod in followup["pods"]
                ] != [pod_uid]:
                    raise ValueError("Pod phase changed before the CPU/memory cutoff")
                samples[phase][-1] = followup
            cutoffs[phase] = time.time()
            if phase == "baseline" and not control:
                if pod_fault:
                    pods = json.loads(kube("-n", namespace, "get", "pods", "-l", f"app={NAME}", "-o", "json"))["items"]
                    if len(pods) != 1:
                        raise ValueError("Expected one sandbox backend Pod")
                    backend = pods[0]["metadata"]["name"]
                    injection = set_pod_readiness(namespace, backend, False)
                else:
                    injection = scale(namespace, 0)
            if phase == "fault":
                restore = set_pod_readiness(namespace, backend, True) if pod_fault else scale(namespace, 1)
        row = {
            "incident_id": group, "group_id": group, "split": split,
            "scenario_id": scenario_id,
            "samples": samples, "cutoffs": cutoffs, "review_status": "pending_independent_review",
        }
        if metrics:
            row["pod_metrics"] = telemetry
        if api_metrics:
            row["api_metrics_by_phase"] = api_by_phase
        if entity_history:
            row["entity_histories"] = histories
        if control:
            verify_control(row)
        else:
            row.update(injection=injection, restore=restore)
            verify_trace(row)
        return row
    finally:
        kube("delete", "namespace", namespace, "--wait=false")


def verify_trace(row):
    samples = row["samples"]
    cutoffs = row["cutoffs"]
    for field in ("deployment_uid", "service_uid"):
        if len({item[field] for values in samples.values() for item in values}) != 1:
            raise ValueError(f"Changed identity: {field}")
    after = {"baseline": 0, "fault": row["injection"]["finished_at"], "recovery": row["restore"]["finished_at"]}
    for phase, replicas in (("baseline", 1), ("fault", 0), ("recovery", 1)):
        if len(samples[phase]) != 3:
            raise ValueError("Incomplete observation window")
        previous = after[phase]
        for item in samples[phase]:
            if not previous < item["observed_at"] <= item["available_at"] < cutoffs[phase]:
                raise ValueError("Observation crosses cutoff or phase boundary")
            if not consistent_observation(item, replicas):
                raise ValueError("Replica, endpoint and probe observations disagree")
            previous = item["available_at"]
    if not cutoffs["baseline"] < row["injection"]["started_at"] <= row["injection"]["finished_at"] < cutoffs["fault"] < row["restore"]["started_at"] <= row["restore"]["finished_at"] < cutoffs["recovery"]:
        raise ValueError("Intervention crosses decision cutoff")
    if row["scenario_id"] == POD_SCENARIO:
        verify_stable_pod(samples)


def verify_stable_pod(samples):
    observations = [item["pods"] for values in samples.values() for item in values]
    if any(len(pods) != 1 or pods[0]["terminating"] for pods in observations):
        raise ValueError("Expected the same live Pod throughout the scenario")
    if len({pods[0]["uid"] for pods in observations}) != 1:
        raise ValueError("Pod UID changed during readiness scenario")


def set_pod_readiness(namespace, pod, ready):
    start = time.time()
    command = ["rm", "-f"] if ready else ["touch"]
    kube("-n", namespace, "exec", pod, "--", *command, "/tmp/gnn12-unready")
    return {"started_at": start, "finished_at": time.time(), "requested_ready": ready}


def verify_control(row):
    previous = 0
    identities = set()
    for phase in ("baseline", "control", "followup"):
        samples = row["samples"][phase]
        if len(samples) != 3:
            raise ValueError("Incomplete control observation window")
        cutoff = row["cutoffs"][phase]
        for item in samples:
            if not previous < item["observed_at"] <= item["available_at"] < cutoff:
                raise ValueError("Control observation crosses cutoff")
            if not consistent_observation(item, 1):
                raise ValueError("Normal control lost backend health")
            identities.add((item["deployment_uid"], item["service_uid"]))
            previous = item["available_at"]
        previous = cutoff
    if len(identities) != 1:
        raise ValueError("Control identity changed")
    if row["scenario_id"] == POD_CONTROL_SCENARIO:
        verify_stable_pod(row["samples"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--controls", action="store_true", help="Collect separate no-injection groups")
    parser.add_argument("--pod-readiness", action="store_true", help="Collect same-UID Pod readiness incidents")
    parser.add_argument("--pod-metrics", action="store_true", help="Capture independent Pod CPU/memory telemetry")
    parser.add_argument("--api-metrics", action="store_true")
    parser.add_argument("--entity-history", action="store_true")
    args = parser.parse_args()
    if args.pod_metrics and not args.pod_readiness:
        parser.error("--pod-metrics requires --pod-readiness")
    if args.api_metrics and (args.controls or args.pod_readiness):
        parser.error("--api-metrics applies to the Deployment fault scenario")
    if args.entity_history and (args.controls or args.pod_metrics or args.api_metrics):
        parser.error("--entity-history requires a single dedicated telemetry collection mode")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
    contract = ROOT / protocol["class_config"]
    if hashlib.sha256(contract.read_bytes()).hexdigest() != protocol["class_config_sha256"]:
        raise ValueError("Frozen V8 class contract changed")
    nodes = json.loads(kube("get", "nodes", "-o", "json"))["items"]
    if [node["metadata"]["name"] for node in nodes] != ["kind-control-plane"]:
        raise RuntimeError("Expected the dedicated single-node kind sandbox")
    args.output.mkdir(parents=True, exist_ok=False)
    run = uuid4().hex[:8]
    pilot = protocol["pilot"]
    scenario = POD_SCENARIO if args.pod_readiness else pilot["scenario_id"]
    if args.controls:
        scenario = POD_CONTROL_SCENARIO if args.pod_readiness else "no-injection-control"
    jobs = [
        (f"gnn12-{run}-{split}-{index}", split, scenario, args.controls, args.pod_metrics,
         args.api_metrics, args.entity_history)
        for split in ("train", "validation")
        for index in range(pilot[f"{split}_groups"])
    ]
    files = {}
    errors = []
    with ThreadPoolExecutor(max_workers=5 if args.pod_metrics else 3) as workers:
        for job, future in zip(jobs, [workers.submit(collect, *job) for job in jobs]):
            try:
                row = future.result()
            except (RuntimeError, ValueError, subprocess.SubprocessError) as error:
                errors.append(f"{job[0]}: {error} {getattr(error, 'stderr', '')}")
                continue
            path = args.output / f"{row['group_id']}.json"
            path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            print(f"Collected {row['group_id']}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "status": ("no_injection_controls_pending_independent_review" if args.controls
                   else "controlled_candidates_pending_independent_review"),
        "test_materialized": False, "training_authorized": False,
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "files": files, "errors": errors,
    }, indent=2) + "\n", encoding="utf-8")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
