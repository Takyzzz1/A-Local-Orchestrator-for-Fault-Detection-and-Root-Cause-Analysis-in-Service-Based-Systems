"""Capture joint workload/traffic topology in isolated kind incident groups."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from uuid import uuid4

from collect_gnn1_deployment_sandbox import IMAGE, kube
from collect_gnn12_access_outcomes_sandbox import NAME as QUOTA_NAME, patch as patch_quota, quota_snapshot
from collect_gnn12_propagation_sandbox import wait_for_client
from collect_gnn12_traffic_outcomes_sandbox import BACKEND, INGRESS_CLASS, create, modify, observer

NAMESPACED_KINDS = (
    "deployments,replicasets,pods,services,endpointslices,networkpolicies,"
    "ingresses,gateways,httproutes,horizontalpodautoscalers,statefulsets,daemonsets"
)
API = {
    "Namespace": ("/api/v1", "namespaces"),
    "Pod": ("/api/v1", "pods"), "Service": ("/api/v1", "services"),
    "ConfigMap": ("/api/v1", "configmaps"), "Secret": ("/api/v1", "secrets"),
    "ServiceAccount": ("/api/v1", "serviceaccounts"),
    "Role": ("/apis/rbac.authorization.k8s.io/v1", "roles"),
    "RoleBinding": ("/apis/rbac.authorization.k8s.io/v1", "rolebindings"),
    "Deployment": ("/apis/apps/v1", "deployments"),
    "ReplicaSet": ("/apis/apps/v1", "replicasets"),
    "StatefulSet": ("/apis/apps/v1", "statefulsets"),
    "DaemonSet": ("/apis/apps/v1", "daemonsets"),
    "EndpointSlice": ("/apis/discovery.k8s.io/v1", "endpointslices"),
    "NetworkPolicy": ("/apis/networking.k8s.io/v1", "networkpolicies"),
    "Ingress": ("/apis/networking.k8s.io/v1", "ingresses"),
    "Gateway": ("/apis/gateway.networking.k8s.io/v1", "gateways"),
    "HTTPRoute": ("/apis/gateway.networking.k8s.io/v1", "httproutes"),
    "HorizontalPodAutoscaler": ("/apis/autoscaling/v2", "horizontalpodautoscalers"),
    "PersistentVolumeClaim": ("/api/v1", "persistentvolumeclaims"),
    "PersistentVolume": ("/api/v1", "persistentvolumes"),
    "StorageClass": ("/apis/storage.k8s.io/v1", "storageclasses"),
}


@contextmanager
def api_proxy(enabled):
    if not enabled:
        yield None
        return
    process = subprocess.Popen(
        ["kubectl", "--context", "kind-kind", "proxy", "--address=127.0.0.1", "--port=0"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        address = process.stdout.readline().strip()
        match = re.fullmatch(r"Starting to serve on (127\.0\.0\.1:\d+)", address)
        if not match:
            raise RuntimeError(f"Local Kubernetes proxy did not start: {address}")
        yield "http://" + match.group(1)
    finally:
        process.terminate()
        process.wait(timeout=10)
        process.stdout.close()


def read_metrics(proxy, objects):
    by_uid = {}
    for item in objects:
        prefix, plural = API[item["kind"]]
        scope = f'/namespaces/{item["namespace"]}' if item["namespace"] else ""
        path = f'{prefix}{scope}/{plural}/{item["name"]}'
        started = time.time()
        clock = time.perf_counter()
        with urlopen(proxy + path, timeout=5) as response:
            raw = response.read()
        elapsed = time.perf_counter() - clock
        available = time.time()
        if json.loads(raw)["metadata"]["uid"] != item["uid"]:
            raise ValueError("Resource changed identity between topology and telemetry reads")
        by_uid[item["uid"]] = {
            "observed_at": started, "available_at": available, "source_locator": path,
            "feature_values": {"api_read_seconds": elapsed},
        }
    return by_uid


def capture_frame(namespace, proxy=None, extra_resources=(), cluster_targets=()):
    for attempt in range(3):
        try:
            return _read_frame(namespace, proxy, extra_resources, cluster_targets)
        except HTTPError as error:
            if error.code != 404 or attempt == 2:
                raise
    raise RuntimeError("Topology did not stabilize")


def _read_frame(namespace, proxy, extra_resources, cluster_targets):
    start = time.time()
    obj = json.loads(kube("get", "namespace", namespace, "-o", "json"))
    resource_list = ",".join((NAMESPACED_KINDS, *extra_resources))
    resources = json.loads(kube("-n", namespace, "get", resource_list, "-o", "json"))["items"]
    resources.extend(json.loads(kube("get", kind, name, "-o", "json"))
                     for kind, name in cluster_targets)
    available = time.time()
    trimmed = []
    for item in [obj, *resources]:
        meta = item["metadata"]
        if meta.get("deletionTimestamp"):
            continue
        trimmed.append({
            "kind": item["kind"],
            "uid": meta["uid"],
            "name": meta["name"],
            "namespace": meta.get("namespace"),
            "labels": meta.get("labels", {}),
            "owners": [{"uid": ref["uid"], "kind": ref["kind"]} for ref in meta.get("ownerReferences", [])],
            "spec": item["spec"] if item["kind"] in ("Ingress", "Gateway", "HTTPRoute", "NetworkPolicy",
                                                    "HorizontalPodAutoscaler") else {},
            "role_ref": item.get("roleRef", {}) if item["kind"] == "RoleBinding" else {},
            "subjects": item.get("subjects", []) if item["kind"] == "RoleBinding" else [],
            "claim_storage": {
                key: item["spec"].get(key) for key in ("storageClassName", "volumeName")
            } if item["kind"] == "PersistentVolumeClaim" else {},
            "claim_ref": item["spec"].get("claimRef", {}) if item["kind"] == "PersistentVolume" else {},
            "volume_claims": [
                {"index": index, "claim": volume["persistentVolumeClaim"]["claimName"]}
                for index, volume in enumerate(item["spec"].get("volumes", []))
                if "persistentVolumeClaim" in volume
            ] if item["kind"] == "Pod" and "persistentvolumeclaims" in extra_resources else [],
            "parents": item.get("status", {}).get("parents", []) if item["kind"] == "HTTPRoute" else [],
            "fixture_references": [
                {"kind": kind, "name": ref["name"]}
                for container in item["spec"].get("containers", [])
                for entry in container.get("env", [])
                for key, kind in (("configMapKeyRef", "ConfigMap"), ("secretKeyRef", "Secret"))
                if (ref := entry.get("valueFrom", {}).get(key))
            ] if item["kind"] == "Pod" and extra_resources else [],
            "ready_endpoints": [
                ep["targetRef"]["uid"] for ep in (item.get("endpoints") or [])
                if ep.get("conditions", {}).get("ready") is True and ep.get("targetRef", {}).get("uid")
            ],
        })
    observations = read_metrics(proxy, trimmed) if proxy else {}
    if proxy:
        for item in trimmed:
            for volume in item["volume_claims"]:
                locator = f'{item["uid"]}#/spec/volumes/{volume["index"]}'
                measurement = observations[item["uid"]]
                observations[locator] = {**measurement,
                    "source_locator": measurement["source_locator"] + f'#/spec/volumes/{volume["index"]}',
                    "measurement_scope": "parent Pod API read for the exact nested volume"}
    last_available = max([available, *(item["available_at"] for item in observations.values())])
    cutoff = time.time()
    while cutoff <= last_available:
        cutoff = time.time()
    return {"observed_at": start, "available_at": available, "cutoff": cutoff, "objects": trimmed,
            "telemetry_by_entity": observations}


def ingress_rules(host, service):
    return [{"host": host, "http": {"paths": [{
        "path": "/", "pathType": "Prefix", "backend": {
            "service": {"name": service, "port": {"number": 80}},
        },
    }]}}]


def listeners(host):
    return [{"name": "http", "hostname": host, "port": 8000, "protocol": "HTTP"}]


def observe_hpa(group, healthy, service_uid):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        observed = time.time()
        obj = json.loads(kube("-n", group, "get", "hpa", BACKEND, "-o", "json"))
        status = obj.get("status", {})
        conditions = {entry["type"]: entry for entry in status.get("conditions", [])}
        able = conditions.get("AbleToScale", {})
        active = conditions.get("ScalingActive", {})
        usage = [item["resource"]["current"]["averageUtilization"]
                 for item in (status.get("currentMetrics") or [])
                 if item.get("resource", {}).get("name") == "cpu"
                 and "averageUtilization" in item["resource"].get("current", {})]
        target = obj["spec"]["scaleTargetRef"]["name"]
        if (
            healthy and target == BACKEND and able.get("status") == active.get("status") == "True" and usage
            or not healthy and target == f"{BACKEND}-missing"
            and able.get("status") == "False" and able.get("reason") == "FailedGetScale"
        ):
            available = time.time()
            decision = time.time()
            while decision <= available:
                decision = time.time()
            return {"uid": obj["metadata"]["uid"], "class": "HorizontalPodAutoscaler", "service_uid": service_uid,
                    "target_name": target, "able_to_scale": able["status"], "reason": able["reason"],
                    "cpu_utilization": usage, "scaling_active": active.get("status"),
                    "observed_at": observed, "available_at": available, "prediction_time": decision}
        time.sleep(1)
    raise RuntimeError("Required HPA condition and telemetry did not converge")


def collect(group, split, intervention, proxy=None):
    kube("create", "namespace", group)
    try:
        gateway_host = f"gw-{group}.sandbox.invalid"
        ingress_host = f"in-{group}.sandbox.invalid"
        labels = {"gnn12-backend": "yes"}
        deployment = create(group, "apps/v1", "Deployment", BACKEND, spec={
            "replicas": 1, "selector": {"matchLabels": labels},
            "template": {"metadata": {"labels": labels}, "spec": {"containers": [{
                "name": BACKEND, "image": "docker.io/traefik/whoami:v1.11.0",
                "imagePullPolicy": "IfNotPresent", "resources": {"requests": {"cpu": "20m"}},
            }]}},
        })
        for name in ("gnn12-client", "gnn12-witness"):
            create(group, "v1", "Pod", name, spec={"containers": [{
                "name": name, "image": IMAGE, "imagePullPolicy": "Never", "command": ["sleep", "3600"],
            }]})
        kube("-n", group, "label", "pod", "gnn12-witness", "gnn12-witness=yes")
        service = create(group, "v1", "Service", BACKEND, spec={"selector": labels, "ports": [{"port": 80}]})
        create(group, "networking.k8s.io/v1", "Ingress", BACKEND,
               spec={"ingressClassName": INGRESS_CLASS, "rules": ingress_rules(ingress_host, BACKEND)})
        create(group, "gateway.networking.k8s.io/v1", "Gateway", BACKEND,
               spec={"gatewayClassName": "traefik", "listeners": listeners(gateway_host)})
        create(group, "gateway.networking.k8s.io/v1", "HTTPRoute", BACKEND, spec={
            "parentRefs": [{"name": BACKEND}], "hostnames": [gateway_host],
            "rules": [{"backendRefs": [{"name": BACKEND, "port": 80}]}],
        })
        create(group, "autoscaling/v2", "HorizontalPodAutoscaler", BACKEND, spec={
            "scaleTargetRef": {"apiVersion": "apps/v1", "kind": "Deployment", "name": BACKEND},
            "minReplicas": 1, "maxReplicas": 1,
            "metrics": [{"type": "Resource", "resource": {
                "name": "cpu", "target": {"type": "Utilization", "averageUtilization": 80},
            }}],
        })
        create(group, "networking.k8s.io/v1", "NetworkPolicy", BACKEND, spec={
            "podSelector": {"matchLabels": labels}, "policyTypes": ["Ingress"],
            "ingress": [{"from": [{"podSelector": {}}]}] if intervention == "networkpolicy" else [{}],
        })
        wait_for_client(group)
        # The witness must have an exec-ready container before the policy observer runs.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            witness = json.loads(kube("-n", group, "get", "pod", "gnn12-witness", "-o", "json"))
            if any(c["type"] == "Ready" and c["status"] == "True"
                   for c in witness["status"].get("conditions", [])):
                break
            time.sleep(1)
        else:
            raise RuntimeError("Witness not ready")
        host = gateway_host if intervention == "gateway" else ingress_host
        if intervention == "gateway":
            normal = {"listeners": listeners(gateway_host)}
            fault = {"listeners": listeners(f"wrong-{gateway_host}")}
        elif intervention == "ingress":
            normal = {"rules": ingress_rules(ingress_host, BACKEND)}
            fault = {"rules": ingress_rules(ingress_host, f"{BACKEND}-absent")}
        elif intervention == "networkpolicy":
            normal = {"ingress": [{"from": [{"podSelector": {}}]}]}
            fault = {"ingress": [{"from": [{"podSelector": {"matchLabels": {"gnn12-witness": "yes"}}}]}]}
        elif intervention == "hpa":
            normal = {"scaleTargetRef": {"name": BACKEND}}
            fault = {"scaleTargetRef": {"name": f"{BACKEND}-missing"}}
        else:
            normal, fault = {"hard": {"count/configmaps": "10"}}, {"hard": {"count/configmaps": "0"}}
            create(group, "v1", "ResourceQuota", QUOTA_NAME, spec=normal)
        service_uid = service["metadata"]["uid"]

        def observe_target(healthy):
            if intervention == "hpa":
                return observe_hpa(group, healthy, service_uid)
            if intervention == "namespace":
                sample = quota_snapshot(group, 10 if healthy else 0, uuid4().hex[:8], healthy)
                return {**sample, "uid": sample["namespace_uid"], "class": "Namespace", "service_uid": service_uid}
            return observer(group, intervention, host, healthy, service_uid)

        def change_target(spec):
            if intervention == "namespace":
                return patch_quota(group, "resourcequota", {"spec": spec})
            return modify(group, intervention, {"spec": spec})

        phases = {}
        for phase in ("normal", "fault", "recovery"):
            outcome = observe_target(phase != "fault")
            frames = [capture_frame(group, proxy) for _ in range(3)]
            confirmed = observe_target(phase != "fault")
            if confirmed["uid"] != outcome["uid"]:
                raise ValueError("Target UID changed while acquiring topology")
            if not outcome["observed_at"] <= outcome["available_at"] < frames[0]["cutoff"] < confirmed["observed_at"]:
                raise ValueError("Earlier probe overlaps the label witness")
            phases[phase] = {"confirmed": confirmed, "frames": frames,
                             "earlier_probe": {key: outcome[key] for key in (
                                 "uid", "class", "observed_at", "available_at",
                                 "routed_status", "direct_status", "create_admitted", "witness_status"
                             ) if key in outcome}}
            if phase == "normal":
                injection = change_target(fault)
            if phase == "fault":
                restore = change_target(normal)
        return {
            "group_id": group, "split": split, "intervention": intervention,
            "deployment_uid": deployment["metadata"]["uid"], "service_uid": service_uid,
            "phases": phases, "injection": injection, "restore": restore,
            "review_status": "pending_independent_review",
        }
    finally:
        kube("delete", "namespace", group, "--wait=false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--telemetry", action="store_true")
    parser.add_argument("--case", action="append", choices=[
        f"{resource}:{split}" for resource in ("gateway", "ingress", "networkpolicy", "hpa", "namespace")
        for split in ("train", "validation")
    ], help="Collect one fresh group for this resource and split; repeat to collect more")
    args = parser.parse_args()
    nodes = json.loads(kube("get", "nodes", "-o", "json"))["items"]
    if [node["metadata"]["name"] for node in nodes] != ["kind-control-plane"]:
        raise RuntimeError("Expected the dedicated local kind sandbox")
    args.output.mkdir(parents=True, exist_ok=False)
    run = uuid4().hex[:8]
    jobs = [
        (f"gnn12-bridge-{run}-{resource}-{split}-{i}", split, resource)
        for resource in ("gateway", "ingress", "networkpolicy")
        for split, count in (("train", 3), ("validation", 2))
        for i in range(count)
    ]
    if args.case:
        jobs = [
            (f"gnn12-bridge-{run}-{resource}-{split}-{i}", split, resource)
            for i, (resource, split) in enumerate(case.split(":") for case in args.case)
        ]
    hashes, errors = {}, []
    with api_proxy(args.telemetry) as proxy, ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(collect, *job, proxy) for job in jobs]
        for job, future in zip(jobs, futures):
            try:
                row = future.result()
            except Exception as error:
                errors.append({"group": job[0], "error": str(error), "stderr": getattr(error, "stderr", None)})
                print(f"Failed {job[0]}: {error}", flush=True)
                continue
            data = (json.dumps(row, indent=2) + "\n").encode()
            filename = row["group_id"] + ".json"
            (args.output / filename).write_bytes(data)
            hashes[filename] = hashlib.sha256(data).hexdigest()
            print(f"Collected {filename}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "status": "observed_topology_pending_causal_review",
        "training_authorized": False, "test_materialized": False,
        "files": hashes, "errors": errors,
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
