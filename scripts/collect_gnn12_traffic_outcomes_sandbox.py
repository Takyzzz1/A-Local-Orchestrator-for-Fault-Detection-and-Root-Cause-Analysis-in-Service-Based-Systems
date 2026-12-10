"""Collect isolated real traffic outcomes for Ingress, Gateway, or NetworkPolicy."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from collect_gnn1_deployment_sandbox import IMAGE, kube
from collect_gnn12_api_metrics import append_timings
from collect_gnn12_propagation_sandbox import wait_for_client

BACKEND = "gnn12-http"
ROUTER = "gnn12-traffic-traefik.gnn12-traffic-system.svc"
INGRESS_CLASS = "gnn12-traffic-traefik"
PROBE = r'''
exec 3<>/dev/tcp/"$1"/80 || exit 10
printf 'GET / HTTP/1.1\r\nHost: %s\r\nConnection: close\r\n\r\n' "$2" >&3
IFS=' ' read -r -t 2 version status rest <&3 || exit 10
[[ "$version" == HTTP/* && "$status" =~ ^[0-9]{3}$ ]] || exit 11
printf '%s' "$status"
'''


def create(group, api, kind, name, **fields):
    return json.loads(kube("-n", group, "create", "-f", "-", "-o", "json", manifest={
        "apiVersion": api, "kind": kind, "metadata": {"name": name}, **fields,
    }))


def request(group, address, host, client="gnn12-client"):
    try:
        return int(kube("-n", group, "exec", client, "--", "timeout", "4",
                        "bash", "-c", PROBE, "probe", address, host))
    except subprocess.CalledProcessError as error:
        if any(f"exit code {code}" in error.stderr for code in (10, 124)):
            return None
        raise


def routed_metrics(group, host):
    measured = []
    command = (
        'start=$(date +%s%N); ( ' + PROBE + ' ) >/dev/null || exit $?; '
        'end=$(date +%s%N); printf "%s" "$((end-start))"'
    )
    for _ in range(3):
        started = time.time()
        duration = int(kube("-n", group, "exec", "gnn12-client", "--", "timeout", "4",
                            "bash", "-c", command, "probe", ROUTER, host))
        measured.append({"observed_at": started, "available_at": time.time(),
                         "feature_values": {"routed_response_seconds": duration / 1e9}})
    return measured


def modify(group, resource, body):
    started = time.time()
    obj = json.loads(kube("-n", group, "patch", resource, BACKEND, "--type=merge",
                          "-p", json.dumps(body), "-o", "json"))
    return {"target_uid": obj["metadata"]["uid"], "started_at": started, "finished_at": time.time(),
            "patch": body}


def observer(group, resource, host, healthy, service_uid):
    deadline = time.monotonic() + (100 if resource == "networkpolicy" else 60)
    while time.monotonic() < deadline:
        started = time.time()
        obj = json.loads(kube("-n", group, "get", resource, BACKEND, "-o", "json"))
        current = json.loads(kube("-n", group, "get", "service", BACKEND, "-o", "json"))
        if current["metadata"]["uid"] != service_uid:
            raise ValueError("Backend Service UID changed")
        direct = request(group, BACKEND, host)
        routed = direct if resource == "networkpolicy" else request(group, ROUTER, host)
        known = []
        if resource == "networkpolicy":
            known = json.loads(kube("-n", group, "get", "endpointslice", "-l",
                                    f"kubernetes.io/service-name={BACKEND}", "-o", "json"))["items"]
        backend_ready = any(endpoint.get("conditions", {}).get("ready") is True
                            for item in known for endpoint in (item.get("endpoints") or []))
        witness = None
        if resource == "networkpolicy":
            witness = request(group, BACKEND, host, client="gnn12-witness")
            settled = backend_ready and witness == 200 and (routed == 200 if healthy else routed is None)
        else:
            settled = direct == 200 and (routed == 200 if healthy else routed in (404, 502, 503))
        if settled:
            available = time.time()
            cutoff = time.time()
            while cutoff <= available:
                cutoff = time.time()
            return {
                "uid": obj["metadata"]["uid"], "class": obj["kind"], "service_uid": service_uid,
                "direct_status": direct, "routed_status": routed, "backend_ready_endpoints": backend_ready,
                "witness_status": witness,
                "observed_at": started, "available_at": available, "prediction_time": cutoff,
            }
        time.sleep(1)
    raise RuntimeError(f"{resource} did not show the required real traffic effect: healthy={healthy}, direct={direct}, routed={routed}")


def collect(group, split, resource, runtime=False, api_metrics=False):
    kube("create", "namespace", group)
    try:
        host = f"{group}.sandbox.invalid"
        create(group, "v1", "Pod", BACKEND, spec={"containers": [
            {"name": BACKEND, "image": "docker.io/traefik/whoami:v1.11.0", "imagePullPolicy": "IfNotPresent"},
        ]})
        create(group, "v1", "Pod", "gnn12-client", spec={"containers": [
            {"name": "client", "image": IMAGE, "imagePullPolicy": "Never", "command": ["sleep", "3600"]},
        ]})
        if resource == "networkpolicy":
            create(group, "v1", "Pod", "gnn12-witness", spec={"containers": [
                {"name": "witness", "image": IMAGE, "imagePullPolicy": "Never", "command": ["sleep", "3600"]},
            ]})
            kube("-n", group, "label", "pod", "gnn12-witness", "gnn12-witness=yes")
        service = create(group, "v1", "Service", BACKEND, spec={
            "selector": {"gnn12-backend": "yes"}, "ports": [{"port": 80}],
        })
        kube("-n", group, "label", "pod", BACKEND, "gnn12-backend=yes")
        wait_for_client(group)
        if resource == "networkpolicy":
            until = time.monotonic() + 60
            while time.monotonic() < until:
                witness = json.loads(kube("-n", group, "get", "pod", "gnn12-witness", "-o", "json"))
                if any(item["type"] == "Ready" and item["status"] == "True"
                       for item in witness["status"].get("conditions", [])):
                    break
                time.sleep(1)
            else:
                raise RuntimeError("NetworkPolicy witness did not become ready")
        if resource == "gateway":
            def listener(name):
                return [{"name": "http", "hostname": name, "port": 8000, "protocol": "HTTP"}]
            normal_spec, fault_spec = {"listeners": listener(host)}, {"listeners": listener(f"wrong-{host}")}
            create(group, "gateway.networking.k8s.io/v1", "Gateway", BACKEND,
                   spec={"gatewayClassName": "traefik", **normal_spec})
            create(group, "gateway.networking.k8s.io/v1", "HTTPRoute", BACKEND, spec={
                "parentRefs": [{"name": BACKEND}], "hostnames": [host],
                "rules": [{"backendRefs": [{"name": BACKEND, "port": 80}]}],
            })
        elif resource == "ingress":
            def rules(service_name):
                return [{"host": host, "http": {"paths": [{
                    "path": "/", "pathType": "Prefix", "backend": {"service": {
                        "name": service_name, "port": {"number": 80},
                    }},
                }]}}]
            normal_spec, fault_spec = {"rules": rules(BACKEND)}, {"rules": rules(f"{BACKEND}-absent")}
            create(group, "networking.k8s.io/v1", "Ingress", BACKEND,
                   spec={"ingressClassName": INGRESS_CLASS, **normal_spec})
        else:
            normal_spec = {"ingress": [{"from": [{"podSelector": {}}]}]}
            fault_spec = {"ingress": [{"from": [{"podSelector": {"matchLabels": {"gnn12-witness": "yes"}}}]}]}
            create(group, "networking.k8s.io/v1", "NetworkPolicy", BACKEND, spec={
                "podSelector": {"matchLabels": {"gnn12-backend": "yes"}},
                "policyTypes": ["Ingress"], **normal_spec,
            })
        service_uid = service["metadata"]["uid"]
        def capture(healthy):
            result = observer(group, resource, host, healthy, service_uid)
            if api_metrics:
                uid = result["uid"]
                return append_timings(result, {uid: (group, resource, BACKEND, uid)}, True)
            if not runtime:
                return result
            measurements = routed_metrics(group, host)
            confirmed = observer(group, resource, host, healthy, service_uid)
            if result["uid"] != confirmed["uid"]:
                raise ValueError("Resource identity changed during runtime measurements")
            return {**confirmed, "runtime_metrics": measurements}

        normal = capture(True)
        injection = modify(group, resource, {"spec": fault_spec})
        fault = capture(False)
        restore = modify(group, resource, {"spec": normal_spec})
        recovery = capture(True)
        return {"group_id": group, "split": split, "normal": normal, "fault": fault,
                "recovery": recovery, "injection": injection, "restore": restore,
                "review_status": "pending_independent_review"}
    finally:
        kube("delete", "namespace", group, "--wait=false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resource", choices=("gateway", "ingress", "networkpolicy"), required=True)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--runtime-metrics", action="store_true")
    parser.add_argument("--api-metrics", action="store_true")
    args = parser.parse_args()
    if args.api_metrics and (args.resource != "networkpolicy" or args.runtime_metrics):
        parser.error("--api-metrics is for NetworkPolicy evidence")
    if args.runtime_metrics and args.resource == "networkpolicy":
        parser.error("Runtime response sampling requires a completed HTTP request")
    if [n["metadata"]["name"] for n in json.loads(kube("get", "nodes", "-o", "json"))["items"]] != ["kind-control-plane"]:
        raise RuntimeError("Expected isolated kind")
    args.output.mkdir(parents=True, exist_ok=False)
    run = uuid4().hex[:8]
    jobs = [(f"gnn12-net-{run}-{split}-{index}", split, args.resource, args.runtime_metrics, args.api_metrics)
            for split, count in (("train", 3), ("validation", 2)) for index in range(count)]
    hashes = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(lambda job: collect(*job), jobs):
            data = (json.dumps(row, indent=2) + "\n").encode()
            name = row["group_id"] + ".json"
            (args.output / name).write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
            print(f"Collected {name}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "scenario_id": f"{args.resource}-traffic-regression",
        "status": "pending_independent_review", "test_materialized": False,
        "training_authorized": False, "files": hashes,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
