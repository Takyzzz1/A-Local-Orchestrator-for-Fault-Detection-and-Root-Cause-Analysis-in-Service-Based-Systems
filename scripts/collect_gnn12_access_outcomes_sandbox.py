"""Observe intended read access loss in disposable local kind namespaces."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from collect_gnn1_deployment_sandbox import kube
from collect_gnn12_api_metrics import resource_timings

NAME = "gnn12-capability"
RULE = [{"apiGroups": [""], "resources": ["configmaps"], "resourceNames": [NAME], "verbs": ["get"]}]
SUBJECT = [{"kind": "ServiceAccount", "name": NAME}]
KINDS = {"role": "Role", "rolebinding": "RoleBinding", "serviceaccount": "ServiceAccount"}


def snapshot(namespace, allowed, api_metrics=False, probe_verb="get"):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        observed = time.time()
        entities = {}
        role_rule_count = None
        for resource, kind in KINDS.items():
            item = json.loads(kube("-n", namespace, "get", resource, NAME, "-o", "json"))
            if item["kind"] != kind:
                raise ValueError("Unexpected access resource kind")
            entities[kind] = item["metadata"]["uid"]
            if kind == "Role":
                role_rule_count = len(item.get("rules") or [])
        runtime = {
            uid: resource_timings(namespace, resource, NAME, uid)
            for resource, kind in KINDS.items() for uid in [entities[kind]]
        } if api_metrics else {}
        observed = time.time() if api_metrics else observed
        args = ("-n", namespace, "auth", "can-i", probe_verb, f"configmap/{NAME}",
                "--as", f"system:serviceaccount:{namespace}:{NAME}")
        try:
            decision = kube(*args).strip()
        except subprocess.CalledProcessError as error:
            if error.returncode != 1 or error.stdout.strip() != "no":
                raise
            decision = "no"
        available = time.time()
        if decision == ("yes" if allowed else "no"):
            cutoff = time.time()
            while cutoff <= available:
                cutoff = time.time()
            return {"entities": entities, "observed_at": observed, "available_at": available,
                    "prediction_time": cutoff, "expected_permission_observed": allowed,
                    "api_metrics_by_entity": runtime, "role_rule_count": role_rule_count}
        time.sleep(0.5)
    raise RuntimeError("Observed authorization did not converge")


def patch(namespace, kind, body):
    started = time.time()
    item = json.loads(kube("-n", namespace, "patch", kind, NAME, "--type=merge",
                           "-p", json.dumps(body), "-o", "json"))
    return {"started_at": started, "finished_at": time.time(), "target_uid": item["metadata"]["uid"],
            "patch": body}


def quota_snapshot(namespace, cap, phase, allowed, api_metrics=False):
    deadline = time.monotonic() + 35
    field = "count/configmaps"
    while time.monotonic() < deadline:
        observed = time.time()
        obj = json.loads(kube("get", "namespace", namespace, "-o", "json"))
        quota = json.loads(kube("-n", namespace, "get", "resourcequota", NAME, "-o", "json"))
        hard = quota["status"].get("hard", {}).get(field)
        if hard != str(cap):
            time.sleep(1)
            continue
        uid = obj["metadata"]["uid"]
        runtime = {uid: resource_timings(None, "namespace", namespace, uid)} if api_metrics else {}
        observed = time.time() if api_metrics else observed
        try:
            kube("-n", namespace, "create", "configmap", f"fixture-{phase}")
            answer = True
        except subprocess.CalledProcessError as error:
            if "exceeded quota" not in error.stderr or NAME not in error.stderr:
                raise
            answer = False
        available = time.time()
        cutoff = time.time()
        while cutoff <= available:
            cutoff = time.time()
        if answer is not allowed:
            raise ValueError("Resource quota and observed namespace capability disagree")
        return {
            "namespace_uid": obj["metadata"]["uid"], "quota_uid": quota["metadata"]["uid"],
            "observed_at": observed, "available_at": available, "prediction_time": cutoff,
            "create_admitted": answer, "hard_configmap_limit": cap, "api_metrics_by_entity": runtime,
        }
    raise RuntimeError("ResourceQuota status did not converge")


def quota_trace(namespace, split, api_metrics=False):
    kube("-n", namespace, "create", "-f", "-", manifest={
        "apiVersion": "v1", "kind": "ResourceQuota", "metadata": {"name": NAME},
        "spec": {"hard": {"count/configmaps": "10"}},
    })
    normal = quota_snapshot(namespace, 10, "normal", True, api_metrics)
    injection = patch(namespace, "resourcequota", {"spec": {"hard": {"count/configmaps": "0"}}})
    fault = quota_snapshot(namespace, 0, "fault", False, api_metrics)
    restore = patch(namespace, "resourcequota", {"spec": {"hard": {"count/configmaps": "10"}}})
    recovery = quota_snapshot(namespace, 10, "recovery", True, api_metrics)
    return {"group_id": namespace, "split": split, "normal": normal, "fault": fault,
            "recovery": recovery, "injection": injection, "restore": restore,
            "review_status": "pending_independent_review"}


def collect(namespace, split, quota=False, api_metrics=False, root_kind=None, proxy=None, probe_verb="get"):
    kube("create", "namespace", namespace)
    try:
        if quota:
            return quota_trace(namespace, split, api_metrics)
        rules = [{**rule, "verbs": [probe_verb]} for rule in RULE]
        definitions = [
            {"apiVersion": "v1", "kind": "ServiceAccount", "automountServiceAccountToken": False},
            {"apiVersion": "v1", "kind": "ConfigMap", "data": {"fixture": "sandbox"}},
            {"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "Role", "rules": rules},
            {"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "RoleBinding",
             "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "Role", "name": NAME},
             "subjects": [{**SUBJECT[0], "namespace": namespace}]},
        ]
        for item in definitions:
            kube("-n", namespace, "create", "-f", "-", manifest={**item, "metadata": {"name": NAME}})
        traces = []
        for resource, key, restored in (
            ("role", "rules", rules), ("rolebinding", "subjects", definitions[-1]["subjects"]),
        ):
            if root_kind is not None and resource != root_kind:
                continue
            frames = {}
            authorization_observations = {}
            role_observations = {}

            def observe(phase, allowed):
                result = snapshot(namespace, allowed, api_metrics, probe_verb)
                if not proxy:
                    return result
                from collect_gnn12_joint_topology_sandbox import capture_frame
                frames[phase] = [capture_frame(namespace, proxy, ("roles", "rolebindings", "serviceaccounts"))
                                 for _ in range(3)]
                confirmed = snapshot(namespace, allowed, probe_verb=probe_verb)
                if confirmed["entities"] != result["entities"]:
                    raise ValueError("Exact access identity changed during telemetry collection")
                if not result["observed_at"] <= result["available_at"] < frames[phase][0]["cutoff"]:
                    raise ValueError("Earlier authorization probe was unavailable at the first frame")
                authorization_observations[phase] = {
                    "service_account_uid": result["entities"]["ServiceAccount"],
                    "observed_at": result["observed_at"], "available_at": result["available_at"],
                    "permission_allowed": result["expected_permission_observed"],
                }
                role_observations[phase] = {
                    "role_uid": result["entities"]["Role"],
                    "observed_at": result["observed_at"], "available_at": result["available_at"],
                    "rule_count": result["role_rule_count"],
                }
                return {**confirmed, "class": KINDS[resource], "uid": confirmed["entities"][KINDS[resource]]}

            normal = observe("normal", True)
            injection = patch(namespace, resource, {key: []})
            fault = observe("fault", False)
            restore = patch(namespace, resource, {key: restored})
            recovery = observe("recovery", True)
            traces.append({"root_class": KINDS[resource], "normal": normal, "fault": fault,
                           "recovery": recovery, "injection": injection, "restore": restore})
            if proxy:
                return {"group_id": namespace, "split": split, **traces[-1],
                        "phases": {name: {"frames": frames[name], "confirmed": traces[-1][name]} for name in frames},
                        "early_authorization_observations": authorization_observations,
                        "early_role_observations": role_observations,
                        "probe_verb": probe_verb,
                        "review_status": "pending_independent_review"}
        return {"group_id": namespace, "split": split, "traces": traces,
                "review_status": "pending_independent_review"}
    finally:
        kube("delete", "namespace", namespace, "--wait=false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", required=True, action="store_true")
    parser.add_argument("--namespace-quota", action="store_true")
    parser.add_argument("--api-metrics", action="store_true")
    parser.add_argument("--entity-history", action="store_true")
    parser.add_argument("--probe-verb", choices=("get", "update"), default="get")
    args = parser.parse_args()
    if args.entity_history and (args.api_metrics or args.namespace_quota):
        parser.error("--entity-history applies to the dedicated access scenarios")
    if args.probe_verb != "get" and not args.entity_history:
        parser.error("--probe-verb applies to entity-history collection")
    nodes = json.loads(kube("get", "nodes", "-o", "json"))["items"]
    if [node["metadata"]["name"] for node in nodes] != ["kind-control-plane"]:
        raise RuntimeError("Expected the dedicated local kind node")
    args.output.mkdir(parents=True, exist_ok=False)
    run = uuid4().hex[:8]
    roots = ("role", "rolebinding") if args.entity_history else (None,)
    jobs = [(f"gnn12-access-{run}-{str(root)}-{split}-{index}", split, args.namespace_quota, args.api_metrics, root)
            for root in roots
            for split, count in (("train", 3), ("validation", 2)) for index in range(count)]
    hashes = {}
    from collect_gnn12_joint_topology_sandbox import api_proxy
    with api_proxy(args.entity_history) as proxy, ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(lambda job: collect(*job, proxy, args.probe_verb), jobs):
            path = args.output / (row["group_id"] + ".json")
            blob = (json.dumps(row, indent=2) + "\n").encode()
            path.write_bytes(blob)
            hashes[path.name] = hashlib.sha256(blob).hexdigest()
            print(f"Collected {row['group_id']}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "scenario_id": ("namespace-configuration-admission-blocked" if args.namespace_quota
                        else "sandbox-required-read-permission-loss"),
        "status": "pending_independent_review",
        "probe_verb": args.probe_verb,
        "test_materialized": False, "training_authorized": False, "files": hashes,
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
