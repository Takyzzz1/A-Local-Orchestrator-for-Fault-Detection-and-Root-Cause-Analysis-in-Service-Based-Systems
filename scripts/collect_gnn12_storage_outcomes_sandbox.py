"""Capture PVC provisioning success and a missing local provisioner in kind."""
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
from collect_gnn12_joint_topology_sandbox import api_proxy, capture_frame


def create(manifest, namespace=None):
    args = ("-n", namespace) if namespace else ()
    return json.loads(kube(*args, "create", "-f", "-", "-o", "json", manifest=manifest))


def capture(namespace, prefix, healthy, source, proxy=None):
    provisioner = source["provisioner"] if healthy else "gnn12.invalid/unavailable"
    name = f"{prefix}-{'normal' if healthy else 'fault'}"
    storage_spec = {key: source[key] for key in ("parameters", "reclaimPolicy", "volumeBindingMode")
                    if key in source}
    sc = create({
        "apiVersion": "storage.k8s.io/v1", "kind": "StorageClass",
        "metadata": {"name": name}, "provisioner": provisioner, **storage_spec,
    })
    pvc = create({
        "apiVersion": "v1", "kind": "PersistentVolumeClaim", "metadata": {"name": name},
        "spec": {"accessModes": ["ReadWriteOnce"], "storageClassName": name,
                 "resources": {"requests": {"storage": "10Mi"}}},
    }, namespace)
    pod = create({
        "apiVersion": "v1", "kind": "Pod", "metadata": {"name": name},
        "spec": {"restartPolicy": "Never", "containers": [{
            "name": "writer", "image": IMAGE, "imagePullPolicy": "Never",
            "command": ["sh", "-c", "echo verified > /fixture/probe && grep -qx verified /fixture/probe"],
            "volumeMounts": [{"name": "fixture", "mountPath": "/fixture"}],
        }], "volumes": [{"name": "fixture", "persistentVolumeClaim": {"claimName": name}}]},
    }, namespace)
    deadline = time.monotonic() + 100
    expected_pvc_phase = "Bound" if healthy else "Pending"
    frames = None
    while time.monotonic() < deadline:
        observed = time.time()
        current = json.loads(kube("-n", namespace, "get", "pvc", name, "-o", "json"))
        status = json.loads(kube("-n", namespace, "get", "pod", name, "-o", "json"))["status"]
        event_rows = json.loads(kube("-n", namespace, "get", "events", "--field-selector",
                                     f"involvedObject.uid={pvc['metadata']['uid']}", "-o", "json"))["items"]
        messages = [
            {"reason": event.get("reason"), "message": event.get("message", "")}
            for event in event_rows
        ]
        available = time.time()
        settled = status.get("phase") == "Succeeded" if healthy else (
            status.get("phase") == "Pending"
            and any(provisioner in event["message"] and event["reason"] == "ExternalProvisioning"
                    for event in messages)
        )
        if current["status"]["phase"] == expected_pvc_phase and settled:
            if proxy and frames is None:
                frames = [capture_frame(namespace, proxy, ("persistentvolumeclaims",),
                                        (("storageclass", name),)) for _ in range(3)]
                continue
            cutoff = time.time()
            while cutoff <= available:
                cutoff = time.time()
            return {
                "storage_class_uid": sc["metadata"]["uid"], "pvc_uid": current["metadata"]["uid"],
                "pod_uid": pod["metadata"]["uid"], "storage_class": name,
                "provisioner": provisioner, "pvc_phase": expected_pvc_phase,
                "pod_phase": status["phase"], "claim_storage_class": current["spec"]["storageClassName"],
                "observed_at": observed, "available_at": available, "prediction_time": cutoff,
                "events": messages,
                **({"frames": frames, "class": "StorageClass", "uid": sc["metadata"]["uid"]} if proxy else {}),
            }
        time.sleep(1)
    raise RuntimeError(f"Provisioning evidence timed out for {name}: {messages}")


def node_directory(action, path):
    subprocess.run(["docker", "exec", "kind-control-plane", action, "--", path],
                   check=True, capture_output=True, timeout=15)


def mount_capture(namespace, healthy, proxy=None):
    state = "normal" if healthy else "fault"
    name = f"{namespace}-{state}"
    host_path = f"/tmp/{name}"
    if healthy:
        node_directory("mkdir", host_path)
    pv = create({
        "apiVersion": "v1", "kind": "PersistentVolume", "metadata": {"name": name},
        "spec": {"capacity": {"storage": "10Mi"}, "accessModes": ["ReadWriteOnce"],
                 "persistentVolumeReclaimPolicy": "Retain", "storageClassName": "",
                 "hostPath": {"path": host_path, "type": "Directory"}},
    })
    pvc = create({
        "apiVersion": "v1", "kind": "PersistentVolumeClaim", "metadata": {"name": name},
        "spec": {"accessModes": ["ReadWriteOnce"], "storageClassName": "", "volumeName": name,
                 "resources": {"requests": {"storage": "10Mi"}}},
    }, namespace)
    pod = create({
        "apiVersion": "v1", "kind": "Pod", "metadata": {"name": name},
        "spec": {"restartPolicy": "Never", "containers": [{
            "name": "reader", "image": IMAGE, "imagePullPolicy": "Never",
            "command": ["sh", "-c", "test -d /fixture"],
            "volumeMounts": [{"name": "fixture", "mountPath": "/fixture", "readOnly": True}],
        }], "volumes": [{"name": "fixture", "persistentVolumeClaim": {"claimName": name}}]},
    }, namespace)
    pod_uid = pod["metadata"]["uid"]
    deadline = time.monotonic() + 90
    frames = None
    while time.monotonic() < deadline:
        observed = time.time()
        bound = json.loads(kube("-n", namespace, "get", "pvc", name, "-o", "json"))
        workload = json.loads(kube("-n", namespace, "get", "pod", name, "-o", "json"))
        events = json.loads(kube("-n", namespace, "get", "events", "--field-selector",
                                 f"involvedObject.uid={pod_uid}", "-o", "json"))["items"]
        failed_mounts = [event["message"] for event in events if event.get("reason") == "FailedMount"
                         and host_path in event.get("message", "")
                         and "hostPath type check failed" in event["message"]]
        available = time.time()
        pod_phase = workload["status"]["phase"]
        if (bound["status"]["phase"] == "Bound" and
                (pod_phase == "Succeeded" if healthy else pod_phase == "Pending" and failed_mounts)):
            if proxy and frames is None:
                frames = [capture_frame(namespace, proxy, ("persistentvolumeclaims",),
                                        (("pv", name),)) for _ in range(3)]
                continue
            cutoff = time.time()
            while cutoff <= available:
                cutoff = time.time()
            return {
                "pv_uid": pv["metadata"]["uid"], "pvc_uid": pvc["metadata"]["uid"], "pod_uid": pod_uid,
                "mount_name": "fixture", "pv_name": name, "host_path": host_path,
                "claim_volume_name": bound["spec"]["volumeName"],
                "pod_phase": pod_phase, "failed_mounts": failed_mounts,
                "observed_at": observed, "available_at": available, "prediction_time": cutoff,
                **({"frames": frames, "class": "PersistentVolume", "uid": pv["metadata"]["uid"]} if proxy else {}),
            }
        time.sleep(1)
    raise RuntimeError(f"Mount evidence timed out for {name}")


def collect(group, split, source, mount=False, api_metrics=False, proxy=None):
    kube("create", "namespace", group)
    try:
        normal = mount_capture(group, True, proxy) if mount else capture(group, group, True, source, proxy)
        fault = mount_capture(group, False, proxy) if mount else capture(group, group, False, source, proxy)
        if api_metrics:
            # Each sample is timed while its independent workload outcome is still present.
            for state, sample in (("normal", normal), ("fault", fault)):
                name = f"{group}-{state}"
                if mount:
                    targets = {
                        sample["pv_uid"]: (None, "pv", name, sample["pv_uid"]),
                        f"{sample['pod_uid']}#/spec/volumes/0":
                            (group, "pod", name, sample["pod_uid"], sample["mount_name"]),
                    }
                else:
                    targets = {
                        sample["storage_class_uid"]: (None, "storageclass", name, sample["storage_class_uid"]),
                        sample["pvc_uid"]: (group, "pvc", name, sample["pvc_uid"]),
                    }
                sample.update(append_timings(sample, targets, True))
        row = {"group_id": group, "split": split, "normal": normal, "fault": fault,
               "review_status": "pending_independent_review"}
        if proxy:
            row["phases"] = {state: {"frames": row[state].pop("frames"), "confirmed": row[state]}
                             for state in ("normal", "fault")}
        return row
    finally:
        kube("delete", "namespace", group, "--wait=false")
        for state in ("normal", "fault"):
            kube("delete", "pv" if mount else "storageclass", f"{group}-{state}",
                 "--ignore-not-found=true", "--wait=false")
        if mount:
            node_directory("rmdir", f"/tmp/{group}-normal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", required=True, action="store_true")
    parser.add_argument("--mount-path", action="store_true")
    parser.add_argument("--api-metrics", action="store_true")
    parser.add_argument("--entity-history", action="store_true")
    args = parser.parse_args()
    if args.api_metrics and args.entity_history:
        parser.error("Choose one telemetry collection mode")
    nodes = json.loads(kube("get", "nodes", "-o", "json"))["items"]
    if [node["metadata"]["name"] for node in nodes] != ["kind-control-plane"]:
        raise RuntimeError("Expected the dedicated local kind node")
    source = json.loads(kube("get", "storageclass", "standard", "-o", "json"))
    args.output.mkdir(parents=True, exist_ok=False)
    run = uuid4().hex[:8]
    jobs = [(f"gnn12-storage-{run}-{split}-{index}", split, source, args.mount_path, args.api_metrics)
            for split, count in (("train", 3), ("validation", 2)) for index in range(count)]
    hashes = {}
    with api_proxy(args.entity_history) as proxy, ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(lambda job: collect(*job, proxy), jobs):
            path = args.output / (row["group_id"] + ".json")
            data = (json.dumps(row, indent=2) + "\n").encode()
            path.write_bytes(data)
            hashes[path.name] = hashlib.sha256(data).hexdigest()
            print(f"Collected {row['group_id']}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "scenario_id": "persistent-volume-mount-unavailable" if args.mount_path else "storage-provisioner-unavailable",
        "status": "pending_independent_review", "test_materialized": False,
        "training_authorized": False, "files": hashes,
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
