"""Collect controlled Deployment availability evidence on local kind."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

CONTEXT = "kind-kind"
NAME = "gnn1-probe"
IMAGE = "docker.io/library/memcached:1.6.7"


def kube(*args, manifest=None):
    return subprocess.run(
        ["kubectl", "--context", CONTEXT, "--request-timeout=10s", *args],
        input=json.dumps(manifest) if manifest else None,
        capture_output=True, text=True, check=True, timeout=20,
    ).stdout


def snapshot(namespace):
    start = time.time()
    obj = json.loads(kube("-n", namespace, "get", "deployment", NAME, "-o", "json"))
    return {
        "observed_at": start, "available_at": time.time(),
        "uid": obj["metadata"]["uid"], "kind": obj["kind"],
        "generation": obj["metadata"]["generation"],
        "observed_generation": obj["status"].get("observedGeneration", 0),
        "desired": obj["spec"]["replicas"],
        "ready": obj["status"].get("readyReplicas", 0),
        "available": obj["status"].get("availableReplicas", 0),
    }


def window(namespace, replicas):
    deadline = time.monotonic() + 120
    samples = []
    while time.monotonic() < deadline:
        sample = snapshot(namespace)
        if (
            sample["generation"] == sample["observed_generation"]
            and sample["desired"] == sample["ready"] == sample["available"] == replicas
        ):
            samples.append(sample)
            if len(samples) == 5:
                return samples
        else:
            samples.clear()
        time.sleep(1)
    raise RuntimeError(f"Timeout waiting for stable replica count {replicas}")


def scale(namespace, replicas):
    start = time.time()
    kube("-n", namespace, "scale", f"deployment/{NAME}", f"--replicas={replicas}")
    return {"started_at": start, "finished_at": time.time(), "requested_replicas": replicas}


def collect(namespace, split):
    kube("create", "namespace", namespace)
    try:
        labels = {"app": NAME}
        kube("-n", namespace, "create", "-f", "-", manifest={
            "apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": NAME},
            "spec": {
                "replicas": 1, "selector": {"matchLabels": labels},
                "template": {
                    "metadata": {"labels": labels},
                    "spec": {"containers": [{
                        "name": NAME, "image": IMAGE, "imagePullPolicy": "Never",
                        "readinessProbe": {"tcpSocket": {"port": 11211}, "periodSeconds": 1},
                    }]},
                },
            },
        })
        normal = window(namespace, 1)
        decision_normal = time.time()
        fault = scale(namespace, 0)
        zero = window(namespace, 0)
        decision_fault = time.time()
        recovery = scale(namespace, 1)
        recovered = window(namespace, 1)
        uids = {row["uid"] for row in normal + zero + recovered}
        if len(uids) != 1 or not (
            normal[-1]["available_at"] < decision_normal < fault["started_at"]
            <= fault["finished_at"] < zero[0]["observed_at"]
            <= zero[-1]["available_at"] < decision_fault < recovery["started_at"]
            <= recovery["finished_at"] < recovered[0]["observed_at"]
        ):
            raise RuntimeError("Deployment identity or observation ordering changed")
        return {
            "group_id": namespace, "split": split, "target_entity_class": "Deployment",
            "target_entity_id": uids.pop(),
            "normal_observations": normal, "normal_candidate_prediction_time": decision_normal,
            "injection": fault, "zero_replica_observations": zero,
            "fault_candidate_prediction_time": decision_fault,
            "recovery": recovery, "recovered_observations": recovered,
            "review_status": "pending_independent_review",
        }
    finally:
        kube("delete", "namespace", namespace, "--wait=false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", required=True)
    args = parser.parse_args()
    nodes = json.loads(kube("get", "nodes", "-o", "json"))["items"]
    if [node["metadata"]["name"] for node in nodes] != ["kind-control-plane"]:
        raise RuntimeError("Expected the dedicated single-node kind sandbox")
    import uuid

    run_id = uuid.uuid4().hex[:10]
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for split in ("train", "validation"):
        record = collect(f"gnn1-replicas-{run_id}-{split}", split)
        path = args.output / f"{split}.json"
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"Collected {split} Deployment observations", flush=True)
    manifest = {
        "status": "CONTROLLED_SANDBOX_PENDING_REVIEW",
        "test_rows_materialized": False, "training_authorized": False,
        "context": CONTEXT, "image": IMAGE, "sha256": files,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
