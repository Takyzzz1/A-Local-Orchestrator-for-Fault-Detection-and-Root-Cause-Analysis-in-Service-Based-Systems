"""Collect exact Job and Container outcome evidence in the local kind sandbox."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from collect_gnn1_deployment_sandbox import IMAGE, kube


def capture(namespace, expected_exit, cron=False, runtime_metrics=False):
    name = "job-success" if expected_exit == 0 else "job-failure"
    manifest = {
        "apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name},
        "spec": {
            "backoffLimit": 0,
            "template": {"spec": {
                "restartPolicy": "Never",
                "containers": [{
                    "name": "worker", "image": IMAGE, "imagePullPolicy": "Never",
                    "command": ["sh", "-c", f"sleep {30 if runtime_metrics else 2}; exit {expected_exit}"],
                }],
            }},
        },
    }
    if cron:
        manifest = {
            "apiVersion": "batch/v1", "kind": "CronJob", "metadata": {"name": name},
            "spec": {"schedule": "* * * * *", "jobTemplate": {"spec": manifest["spec"]}},
        }
    started = time.time()
    created = json.loads(kube("-n", namespace, "create", "-f", "-", "-o", "json", manifest=manifest))
    owner_uid = created["metadata"]["uid"]
    uid = owner_uid
    condition = "Complete" if expected_exit == 0 else "Failed"
    deadline = time.monotonic() + (150 if cron else 100)
    runtime = []
    while time.monotonic() < deadline:
        observed = time.time()
        if cron:
            jobs = json.loads(kube("-n", namespace, "get", "jobs", "-o", "json"))["items"]
            owned = [item for item in jobs if any(
                ref["kind"] == "CronJob" and ref["uid"] == owner_uid
                for ref in item["metadata"].get("ownerReferences", [])
            )]
            if not owned:
                time.sleep(2)
                continue
            job = min(owned, key=lambda item: item["metadata"]["creationTimestamp"])
            uid = job["metadata"]["uid"]
        else:
            job = json.loads(kube("-n", namespace, "get", "job", name, "-o", "json"))
        job_name = job["metadata"]["name"]
        pods = json.loads(kube("-n", namespace, "get", "pods", "-l", f"job-name={job_name}", "-o", "json"))["items"]
        available = time.time()
        conditions = {item["type"] for item in job["status"].get("conditions", []) if item["status"] == "True"}
        if runtime_metrics and len(runtime) < 3 and len(pods) == 1:
            pod = pods[0]
            statuses = pod["status"].get("containerStatuses", [])
            if statuses and "running" in statuses[0]["state"] and statuses[0].get("containerID"):
                begin = time.time()
                stat, rss = kube(
                    "-n", namespace, "exec", pod["metadata"]["name"], "-c", "worker", "--", "sh", "-c",
                    "head -n 1 /proc/1/stat; awk '/^VmRSS:/ {print $2}' /proc/1/status",
                ).splitlines()
                counters = stat.rsplit(")", 1)[1].split()
                container_id = statuses[0]["containerID"]
                pod_uid = pod["metadata"]["uid"]
                if not any(ref["uid"] == uid and ref["kind"] == "Job"
                           for ref in pod["metadata"]["ownerReferences"]):
                    raise ValueError("Measured container Pod does not resolve to the current Job")
                available = time.time()
                snapshot_cutoff = time.time()
                while snapshot_cutoff <= available:
                    snapshot_cutoff = time.time()
                runtime.append({
                    "pod_uid": pod_uid, "container_id": container_id,
                    "observed_at": begin, "available_at": available, "cutoff": snapshot_cutoff,
                    "job_uid": uid, "cronjob_uid": owner_uid if cron else None,
                    "cpu_ticks": int(counters[11]) + int(counters[12]), "rss_bytes": int(rss) * 1024,
                })
        if condition in conditions and len(pods) == 1:
            pod = pods[0]
            statuses = pod["status"].get("containerStatuses", [])
            if statuses and "terminated" in statuses[0]["state"]:
                status = statuses[0]
                terminated = status["state"]["terminated"]
                container_id = terminated.get("containerID") or status.get("containerID")
                if (
                    job["metadata"]["uid"] != uid
                    or not any(ref["uid"] == uid for ref in pod["metadata"]["ownerReferences"])
                    or not container_id or terminated["exitCode"] != expected_exit
                    or condition not in conditions or {"Complete", "Failed"} <= conditions
                ):
                    raise ValueError("Job ownership, terminal outcome or container exit disagrees")
                cutoff = time.time()
                while cutoff <= available:
                    cutoff = time.time()
                result = {
                    "job_uid": uid, "pod_uid": pod["metadata"]["uid"], "container_id": container_id,
                    "started_at": started, "observed_at": observed, "available_at": available,
                    "prediction_time": cutoff, "terminal_condition": condition,
                    "termination": terminated, "expected_exit": expected_exit,
                }
                if cron:
                    result["cronjob_uid"] = owner_uid
                if runtime_metrics:
                    if len(runtime) != 3 or any(
                        sample["pod_uid"] != result["pod_uid"] or sample["container_id"] != container_id
                        or sample["available_at"] >= observed for sample in runtime
                    ):
                        raise ValueError("Runtime telemetry does not precede the exact container's terminal observation")
                    result["runtime_metrics"] = runtime
                return result
        time.sleep(1)
    raise RuntimeError(f"Timed out awaiting {name} terminal evidence")


def collect(group, split, cron=False, runtime_metrics=False):
    kube("create", "namespace", group)
    try:
        return {
            "group_id": group, "split": split,
            "normal": capture(group, 0, cron, runtime_metrics),
            "fault": capture(group, 42, cron, runtime_metrics),
            "review_status": "pending_independent_review",
        }
    finally:
        kube("delete", "namespace", group, "--wait=false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", required=True, action="store_true")
    parser.add_argument("--cron", action="store_true", help="Capture automatically scheduled Jobs")
    parser.add_argument("--runtime-metrics", action="store_true")
    args = parser.parse_args()
    nodes = json.loads(kube("get", "nodes", "-o", "json"))["items"]
    if [node["metadata"]["name"] for node in nodes] != ["kind-control-plane"]:
        raise RuntimeError("Expected the dedicated local kind node")
    args.output.mkdir(parents=True, exist_ok=False)
    run = uuid4().hex[:8]
    jobs = [
        (f"gnn12-jobs-{run}-{split}-{index}", split, args.cron, args.runtime_metrics)
        for split, count in (("train", 3), ("validation", 2))
        for index in range(count)
    ]
    hashes = {}
    with ThreadPoolExecutor(max_workers=5 if args.cron or args.runtime_metrics else 3) as pool:
        for row in pool.map(lambda job: collect(*job), jobs):
            path = args.output / (row["group_id"] + ".json")
            payload = (json.dumps(row, indent=2) + "\n").encode()
            path.write_bytes(payload)
            hashes[path.name] = hashlib.sha256(payload).hexdigest()
            print(f"Collected {row['group_id']}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "scenario_id": ("scheduled-container-exit-cronjob-outcome" if args.cron
                        else "container-nonzero-exit-job-failed"),
        "status": "pending_independent_review",
        "test_materialized": False, "training_authorized": False, "files": hashes,
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
