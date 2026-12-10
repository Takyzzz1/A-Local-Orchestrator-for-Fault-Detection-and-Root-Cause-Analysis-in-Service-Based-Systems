from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import statistics
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from logrca.preprocessing.gnn3_outcomes import (  # noqa: E402
    SCHEMA_VERSION,
    SPLIT_SCHEMA_VERSION,
)


PROBLEM_ID = "scale_pod_zero_social_net-mitigation-1"
TARGET_DEPLOYMENT = "user-service"
NAMESPACE_PREFIX = "gnn3-socialnet-"
ACTOR_ID = "logrca-aiopslab-collector-v1"


def _run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=check)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _iso_time(timestamp: float) -> str:
    return (
        datetime.fromtimestamp(timestamp, timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _verify_sandbox_context() -> None:
    context = _run(["kubectl", "config", "current-context"]).stdout.strip()
    contexts = _run(["kubectl", "config", "get-contexts", "-o", "name"]).stdout.splitlines()
    if context != "kind-kind" or contexts != ["kind-kind"]:
        raise RuntimeError(
            "Refusing to run: KUBECONFIG must expose only the kind-kind context."
        )

    nodes = json.loads(_run(["kubectl", "get", "nodes", "-o", "json"]).stdout)
    node_names = sorted(
        item["metadata"]["name"] for item in nodes.get("items", [])
    )
    if node_names != ["kind-control-plane"]:
        raise RuntimeError(
            f"Refusing to run on unexpected cluster nodes: {node_names}"
        )


def _verify_namespace_is_new(namespace: str) -> None:
    result = _run(
        ["kubectl", "get", "namespace", namespace, "-o", "name"],
        check=False,
    )
    if result.returncode == 0:
        raise RuntimeError(f"Refusing to reuse existing namespace: {namespace}")
    if "NotFound" not in result.stderr and "not found" not in result.stderr.lower():
        raise RuntimeError(
            f"Could not verify namespace absence: {result.stderr.strip()}"
        )


def _snapshot(kubectl: Any, namespace: str) -> dict[str, Any]:
    deployment = kubectl.get_deployment(TARGET_DEPLOYMENT, namespace)
    if deployment is None:
        raise RuntimeError(f"Deployment {TARGET_DEPLOYMENT} is missing")
    now = time.time()
    return {
        "captured_at": now,
        "captured_at_utc": _iso_time(now),
        "deployment": {
            "name": deployment.metadata.name,
            "namespace": deployment.metadata.namespace,
            "uid": deployment.metadata.uid,
            "generation": deployment.metadata.generation,
        },
        "desired_replicas": int(deployment.spec.replicas or 0),
        "ready_replicas": int(deployment.status.ready_replicas or 0),
        "available_replicas": int(deployment.status.available_replicas or 0),
    }


def _wait_for_replicas(
    kubectl: Any,
    namespace: str,
    desired: int,
    available: int,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    latest = None
    while time.monotonic() < deadline:
        latest = _snapshot(kubectl, namespace)
        if (
            latest["desired_replicas"] == desired
            and latest["available_replicas"] == available
        ):
            return latest
        time.sleep(1)
    raise TimeoutError(
        f"Deployment did not reach desired={desired}, available={available}; "
        f"last state={latest}"
    )


def _sample_window(kubectl: Any, namespace: str, duration: float) -> dict[str, Any]:
    start = time.time()
    samples = []
    deadline = time.monotonic() + duration
    while True:
        samples.append(_snapshot(kubectl, namespace))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(1.0, remaining))
    end = time.time()
    return {
        "start": start,
        "end": end,
        "start_utc": _iso_time(start),
        "end_utc": _iso_time(end),
        "samples": samples,
    }


def _time_strictly_after(reference: float) -> float:
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        timestamp = time.time()
        if timestamp > reference:
            return timestamp
        time.sleep(0.001)
    raise TimeoutError("System clock did not advance beyond the pre-action window")


def _evidence_ref(
    package_root: Path, path: Path, source_record_id: str
) -> dict[str, str]:
    return {
        "source_record_id": source_record_id,
        "locator": path.relative_to(package_root).as_posix(),
        "sha256": _sha256(path),
    }


def _mean_metric(window: dict[str, Any], key: str) -> float:
    return float(statistics.mean(sample[key] for sample in window["samples"]))


def _git_revision(path: Path) -> str:
    return _run(["git", "-C", str(path), "rev-parse", "HEAD"]).stdout.strip()


def _persist_draft(
    package_root: Path,
    record: dict[str, Any],
    source: dict[str, str],
    collection_run: dict[str, str],
) -> None:
    records_path = package_root / "draft-records.jsonl"
    split_path = package_root / "source-split-manifest.json"
    manifest_path = package_root / "manifest.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Existing collection manifest has a different schema")
        if manifest.get("source") != source:
            raise ValueError("Existing bundle source changed; use a new output root")
        records = [
            json.loads(line)
            for line in records_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
        collection_runs = manifest.get("collection_runs")
        if not isinstance(collection_runs, list):
            raise ValueError("Existing collection manifest has no collection_runs")
    else:
        if records_path.exists() or split_path.exists():
            raise ValueError("Incomplete existing collection bundle; refusing to append")
        records = []
        collection_runs = []
        split_manifest = {
            "schema_version": SPLIT_SCHEMA_VERSION,
            "test_rows_materialized": False,
            "groups_by_split": {"train": [], "validation": []},
        }

    if any(item["sample_id"] == record["sample_id"] for item in records):
        raise ValueError(f"Duplicate sample ID: {record['sample_id']}")
    if any(item.get("run_id") == collection_run["run_id"] for item in collection_runs):
        raise ValueError(f"Duplicate collection run ID: {collection_run['run_id']}")
    group_id = record["group_id"]
    split = record["split"]
    for existing_split, group_ids in split_manifest["groups_by_split"].items():
        if group_id in group_ids:
            raise ValueError(f"Group already assigned to {existing_split}: {group_id}")
    split_manifest["groups_by_split"][split].append(group_id)
    records.append(record)
    collection_runs.append(collection_run)

    records_bytes = "".join(
        json.dumps(item, ensure_ascii=True, sort_keys=True) + "\n"
        for item in records
    ).encode("utf-8")
    records_path.write_bytes(records_bytes)
    _write_json(split_path, split_manifest)
    manifest = {
        "bundle_status": "PENDING_INDEPENDENT_REVIEW",
        "schema_version": SCHEMA_VERSION,
        "records_file": records_path.name,
        "records_sha256": _sha256(records_path),
        "record_count": len(records),
        "source_split_manifest_file": split_path.name,
        "source_split_manifest_sha256": _sha256(split_path),
        "test_rows_materialized": False,
        "source": source,
        "collection_runs": collection_runs,
        "review_note": (
            "Draft evidence only; do not train or claim verified outcomes until "
            "an independent reviewer inspects the evidence and signs each record."
        ),
    }
    _write_json(manifest_path, manifest)


def collect(args: argparse.Namespace) -> dict[str, Any]:
    if not args.execute:
        raise RuntimeError("Pass --execute to authorize the sandbox workload.")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,20}", args.run_id):
        raise ValueError("run-id must contain 1-21 lowercase letters, digits, or hyphens")
    if args.window_seconds < 2 or args.window_seconds > 60:
        raise ValueError("window-seconds must be between 2 and 60")

    package_root = args.output_root.resolve()
    namespace = f"{NAMESPACE_PREFIX}{args.run_id}"
    _verify_sandbox_context()
    _verify_namespace_is_new(namespace)

    aiopslab_root = args.aiopslab_root.resolve()
    if not (aiopslab_root / "aiopslab" / "config.yml").is_file():
        raise FileNotFoundError(f"AIOpsLab config not found under {aiopslab_root}")

    sys.path.insert(0, str(aiopslab_root))
    socialnet_module = importlib.import_module("aiopslab.service.apps.socialnet")
    problem_module = importlib.import_module(
        "aiopslab.orchestrator.problems.scale_pod.scale_pod_social_net"
    )
    kubectl_module = importlib.import_module("aiopslab.service.kubectl")
    paths_module = importlib.import_module("aiopslab.paths")
    ScalePodSocialNetBaseTask = getattr(
        problem_module, "ScalePodSocialNetBaseTask"
    )
    KubeCtl = getattr(kubectl_module, "KubeCtl")
    SOCIAL_NETWORK_METADATA = getattr(paths_module, "SOCIAL_NETWORK_METADATA")

    original_metadata = Path(SOCIAL_NETWORK_METADATA)
    metadata = json.loads(original_metadata.read_text(encoding="utf-8"))
    release_name = f"social-network-{args.run_id}"
    metadata["Namespace"] = namespace
    metadata["Helm Config"]["namespace"] = namespace
    metadata["Helm Config"]["release_name"] = release_name

    run_root = package_root / "work" / args.run_id
    run_root.mkdir(parents=True, exist_ok=False)
    metadata_path = run_root / "social-network.json"
    _write_json(metadata_path, metadata)
    setattr(socialnet_module, "SOCIAL_NETWORK_METADATA", str(metadata_path))

    action_id = f"action-{args.run_id}"
    fault_id = f"fault-{args.run_id}"
    pre_id = f"pre-{args.run_id}"
    post_id = f"post-{args.run_id}"
    evidence_dir = package_root / "evidence"

    try:
        kubectl = KubeCtl()
        task = ScalePodSocialNetBaseTask()
        task.app.deploy()
        initial = _wait_for_replicas(kubectl, namespace, desired=1, available=1)
        deployment_uid = initial["deployment"]["uid"]
        fault_started = time.time()
        fault_command = [
            "kubectl",
            "--context",
            "kind-kind",
            "scale",
            f"deployment/{TARGET_DEPLOYMENT}",
            "--replicas=0",
            "--namespace",
            namespace,
        ]
        fault_result = _run(fault_command)
        fault_finished = time.time()
        _wait_for_replicas(kubectl, namespace, desired=0, available=0)
        pre_window = _sample_window(kubectl, namespace, args.window_seconds)

        action_started = _time_strictly_after(pre_window["end"])
        command = [
            "kubectl",
            "--context",
            "kind-kind",
            "scale",
            f"deployment/{TARGET_DEPLOYMENT}",
            "--replicas=1",
            "--namespace",
            namespace,
        ]
        action_result = _run(command)
        action_finished = time.time()
        recovered = _wait_for_replicas(kubectl, namespace, desired=1, available=1)
        post_window = _sample_window(kubectl, namespace, args.window_seconds)

        if not pre_window["end"] < action_started < post_window["start"]:
            raise RuntimeError("Pre/action/post timestamps are not strictly ordered")
        if recovered["deployment"]["uid"] != deployment_uid:
            raise RuntimeError("Target deployment identity changed during the episode")

        action_evidence_path = evidence_dir / "actions" / f"{action_id}.json"
        fault_evidence_path = evidence_dir / "faults" / f"{fault_id}.json"
        pre_evidence_path = evidence_dir / "windows" / f"{pre_id}.json"
        post_evidence_path = evidence_dir / "windows" / f"{post_id}.json"
        _write_json(
            fault_evidence_path,
            {
                "source_record_id": fault_id,
                "problem_id": PROBLEM_ID,
                "actor_id": ACTOR_ID,
                "command": fault_command,
                "started_at": fault_started,
                "started_at_utc": _iso_time(fault_started),
                "finished_at": fault_finished,
                "finished_at_utc": _iso_time(fault_finished),
                "returncode": fault_result.returncode,
                "stdout": fault_result.stdout,
                "stderr": fault_result.stderr,
                "cluster_context": "kind-kind",
                "namespace": namespace,
                "target_deployment_uid": deployment_uid,
            },
        )
        _write_json(
            action_evidence_path,
            {
                "source_record_id": action_id,
                "problem_id": PROBLEM_ID,
                "actor_type": "automation",
                "actor_id": ACTOR_ID,
                "execution_status": "executed",
                "command": command,
                "started_at": action_started,
                "started_at_utc": _iso_time(action_started),
                "finished_at": action_finished,
                "finished_at_utc": _iso_time(action_finished),
                "returncode": action_result.returncode,
                "stdout": action_result.stdout,
                "stderr": action_result.stderr,
                "cluster_context": "kind-kind",
                "namespace": namespace,
                "target_deployment_uid": deployment_uid,
            },
        )
        _write_json(
            pre_evidence_path,
            {"source_record_id": pre_id, "window": pre_window},
        )
        _write_json(
            post_evidence_path,
            {"source_record_id": post_id, "window": post_window},
        )

        record = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": f"aiopslab-socialnet-{args.run_id}",
            "incident_id": f"{PROBLEM_ID}:{args.run_id}",
            "target_entity_id": deployment_uid,
            "application_family": "deathstarbench_social_network",
            "deployment_id": release_name,
            "group_id": f"aiopslab-socialnet-{args.run_id}",
            "split": args.split,
            "action_id": "restore_deployment_replicas_one",
            "action_type": "kubernetes_deployment_scale",
            "actor_type": "automation",
            "actor_id": ACTOR_ID,
            "execution_status": "executed",
            "action_event_id": action_id,
            "action_time": action_started,
            "action_evidence": _evidence_ref(
                package_root, action_evidence_path, action_id
            ),
            "incident_evidence": _evidence_ref(
                package_root, fault_evidence_path, fault_id
            ),
            "scenario_config_evidence": _evidence_ref(
                package_root, metadata_path, f"config-{args.run_id}"
            ),
            "pre_window": {
                "start": pre_window["start"],
                "end": pre_window["end"],
                "source_event_id": pre_id,
                "evidence_ref": _evidence_ref(package_root, pre_evidence_path, pre_id),
            },
            "post_window": {
                "start": post_window["start"],
                "end": post_window["end"],
                "source_event_id": post_id,
                "evidence_ref": _evidence_ref(
                    package_root, post_evidence_path, post_id
                ),
            },
            "metrics": [
                {
                    "metric_id": "kubernetes.deployment.available_replicas",
                    "unit": "replicas",
                    "before": _mean_metric(pre_window, "available_replicas"),
                    "after": _mean_metric(post_window, "available_replicas"),
                },
                {
                    "metric_id": "kubernetes.deployment.ready_replicas",
                    "unit": "replicas",
                    "before": _mean_metric(pre_window, "ready_replicas"),
                    "after": _mean_metric(post_window, "ready_replicas"),
                },
            ],
            "review": {"status": "pending_independent_review"},
        }
        source = {
            "benchmark": "AIOpsLab",
            "problem_id": PROBLEM_ID,
            "aiopslab_revision": _git_revision(aiopslab_root),
            "application_submodule_revision": _git_revision(
                aiopslab_root / "aiopslab-applications"
            ),
            "collector_sha256": _sha256(Path(__file__).resolve()),
            "split_assignment": (
                "predeclared per isolated deployment run; not inherited from AIOpsLab"
            ),
            "image_digest_policy": (
                "The pinned benchmark source references image tags; image digests "
                "were not independently pinned."
            ),
        }
        collection_run = {
            "run_id": args.run_id,
            "sample_id": record["sample_id"],
            "group_id": record["group_id"],
            "split": args.split,
            "namespace": namespace,
            "deployment_id": release_name,
            "target_deployment_uid": deployment_uid,
            "scenario_config_sha256": record["scenario_config_evidence"]["sha256"],
            "fault_event_id": fault_id,
            "action_event_id": action_id,
        }
        _persist_draft(package_root, record, source, collection_run)
        return {
            "bundle_status": "PENDING_INDEPENDENT_REVIEW",
            "sample_id": record["sample_id"],
            "group_id": record["group_id"],
            "split": args.split,
            "target_entity_id": deployment_uid,
            "available_replicas_before": record["metrics"][0]["before"],
            "available_replicas_after": record["metrics"][0]["after"],
            "namespace": namespace,
        }
    finally:
        cleanup = _run(
            [
                "kubectl",
                "--context",
                "kind-kind",
                "delete",
                "namespace",
                namespace,
                "--ignore-not-found=true",
                "--wait=true",
                "--timeout=180s",
            ],
            check=False,
        )
        setattr(socialnet_module, "SOCIAL_NETWORK_METADATA", str(original_metadata))
        if cleanup.returncode != 0:
            raise RuntimeError(
                f"Sandbox namespace cleanup failed: {cleanup.stderr.strip()}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Collect one measured AIOpsLab action episode into a draft GNN3 bundle. "
            "The script requires an isolated kubeconfig containing only kind-kind."
        )
    )
    parser.add_argument("--aiopslab-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--run-id", default=uuid.uuid4().hex[:8])
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Required acknowledgement that this runs a fault/recovery in kind-kind.",
    )
    args = parser.parse_args()
    print(json.dumps(collect(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
