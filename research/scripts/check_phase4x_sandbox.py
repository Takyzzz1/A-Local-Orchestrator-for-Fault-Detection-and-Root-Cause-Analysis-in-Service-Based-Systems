"""Read-only Docker/kind resource gate. Does not pull or delete images."""

import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
GIB_FLOOR = 6_000_000_000
DISK_GO = 10_000_000_000
VN = timezone(timedelta(hours=7))


def probe(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=12, check=False)
        return {"exit": p.returncode, "output": (p.stdout + p.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"exit": None, "output": str(error)}


def main():
    now = datetime.now(VN)
    docker = probe(["docker", "version", "--format", "{{.Server.Version}}"])
    inside = probe(["docker", "exec", "kind-control-plane", "kubectl", "--kubeconfig",
                    "/etc/kubernetes/admin.conf", "--request-timeout=5s", "get", "nodes", "-o", "json"])
    disk = shutil.disk_usage(ROOT).free
    available = psutil.virtual_memory().available
    node_ready = False
    if inside["exit"] == 0:
        nodes = json.loads(inside["output"])["items"]
        node_ready = bool(nodes) and all(any(condition["type"] == "Ready" and condition["status"] == "True"
                                     for condition in node["status"]["conditions"]) for node in nodes)
    reasons = []
    if docker["exit"] != 0 or not node_ready:
        reasons.append("Docker or current kind node readiness unverified")
    if disk < DISK_GO:
        reasons.append("Disk already below the 10 GB post-pull GO minimum")
    if available < GIB_FLOOR:
        reasons.append("Available host RAM below the 6 GB collection stop floor")

    report = {"checked_at": now.isoformat(), "is_scheduled_gate": now.hour == 9 and now.minute < 3,
              "docker_server": docker, "kind_node_ready": node_ready,
              "kind_cli_on_path": shutil.which("kind") is not None, "available_host_ram_bytes": available,
              "disk_free_bytes": disk, "image_pull": "Not attempted in this read-only gate",
              "decision": "NO-GO" if reasons else "PENDING_IMAGE_AND_COLLECTOR_CHECK", "reasons": reasons}
    out = ROOT / "runs/rebuild/phase4x"
    out.mkdir(exist_ok=True)
    filename = "T2_0900_GATE.json" if now.hour == 9 and now.minute < 3 else "T2_READINESS_PROBE.json"
    (out / filename).write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
