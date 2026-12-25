"""Docker Compose implementation for the N1-N6 DEV pilot.

This module never reads label files. A per-case label is emitted by the caller
through label_seal.py, and case orchestration is fail-stop in pilot_runner.py.
"""
from __future__ import annotations

import csv
import json
import statistics
import os
from pathlib import Path
import subprocess
import time
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

import yaml


ROOT = Path(__file__).resolve().parents[3]
HOTEL_DIR = Path(os.environ.get("LOGRCA_HOTEL_DIR", ROOT / "references/hotelReservation"))
COMPOSE = HOTEL_DIR / "docker-compose.yml"
OBSERVABILITY = ROOT / "collection/kit/compose/observability.compose.yaml"
STRESS_NG = ROOT / "collection/kit/tools/stress-ng-V0.22.02-linux-amd64-static"
PUMBA_IMAGE = "ghcr.io/alexei-led/pumba:latest@sha256:11ed15538c7ec688628e2f53917d949e8c16418c146742731c3030ef276b6057"
PUMBA_STRESS_IMAGE = "logrca/pumba-stress:0.22.02-local"
PUMBA_TC_IMAGE = "ghcr.io/alexei-led/pumba-alpine-nettools:latest@sha256:02a82ce2d64796dbf08fd1277c223eae5b9c9610337ddcb8417da01038cb43a6"


def _run(argv: list[str], *, cwd: Path | None = None, check: bool = True) -> str:
    result = subprocess.run(argv, cwd=cwd, text=True, capture_output=True, check=False)
    if check and result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {argv[0]} {argv[1:]}; {result.stderr[-1200:]}")
    return result.stdout.strip()


def pumba_wrapper_command(name: str, args: list[str]) -> list[str]:
    return ["docker", "run", "-d", "--name", name, "--cgroupns=host", "--privileged",
            "-v", "/var/run/docker.sock:/var/run/docker.sock",
            "-v", "/sys/fs/cgroup:/sys/fs/cgroup:rw", PUMBA_IMAGE, *args]


def pumba_fault_args(fault: str, duration: int, target: str) -> list[str]:
    if fault in {"CPU", "MEM", "DISK"}:
        stressors = {"CPU": f"--cpu 1 --timeout {duration}s",
                     "MEM": f"--vm 1 --vm-bytes 256M --timeout {duration}s",
                     "DISK": f"--hdd 1 --hdd-bytes 128M --timeout {duration}s"}[fault]
        return ["stress", "--inject-cgroup", "--pull-image=false", "--duration", f"{duration}s",
                f"--stress-image={PUMBA_STRESS_IMAGE}", f"--stressors={stressors}", target]
    if fault == "DELAY":
        return ["netem", f"--tc-image={PUMBA_TC_IMAGE}", "--duration", f"{duration}s",
                "delay", "--time", "120", "--jitter", "10", target]
    if fault == "LOSS":
        return ["netem", f"--tc-image={PUMBA_TC_IMAGE}", "--duration", f"{duration}s",
                "loss", "--percent", "5", target]
    raise ValueError(f"unsupported Pumba fault: {fault}")


def netem_qdisc_active(output: str, fault: str) -> bool:
    """Return whether `tc qdisc show` confirms the requested netem effect."""
    text = output.lower()
    if "netem" not in text:
        return False
    if fault == "DELAY":
        return "delay" in text
    if fault == "LOSS":
        return "loss" in text
    raise ValueError(f"qdisc verification is only defined for DELAY/LOSS, got {fault}")


def verify_netem_qdisc(target_id: str, fault: str) -> dict[str, Any]:
    """Inspect tc in the target container's network namespace and retain diagnostics."""
    if fault not in {"DELAY", "LOSS"}:
        raise ValueError(f"unsupported netem fault: {fault}")
    command = ["docker", "run", "--rm", "--network", f"container:{target_id}",
               "--cap-add", "NET_ADMIN", "--entrypoint", "tc", PUMBA_TC_IMAGE,
               "qdisc", "show", "dev", "eth0"]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    output = result.stdout + result.stderr
    return {"confirmed": result.returncode == 0 and netem_qdisc_active(output, fault),
            "command": command, "returncode": result.returncode,
            "stdout": result.stdout[-6000:], "stderr": result.stderr[-6000:]}


def locked_stress_image_id(lock_path: Path | None = None) -> str:
    lock_path = lock_path or ROOT / "IMAGES.lock"
    prefix = PUMBA_STRESS_IMAGE + "=sha256:"
    for line in lock_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            digest = line[len(prefix):].strip()
            if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
                return "sha256:" + digest
    raise RuntimeError("Pumba stress image ID must be recorded in IMAGES.lock before fault injection")


class ComposeAdapter:
    """Compose runtime with constrained service names and checked teardown."""

    def __init__(self, system_file: Path | str | None = None, project: str = "logrca-pilot"):
        self.system_file = Path(system_file or ROOT / "collection/kit/systems/hotel-reservation-compose.yaml")
        self.system = yaml.safe_load(self.system_file.read_text(encoding="utf-8"))
        self.project = project
        self.project_dir = HOTEL_DIR
        self.compose = [
            "docker", "compose", "--project-name", project,
            "--project-directory", str(self.project_dir),
            "-f", str(COMPOSE), "-f", str(OBSERVABILITY),
        ]
        self.sidecars: dict[str, str] = {}
        self.netem_confirmed: dict[str, bool] = {}

    def deploy(self) -> None:
        _run([*self.compose, "up", "-d"])

    def ready(self, timeout_seconds: int = 180) -> bool:
        deadline = time.monotonic() + timeout_seconds
        services = [item["name"] for item in self.system["services"]]
        while time.monotonic() < deadline:
            states = []
            for service in services:
                cid = _run([*self.compose, "ps", "-q", service], check=False)
                if not cid:
                    states.append(False)
                    continue
                state = _run(["docker", "inspect", "--format", "{{.State.Running}}", cid], check=False)
                states.append(state.lower() == "true")
            if states and all(states):
                return self.smoke_endpoints()
            time.sleep(2)
        return False

    def smoke_endpoints(self) -> bool:
        for check in self.system.get("health_checks", []):
            try:
                with urlopen(check["url"], timeout=3) as response:
                    if response.status not in (200, 204):
                        return False
            except Exception:
                return False
        return True

    def start_load(self, rate_rps: int = 20, duration_seconds: int = 600) -> str:
        if rate_rps <= 0 or duration_seconds <= 0:
            raise ValueError("load rate and duration must be positive")
        return _run([*self.compose, "run", "-d", "--no-deps", "loadgen",
                     "-s", "/src/hotel_routes.lua", "-t", "1", "-c", "8", "-d", f"{duration_seconds}s",
                     "-R", str(rate_rps), "http://frontend:5000"])

    def stop_load(self, container_id: str) -> None:
        _run(["docker", "stop", "--time", "5", container_id], check=False)

    def target_id(self, service: str) -> str:
        allowed = {item["name"] for item in self.system["services"]}
        if service not in allowed:
            raise ValueError(f"service is not in the registered system config: {service}")
        cid = _run([*self.compose, "ps", "-q", service])
        if not cid:
            raise RuntimeError(f"no Compose container for {service}")
        return cid

    def inject(self, case: dict[str, Any]) -> dict[str, Any]:
        service, fault = case["service"], case["fault"]
        target = self.target_id(service)
        name = f"logrca-{case['case_id']}-fault"
        duration = int(case.get("fault_duration_seconds", 60))
        if fault == "SHAM":
            return {"injected": False, "service": service, "fault": fault, "target_id": target}
        expected_image = locked_stress_image_id() if fault in {"CPU", "MEM", "DISK"} else None
        if expected_image:
            actual_image = _run(["docker", "image", "inspect", "--format", "{{.Id}}", PUMBA_STRESS_IMAGE], check=False)
            if actual_image != expected_image:
                raise RuntimeError("local Pumba stress image ID differs from IMAGES.lock")
        pumba_args = pumba_fault_args(fault, duration, target)
        command = pumba_wrapper_command(name, pumba_args)
        try:
            cid = _run(command)
        except Exception as exc:
            return {"injected": False, "service": service, "fault": fault,
                    "target_id": target, "command": command,
                    "error": f"{type(exc).__name__}: {str(exc)[-2000:]}"}
        time.sleep(1)
        running = _run(["docker", "inspect", "--format", "{{.State.Running}}", cid], check=False)
        sidecar_logs = _run(["docker", "logs", cid], check=False)[-6000:]
        if running.lower() != "true":
            _run(["docker", "rm", "-f", cid], check=False)
            return {"injected": False, "service": service, "fault": fault,
                    "target_id": target, "sidecar_id": cid, "command": command,
                    "sidecar_logs": sidecar_logs, "error": "pumba_sidecar_not_running"}
        self.sidecars[case["case_id"]] = cid
        audit = {"service": service, "fault": fault, "target_id": target,
                 "sidecar_id": cid, "command": command, "sidecar_logs": sidecar_logs}
        if fault in {"DELAY", "LOSS"}:
            verification = verify_netem_qdisc(target, fault)
            self.netem_confirmed[case["case_id"]] = bool(verification["confirmed"])
            audit["qdisc_verification"] = verification
        return {"injected": True, "service": service, "fault": fault, "target_id": target,
                "sidecar_id": cid, "started_at": time.time(),
                "netem_confirmed": self.netem_confirmed.get(case["case_id"]),
                "audit": audit}

    def revert(self, case: dict[str, Any]) -> dict[str, Any]:
        cid = self.sidecars.pop(case["case_id"], None)
        if not cid:
            return {"reverted": case.get("fault") == "SHAM", "reason": "no active sidecar"}
        out = _run(["docker", "stop", "--time", "5", cid], check=False)
        still_running = _run(["docker", "inspect", "--format", "{{.State.Running}}", cid], check=False)
        ok = not still_running or still_running.lower() == "false"
        if not ok:
            raise RuntimeError(f"fault helper did not stop: {cid}")
        _run(["docker", "rm", "-f", cid], check=False)
        return {"reverted": True, "stop_output": out}

    def collect(self, directory: Path, start: float, end: float) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=True)
        samples = self._query_cadvisor(start, end)
        spans = self._query_jaeger(start, end)
        metrics_path, traces_path = directory / "metrics.csv", directory / "traces.csv"
        self._write_metrics(metrics_path, samples)
        self._write_traces(traces_path, spans)
        return {"metrics": str(metrics_path), "traces": str(traces_path),
                "metric_rows": len(samples), "span_rows": len(spans),
                "start": start, "end": end}

    def gate_window(self, case_dir: Path, start: float, end: float,
                    plan: dict[str, Any]) -> dict[str, Any]:
        metrics_path = case_dir / "continuous/metrics.csv"
        traces_path = case_dir / "continuous/traces.csv"
        if not metrics_path.is_file() or not traces_path.is_file():
            return {"cpu_cores": [], "memory_bytes": [], "span_latency_ms": [], "span_error_pct": []}
        metrics = list(csv.DictReader(metrics_path.open(encoding="utf-8-sig", newline="")))
        target = plan["service"]
        cpu_col, mem_col = f"{target}_cpu_usage_seconds_total", f"{target}_memory_working_set_bytes"
        disk_col = f"{target}_disk_write_bytes_total"
        counters, memory, disk = [], [], []
        for row in metrics:
            stamp = float(row["time"])
            if not start <= stamp <= end:
                continue
            if row.get(mem_col):
                memory.append(float(row[mem_col]))
            if row.get(cpu_col):
                counters.append((stamp, float(row[cpu_col])))
            if row.get(disk_col):
                disk.append((stamp, float(row[disk_col])))
        cores = []
        for (t0, v0), (t1, v1) in zip(counters, counters[1:]):
            if t1 > t0 and v1 >= v0:
                cores.append((v1 - v0) / (t1 - t0))
        disk_rates = []
        for (t0, v0), (t1, v1) in zip(disk, disk[1:]):
            if t1 > t0 and v1 >= v0:
                disk_rates.append((v1 - v0) / (t1 - t0))
        spans = list(csv.DictReader(traces_path.open(encoding="utf-8-sig", newline="")))
        target_spans = [s for s in spans if s.get("serviceName") == target
                        and start <= float(s["startTime"]) / 1e6 <= end]
        latency = [float(s["duration"]) / 1000 for s in target_spans]
        errors = 100.0 * sum(s.get("status") == "error" for s in target_spans) / len(target_spans) if target_spans else None
        return {"cpu_cores": cores, "memory_bytes": memory,
                "disk_write_bytes_per_second": disk_rates,
                "span_latency_ms": latency, "span_error_pct": [] if errors is None else [errors],
                "netem_confirmed": self.netem_confirmed.get(plan.get("case_id", ""), False)}

    def affected_services(self, collected: dict[str, Any], onset: float) -> list[str]:
        spans = list(csv.DictReader(Path(collected["traces"]).open(encoding="utf-8-sig", newline="")))
        services = sorted({s.get("serviceName", "") for s in spans if s.get("serviceName")})
        affected = []
        for service in services:
            base = [s for s in spans if s.get("serviceName") == service
                    and onset - 180 <= float(s["startTime"]) / 1e6 < onset - 60]
            recent = [s for s in spans if s.get("serviceName") == service
                      and onset <= float(s["startTime"]) / 1e6 <= onset + 120]
            if not base or not recent:
                continue
            base_err = sum(s.get("status") == "error" for s in base) / len(base)
            recent_err = sum(s.get("status") == "error" for s in recent) / len(recent)
            b95 = _percentile([float(s["duration"]) for s in base], .95)
            r95 = _percentile([float(s["duration"]) for s in recent], .95)
            if (recent_err - base_err) >= .05 or (b95 and r95 and r95 >= b95 * 1.5):
                affected.append(service)
        return affected

    def _query_cadvisor(self, start: float, end: float) -> list[dict[str, Any]]:
        metric_names = self.system["metric_map"]
        rows: dict[float, dict[str, Any]] = {}
        for service in [item["name"] for item in self.system["services"]]:
            for logical, prom_metric in metric_names.items():
                if prom_metric is None:
                    continue
                query = f'{prom_metric}{{container_label_com_docker_compose_service="{service}"}}'
                params = urlencode({"query": query, "start": start, "end": end, "step": "15s"})
                url = self.system["prometheus_url"].rstrip("/") + "/api/v1/query_range?" + params
                with urlopen(url, timeout=10) as response:
                    payload = json.load(response)
                if payload.get("status") != "success":
                    continue
                for series in payload.get("data", {}).get("result", []):
                    for ts, val in series.get("values", []):
                        stamp = float(ts)
                        rows.setdefault(stamp, {"time": stamp})[f"{service}_{logical}"] = val
        return [rows[k] for k in sorted(rows)]

    def _query_jaeger(self, start: float, end: float) -> list[dict[str, Any]]:
        service_names = [item["trace_service"] for item in self.system["services"]]
        output = []
        base = self.system["jaeger_url"].rstrip("/")
        for service in service_names:
            params = urlencode({"service": service, "start": int(start * 1e6),
                                "end": int(end * 1e6), "limit": 5000})
            with urlopen(base + "/api/traces?" + params, timeout=20) as response:
                payload = json.load(response)
            for trace in payload.get("data", []):
                processes = trace.get("processes", {})
                for span in trace.get("spans", []):
                    refs = span.get("references", [])
                    parent = next((r.get("spanID") for r in refs if r.get("refType") == "CHILD_OF"), "")
                    process = processes.get(span.get("processID"), {})
                    output.append({"traceID": trace.get("traceID", ""), "spanID": span.get("spanID", ""),
                                   "parentSpanID": parent, "serviceName": process.get("serviceName", ""),
                                   "startTime": span.get("startTime", 0), "duration": span.get("duration", 0),
                                   "status": "error" if any(t.get("key") == "error" and str(t.get("value", "")).lower() in {"true", "1"} for t in span.get("tags", [])) else "ok"})
        return output

    @staticmethod
    def _write_metrics(path: Path, rows: list[dict[str, Any]]) -> None:
        columns = sorted({k for row in rows for k in row if k != "time"})
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["time", *columns])
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _write_traces(path: Path, rows: list[dict[str, Any]]) -> None:
        columns = ["traceID", "spanID", "parentSpanID", "serviceName", "startTime", "duration", "status"]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    return vals[min(len(vals) - 1, max(0, int((len(vals) - 1) * q)))]


def compose_command(argv: list[str]) -> list[str]:
    """Pure helper to verify command construction without starting Docker."""
    return ["docker", "compose", "--project-name", "logrca-pilot", *argv]
