"""Registered three-mode Hotel pilot. Never scores models or reads sealed labels."""
from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen

import psutil

import run_pilot as io_helpers


ROOT = Path(__file__).resolve().parent
CLUSTER = "kind-logrca-hotel-campaign"
NODE = "logrca-hotel-campaign-control-plane"
NAMESPACE = "hotel-pilot"
FRONT, PROM, JAEGER, LOKI = (f"http://127.0.0.1:{port}" for port in (18500, 19090, 18686, 13100))
BASELINE_S = 210
FAULT_S = 210
RECOVERY_MIN_S = 60
RECOVERY_MAX_S = 240
RPS = 20
APP_SERVICES = ("frontend", "search", "geo", "rate", "profile", "recommendation", "reservation", "user")
CASES = (("CPU", "search", "cpu"), ("DELAY", "geo", "delay"), ("LOSS", "reservation", "loss"))
FORBIDDEN = ("train_base_models", "run_prompt_p", "run_rw_shared_encoder", "pytest", "torchrun")


def run(argv, *, capture=True, check=True, timeout=30):
    return subprocess.run(argv, check=check, text=True, capture_output=capture, timeout=timeout)


def api(base, route, query=None):
    return io_helpers.api(base, route, query)


def safety_gate():
    ram = psutil.virtual_memory().available
    free_disk = shutil.disk_usage("C:\\").free
    free = run(["docker", "exec", NODE, "sh", "-lc", "free -m"], timeout=10).stdout
    match = re.search(r"^Mem:\s+(\d+)\s+(\d+)\s+(\d+)\s+\d+\s+\d+\s+(\d+)", free, re.M)
    if not match:
        raise RuntimeError("Cannot parse Docker VM free -m; safety gate is unknown")
    vm_available = int(match.group(4)) * 1024 * 1024
    state = {"windows_available_bytes": ram, "docker_vm_available_bytes": vm_available,
             "c_free_bytes": free_disk, "windows_available_gib": round(ram / 2**30, 2),
             "docker_vm_available_mib": round(vm_available / 2**20), "c_free_gib": round(free_disk / 2**30, 2)}
    if ram < 3 * 2**30 or vm_available < 1 * 2**30 or free_disk < 15 * 2**30:
        raise RuntimeError("Resource gate crossed: " + json.dumps(state))
    active = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.pid == os.getpid():
                continue
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            if any(word in cmd for word in FORBIDDEN):
                active.append({"pid": proc.pid, "name": proc.info.get("name"), "cmd": cmd[:240]})
        except (psutil.Error, OSError):
            continue
    state["competing_training_processes"] = active
    if active:
        raise RuntimeError("Training process found during collection: " + json.dumps(active))
    return state


def app_preflight(kubectl):
    run([*kubectl, "wait", "--for=condition=Available", "deployment", "--all", "--timeout=180s"], timeout=190)
    services = set()
    for _ in range(30):
        try:
            services = set(api(JAEGER, "/api/services").get("data", []))
            targets_now = api(PROM, "/api/v1/targets")["data"]["activeTargets"]
            if services and any(t.get("health") == "up" for t in targets_now):
                break
        except (URLError, OSError, ValueError, KeyError):
            pass
        time.sleep(2)
    missing = sorted(set(APP_SERVICES) - services)
    targets = api(PROM, "/api/v1/targets")["data"]["activeTargets"]
    bad_targets = [t.get("scrapeUrl") for t in targets if t.get("health") != "up"]
    if missing or bad_targets:
        raise RuntimeError(f"Telemetry preflight failed; missing_services={missing}, nonhealthy_targets={bad_targets}")
    with urlopen(LOKI + "/ready", timeout=5) as response:
        if response.status != 200 or response.read().decode("utf-8").strip() != "ready":
            raise RuntimeError("Loki not ready")
    vector = run([*kubectl, "get", "daemonset", "vector", "-o", "json"], timeout=20).stdout
    if json.loads(vector)["status"].get("numberReady", 0) < 1:
        raise RuntimeError("Vector DaemonSet is not Ready")
    return {"jaeger_services": sorted(services), "prometheus_targets": len(targets), "vector_ready": True}


def make_workload(rng, i):
    return io_helpers.workload(rng, i)


def request_one(op, req):
    try:
        with urlopen(req, timeout=1.5) as response:
            response.read()
            return f"{op}/{response.status}"
    except Exception as exc:  # request errors are evidence, not runner crashes
        return f"{op}/{type(exc).__name__}"


def drive(seconds, rng, journal, stage):
    end = time.monotonic() + seconds
    next_send = time.monotonic()
    counts = {}
    pending = set()
    lock = threading.Lock()
    next_safety_check = time.monotonic()
    def finish(future):
        key = future.result()
        with lock:
            counts[key] = counts.get(key, 0) + 1
    with ThreadPoolExecutor(max_workers=48) as pool:
        while time.monotonic() < end:
            if time.monotonic() >= next_safety_check:
                state = safety_gate()
                journal.write(json.dumps({"t": time.time(), "stage": stage, "safety": state}) + "\n")
                journal.flush()
                next_safety_check = time.monotonic() + 15
            op, req = make_workload(rng, int(time.time() * 1000))
            future = pool.submit(request_one, op, req)
            future.add_done_callback(finish)
            pending.add(future)
            pending = {f for f in pending if not f.done()}
            next_send += 1 / RPS
            time.sleep(max(0, next_send - time.monotonic()))
            # A request timeout bounds normal pending work; never let a broken target grow an unbounded queue.
            if len(pending) > 96:
                raise RuntimeError(f"Request queue exceeded 96 during {stage}")
    for f in list(pending):
        try:
            f.result(timeout=3)
        except Exception:
            pass
    journal.write(json.dumps({"stage_summary": stage, "counts": counts}) + "\n")
    journal.flush()
    return counts


def prom_range(query, start, end, step=10):
    return api(PROM, "/api/v1/query_range", {"query": query, "start": start, "end": end, "step": step})["data"]["result"]


def cpu_values(service, start, end):
    query = f'sum(rate(container_cpu_usage_seconds_total{{namespace="{NAMESPACE}",pod=~"{service}-.*"}}[30s]))'
    rows = prom_range(query, start, end, 10)
    return [float(value) for row in rows for _, value in row.get("values", []) if value not in ("NaN", "+Inf", "-Inf")]


def memory_values(service, start, end):
    query = f'sum(container_memory_working_set_bytes{{namespace="{NAMESPACE}",pod=~"{service}-.*"}})'
    rows = prom_range(query, start, end, 10)
    return [float(value) for row in rows for _, value in row.get("values", []) if value not in ("NaN", "+Inf", "-Inf")]


def spans(service, start, end):
    out = []
    for left in range(int(start), int(end) + 1, 60):
        payload = api(JAEGER, "/api/traces", {"service": service, "start": left * 10**6,
                      "end": min(left + 60, int(end)) * 10**6, "limit": 3000}).get("data", [])
        for trace in payload:
            process = trace.get("processes", {})
            for span in trace.get("spans", []):
                name = process.get(span.get("processID"), {}).get("serviceName")
                if name == service and start * 10**6 <= span.get("startTime", 0) <= end * 10**6:
                    out.append(float(span.get("duration", 0)) / 1000.0)
    return out


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def med_mad(values):
    med = percentile(values, .5)
    return med, percentile([abs(v - med) for v in values], .5) if med is not None else None


def pod_pid(kubectl, service):
    pod = json.loads(run([*kubectl, "get", "pods", "-l", f"io.kompose.service={service}", "-o", "json"]).stdout)["items"][0]
    cid = pod["status"]["containerStatuses"][0]["containerID"].split("://", 1)[-1]
    info = json.loads(run(["docker", "exec", NODE, "crictl", "inspect", cid], timeout=20).stdout)
    return pod["metadata"]["name"], int(info["info"]["pid"])


def netem(kubectl, service, action):
    pod, pid = pod_pid(kubectl, service)
    if action in {"delay", "loss"}:
        params = ["delay", "200ms", "20ms"] if action == "delay" else ["loss", "20%"]
        run(["docker", "exec", NODE, "nsenter", "-t", str(pid), "-n", "tc", "qdisc", "add", "dev", "eth0", "root", "netem", *params], timeout=20)
        output = run(["docker", "exec", NODE, "nsenter", "-t", str(pid), "-n", "tc", "-s", "qdisc", "show", "dev", "eth0"]).stdout
        if "netem" not in output or (action == "delay" and "200ms" not in output) or (action == "loss" and "20%" not in output):
            raise RuntimeError(f"Fault qdisc not verified for {service}: {output}")
        return {"pod": pod, "pid": pid, "qdisc": output}
    output = run(["docker", "exec", NODE, "nsenter", "-t", str(pid), "-n", "tc", "-s", "qdisc", "show", "dev", "eth0"]).stdout
    if "netem" not in output:
        return {"pod": pod, "pid": pid, "qdisc": output, "drops": 0}
    m = re.search(r"dropped\s+(\d+)", output)
    return {"pod": pod, "pid": pid, "qdisc": output, "drops": int(m.group(1)) if m else 0}


def remove_netem(service, kubectl):
    _, pid = pod_pid(kubectl, service)
    result = run(["docker", "exec", NODE, "nsenter", "-t", str(pid), "-n", "tc", "qdisc", "del", "dev", "eth0", "root"], check=False)
    check = run(["docker", "exec", NODE, "nsenter", "-t", str(pid), "-n", "tc", "qdisc", "show", "dev", "eth0"]).stdout
    if "netem" in check:
        raise RuntimeError(f"Failed to remove netem on {service}: {check}")
    return {"returncode": result.returncode, "post_qdisc": check}


def effect_check(kind, service, started, baseline_duration_p50, baseline_cpu, kubectl):
    now = time.time()
    if kind == "cpu":
        vals = cpu_values(service, now - 40, now)
        observed = percentile(vals, .5) or 0
        return {"observed_cpu_cores": observed, "baseline_cpu_cores": baseline_cpu,
                "passed": observed >= .8 and observed >= max(.05, baseline_cpu * 3)}
    if kind == "delay":
        vals = spans(service, started, now)
        p50 = percentile(vals, .5)
        return {"span_count": len(vals), "baseline_span_p50_ms": baseline_duration_p50,
                "fault_span_p50_ms": p50, "passed": p50 is not None and baseline_duration_p50 is not None and p50 >= baseline_duration_p50 + 100}
    state = netem(kubectl, service, "check")
    return {"qdisc_drops": state["drops"], "qdisc": state["qdisc"], "passed": state["drops"] > 0}


def baseline_reference(start, end):
    refs = {}
    for service in APP_SERVICES:
        cpu = cpu_values(service, start + 60, end)
        mem = memory_values(service, start + 60, end)
        refs[service] = {"cpu_median": med_mad(cpu)[0], "cpu_mad": med_mad(cpu)[1],
                         "memory_median": med_mad(mem)[0], "memory_mad": med_mad(mem)[1]}
    return refs


def recovery_ok(refs, service, start, end, duration_baseline):
    checks = {}
    for name in APP_SERVICES:
        r = refs[name]
        for metric, getter, key in (("cpu", cpu_values, "cpu"), ("memory", memory_values, "memory")):
            values = getter(name, start, end)
            center, mad = r[f"{key}_median"], r[f"{key}_mad"]
            current = percentile(values, .5)
            if center is None or current is None:
                checks[f"{name}_{metric}"] = False
            elif mad and mad > 0:
                checks[f"{name}_{metric}"] = abs(current - center) / (1.4826 * mad) < 2
            else:
                tol = max(.05, .1 * abs(center)) if metric == "cpu" else max(16 * 2**20, .1 * abs(center))
                checks[f"{name}_{metric}"] = abs(current - center) <= tol
    recent = spans(service, start, end)
    b50, bmad, bp95 = duration_baseline["p50"], duration_baseline["mad"], duration_baseline["p95"]
    rp50 = percentile(recent, .5)
    if b50 is None or rp50 is None:
        checks["target_span_duration"] = False
    elif bmad and bmad > 0:
        checks["target_span_duration"] = abs(rp50 - b50) <= 2 * bmad
    else:
        checks["target_span_duration"] = rp50 <= (bp95 or b50)
    return all(checks.values()), checks


def validate_outputs(directory, started, ended):
    samples, columns = io_helpers.dump_metrics(directory, started, ended)
    traces_n, spans_n = io_helpers.dump_traces(directory, started, ended)
    logs_n, logs_by_service, log_meta = io_helpers.dump_logs(directory, started, ended,
                            ["kubectl", "--context", CLUSTER, "-n", NAMESPACE])
    services_by_bin = {}
    with (directory / "traces.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            bucket = int((float(row["startTime"]) / 1e6 - started) // 30)
            services_by_bin.setdefault(bucket, set()).add(row["serviceName"])
    expected_bins = range(max(1, math.ceil((ended - started) / 30)))
    incomplete = {str(bucket): sorted(set(APP_SERVICES) - services_by_bin.get(bucket, set()))
                  for bucket in expected_bins if set(APP_SERVICES) - services_by_bin.get(bucket, set())}
    result = {"metric_rows": samples, "metric_columns": columns, "traces": traces_n, "spans": spans_n,
              "log_rows": logs_n, "logs_by_service": logs_by_service, "log_qc": log_meta,
              "trace_service_gaps_by_30s_bin": incomplete,
              "all_app_services_in_each_observed_30s_bin": not incomplete}
    if not samples or not spans_n or incomplete or not log_meta["all_services_within_1_percent"]:
        raise RuntimeError("Episode telemetry QC failed: " + json.dumps(result))
    return result


def run_episode(index, kind, service, fault, output, kubectl, rng):
    directory = output / f"pilot-{index:02}-{kind.lower()}-{service}"
    directory.mkdir(parents=True, exist_ok=False)
    state = {"role": "technical_pilot", "fault": kind, "target": service, "seed": 1305,
             "started": time.time(), "preflight": safety_gate()}
    port_procs = io_helpers.live_ports(kubectl)
    cpu_proc = None
    qdisc_applied = False
    try:
        state["telemetry_preflight"] = app_preflight(kubectl)
        journal_path = directory / "isolation.jsonl"
        with journal_path.open("w", encoding="utf-8") as journal:
            baseline_start = time.time()
            state["normal"] = drive(210, rng, journal, "normal")
            inject_epoch = time.time()
            baseline_cpu = percentile(cpu_values(service, baseline_start + 60, inject_epoch), .5) or 0
            base_spans = spans(service, baseline_start, inject_epoch)
            base_duration = percentile(base_spans, .5)
            duration_mad = percentile([abs(x - base_duration) for x in base_spans], .5) if base_duration is not None else None
            duration_baseline = {"p50": base_duration, "mad": duration_mad, "p95": percentile(base_spans, .95)}
            state["baseline_reference"] = baseline_reference(baseline_start, inject_epoch)
            state["baseline_target_span_duration_ms"] = duration_baseline
            state["baseline_target_cpu_cores"] = baseline_cpu
            if fault == "cpu":
                cpu_proc = subprocess.Popen([*kubectl, "exec", f"deployment/{service}", "--", "timeout", "210s",
                                             "sh", "-c", "while :; do :; done"], stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL)
                state["injection_command_time"] = time.time()
                Path(directory / "inject_time.txt").write_text(f"{state['injection_command_time']:.6f}\n", encoding="ascii")
            else:
                qdisc_applied = True
                state["injection"] = netem(kubectl, service, fault)
                state["injection_command_time"] = time.time()
                Path(directory / "inject_time.txt").write_text(f"{state['injection_command_time']:.6f}\n", encoding="ascii")
            state["fault_effect"] = None
            fault_start = time.monotonic()
            remaining = 210
            first = True
            while remaining > 0:
                segment = min(30, remaining)
                state.setdefault("fault_workload", []).append(drive(segment, rng, journal, "fault"))
                remaining -= segment
                if first:
                    state["fault_effect"] = effect_check(fault, service, inject_epoch, base_duration, baseline_cpu, kubectl)
                    first = False
                    if not state["fault_effect"]["passed"]:
                        raise RuntimeError("Registered fault-effect check failed: " + json.dumps(state["fault_effect"]))
            state["fault_elapsed_s"] = time.monotonic() - fault_start
            state["fault_removal_time"] = time.time()
            if fault == "cpu":
                if cpu_proc.poll() is None:
                    cpu_proc.wait(timeout=5)
                state["cpu_injector_returncode"] = cpu_proc.returncode
                if cpu_proc.returncode != 124:
                    raise RuntimeError("Bounded CPU injector did not end at its 210 s timeout")
            else:
                state["qdisc_removal"] = remove_netem(service, kubectl)
                qdisc_applied = False
            state["recovery"] = []
            recovery_start = time.time()
            stable_windows = 0
            while time.time() - recovery_start < RECOVERY_MAX_S:
                drive(30, rng, journal, "recovery")
                now = time.time()
                passed, checks = recovery_ok(state["baseline_reference"], service, now - 30, now,
                                             state["baseline_target_span_duration_ms"])
                stable_windows = stable_windows + 1 if passed else 0
                state["recovery"].append({"seconds": round(now - recovery_start), "passed": passed,
                                           "stable_windows": stable_windows, "checks": checks})
                if now - recovery_start >= RECOVERY_MIN_S and stable_windows >= 1:
                    break
            state["recovery_seconds"] = round(time.time() - recovery_start)
            if state["recovery_seconds"] > RECOVERY_MAX_S or not state["recovery"][-1]["passed"]:
                raise RuntimeError("Adaptive recovery did not pass within 240 s")
        state["ended"] = time.time()
        state["telemetry"] = validate_outputs(directory, int(state["started"]), int(state["ended"]))
        state["resource_end"] = safety_gate()
        state["reset_clean"] = not qdisc_applied and (cpu_proc is None or cpu_proc.poll() is not None)
        if not state["reset_clean"]:
            raise RuntimeError("Fault cleanup failed")
        (directory / "pilot_result.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(json.dumps({"case": directory.name, "passed": True, "request_counts": state["normal"],
                          "effect": state["fault_effect"], "recovery_s": state["recovery_seconds"],
                          "telemetry": state["telemetry"]}), flush=True)
    except Exception as exc:
        if qdisc_applied:
            try:
                state["emergency_qdisc_removal"] = remove_netem(service, kubectl)
            except Exception as cleanup_exc:
                state["cleanup_error"] = str(cleanup_exc)
        if cpu_proc is not None and cpu_proc.poll() is None:
            cpu_proc.terminate()
            try:
                cpu_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                cpu_proc.kill()
        state["error"] = str(exc)
        state["ended"] = time.time()
        (directory / "pilot_result.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        raise
    finally:
        for proc in port_procs:
            proc.terminate()
        for proc in port_procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def main():
    if not (ROOT / "PILOT_PROTOCOL_FINAL_AMENDMENT.sha256").exists():
        raise RuntimeError("Missing pilot preregistration SHA-256")
    expected = (ROOT / "PILOT_PROTOCOL_FINAL_AMENDMENT.sha256").read_text(encoding="ascii").split()[0]
    actual = hashlib.sha256((ROOT / "PILOT_PROTOCOL_FINAL_AMENDMENT.md").read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError("Pilot preregistration hash mismatch")
    context = run(["kubectl", "config", "current-context"]).stdout.strip()
    if context != CLUSTER:
        raise RuntimeError(f"Refusing non-designated cluster: {context}")
    kubectl = ["kubectl", "--context", CLUSTER, "-n", NAMESPACE]
    output = ROOT / "pilot-final-20261212"
    output.mkdir(exist_ok=False)
    for idx, (fault, service, method) in enumerate(CASES, 1):
        safety_gate()
        run_episode(idx, fault, service, method, output, kubectl, random.Random(1305))
    print(json.dumps({"all_three_pilots_passed": True, "output": str(output)}))


if __name__ == "__main__":
    main()

