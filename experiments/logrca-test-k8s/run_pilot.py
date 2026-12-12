"""Run two technical episodes on the dedicated kind cluster; never open scoring labels."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import psutil


ROOT = Path(__file__).resolve().parent
CLUSTER = "kind-logrca-hotel-campaign"
NAMESPACE = "hotel-pilot"
BASELINE, FAULT, RECOVERY = 300, 240, 180
FRONT, PROM, JAEGER, LOKI = (f"http://127.0.0.1:{port}" for port in (18500, 19090, 18686, 13100))
CHANNELS = {
    "container_cpu_usage_seconds_total": "cpu_usage_seconds_total",
    "container_memory_working_set_bytes": "memory_working_set_bytes",
    "container_fs_reads_bytes_total": "disk_reads_bytes_total",
    "container_network_receive_bytes_total": "network_receive_bytes_total",
}


def api(host, route, query=None):
    url = host + route + ("?" + urlencode(query) if query else "")
    with urlopen(url, timeout=8) as stream:
        return json.load(stream)


def check_background():
    forbidden = ("run_prompt_p.py", "train_base_models.py", "run_rw_shared_encoder.py", "pytest")
    flags = []
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if process.pid == psutil.Process().pid or (process.info["name"] or "").lower() not in {"python.exe", "python", "pytest.exe"}:
                continue
            command = process.info["cmdline"] or []
            if any(word in part.lower() for word in forbidden for part in command):
                flags.append(process.pid)
        except psutil.Error:
            continue
    return {"utc_epoch": time.time(), "foreign_training_pids": flags,
            "host_cpu_percent": psutil.cpu_percent(), "available_ram_bytes": psutil.virtual_memory().available}


def workload(rng, iter_no):
    user_no = rng.randrange(10, 500)
    params = dict(inDate="2015-04-09", outDate="2015-04-10", lat="38.0235", lon="-122.095",
                  username=f"Cornell_{user_no}", password=str(user_no) * 10)
    op = rng.choices(("hotels", "recommendations", "user", "reservation"), weights=(60, 20, 10, 10))[0]
    # Use a bounded pool of synthetic reservation dates and customer names.
    if op == "reservation":
        params.update(hotelId=str(rng.randrange(1, 80)), number=1, customerName=f"Pilot{iter_no}")
    if op == "recommendations":
        params.update(require="dis")
    from urllib.request import Request
    request = Request(FRONT + "/" + op + "?" + urlencode(params),
                      data=b"" if op in {"user", "reservation"} else None)
    return op, request


def drive(seconds, rng, journal):
    started = time.monotonic()
    until = started + seconds
    next_check = 0
    change_rate = 0
    counts = {}
    while time.monotonic() < until:
        now = time.monotonic()
        if now >= next_check:
            sample = check_background()
            journal.write(json.dumps(sample) + "\n")
            journal.flush()
            if sample["foreign_training_pids"]:
                raise RuntimeError("Training process found during pilot")
            next_check = now + 15
        if now >= change_rate:
            rate = rng.randint(10, 30)
            change_rate = now + 45
        op, req = workload(rng, int(now * 1000))
        try:
            with urlopen(req, timeout=.8) as reply:
                reply.read()
                status = reply.status
        except (TimeoutError, socket.timeout):
            status = "timeout"
        except URLError as error:
            status = getattr(error, "code", "timeout")
        key = f"{op}/{status}"
        counts[key] = counts.get(key, 0) + 1
        time.sleep(max(0, min(until, now + 1 / rate) - time.monotonic()))
    return counts


def dump_metrics(directory, start, end):
    table = {}
    for metric, alias in CHANNELS.items():
        query = f'sum by(pod) ({metric}{{namespace="{NAMESPACE}",pod!=""}})'
        results = api(PROM, "/api/v1/query_range",
                      dict(query=query, start=start, end=end, step=10))["data"]["result"]
        for row in results:
            pod = row["metric"]["pod"]
            name = pod.rsplit("-", 2)[0]
            for stamp, value in row["values"]:
                table.setdefault(stamp, {})[f"{name}_{alias}"] = value
    columns = sorted({key for row in table.values() for key in row})
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, ["time", *columns])
        writer.writeheader()
        for stamp, row in sorted(table.items()):
            writer.writerow(dict(time=stamp, **row))
    return len(table), len(columns)


def dump_traces(directory, start, end):
    traces = {}
    for bin_start in range(int(start), int(end) + 1, 60):
        batch = api(JAEGER, "/api/traces",
                    dict(service="frontend", start=bin_start * 10**6,
                         end=min(bin_start + 60, end) * 10**6, limit=3000))["data"]
        for trace in batch:
            traces[trace["traceID"]] = trace
    count = 0
    with (directory / "traces.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("traceID", "spanID", "parentSpanID", "serviceName", "methodName", "startTime", "duration"))
        for trace in traces.values():
            services = trace["processes"]
            for span in trace["spans"]:
                if not start * 10**6 <= span["startTime"] <= end * 10**6:
                    continue
                parent = next((r["spanID"] for r in span["references"] if r["refType"] == "CHILD_OF"), "")
                writer.writerow((trace["traceID"], span["spanID"], parent, services[span["processID"]]["serviceName"],
                                 span["operationName"], span["startTime"], span["duration"]))
                count += 1
    return len(traces), count


def dump_logs(directory, start, end, kubectl):
    """Page Loki forward by service and compare each result with kubectl logs."""
    pods = json.loads(subprocess.check_output(
        [*kubectl, "get", "pods", "-l", "io.kompose.service", "-o", "json"], text=True))["items"]
    pod_services = {pod["metadata"]["name"]: pod["metadata"].get("labels", {}).get("io.kompose.service", "")
                    for pod in pods}
    active_pods = set(pod_services)
    services = sorted({service for service in pod_services.values() if service})
    start_ns, end_ns = int(start * 1e9), int(end * 1e9)
    rows = []
    for service in services:
        cursor = start_ns
        while cursor <= end_ns:
            payload = api(LOKI, "/loki/api/v1/query_range", dict(
                query=f'{{namespace="{NAMESPACE}",service="{service}"}}',
                start=str(cursor), end=str(end_ns), direction="forward", limit=10000))
            values = sorted((int(ts), line) for stream in payload.get("data", {}).get("result", [])
                            for ts, line in stream.get("values", []))
            if not values:
                break
            for ts, line in values:
                event = json.loads(line)
                if not {"service", "pod", "message"}.issubset(event):
                    raise RuntimeError(f"Vector JSON missing required fields for {service}")
                if event["pod"] not in active_pods:
                    continue
                timestamp = datetime.fromtimestamp(int(ts) / 1e9, timezone.utc).isoformat(
                    timespec="microseconds").replace("+00:00", "Z")
                rows.append((timestamp, event["service"], event["pod"], event["message"]))
            last_ns = values[-1][0]
            if last_ns >= end_ns:
                break
            cursor = last_ns + 1
        # A forward query that ends before the next page is exhausted only when it returns no values.
    rows.sort(key=lambda row: (row[0], row[1], row[2]))
    with (directory / "logs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp", "service", "pod", "message"))
        writer.writerows(rows)
    counts = {service: sum(row[1] == service for row in rows) for service in services}

    start_rfc3339 = datetime.fromtimestamp(start, timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    reference = {service: 0 for service in services}
    for pod, service in pod_services.items():
        if not service:
            continue
        output = subprocess.check_output([*kubectl, "logs", pod, "--all-containers=true",
                                          "--timestamps=true", f"--since-time={start_rfc3339}"],
                                         text=True, errors="replace", stderr=subprocess.STDOUT)
        for line in output.splitlines():
            if " " not in line:
                continue
            stamp = line.split(" ", 1)[0]
            try:
                moment = datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
            except ValueError:
                continue
            if start <= moment <= end:
                reference[service] += 1
    comparison = {}
    for service in services:
        exported, expected = counts.get(service, 0), reference.get(service, 0)
        difference = abs(exported - expected) / max(1, expected)
        comparison[service] = {"loki_rows": exported, "kubectl_rows": expected,
                               "relative_difference": difference, "within_1_percent": difference <= 0.01}
    meta = {"log_lines_by_service": counts, "kubectl_comparison_by_service": comparison,
            "all_services_within_1_percent": all(item["within_1_percent"] for item in comparison.values())}
    (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not meta["all_services_within_1_percent"]:
        raise RuntimeError("Loki logs.csv differs from kubectl logs by more than 1% for at least one service")
    return len(rows), counts, meta


def live_ports(kubectl):
    ports = []
    for resource, mapping in (("service/frontend", "18500:5000"),
                              ("deployment/pilot-prometheus", "19090:9090"),
                              ("service/jaeger", "18686:16686"),
                              ("service/loki", "13100:3100")):
        ports.append(subprocess.Popen([*kubectl, "port-forward", resource, mapping],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    return ports


def run_case(kubectl, directory, service, seed):
    directory.mkdir(parents=True)
    rng = random.Random(seed)
    started = int(time.time())
    with (directory / "isolation.jsonl").open("w", encoding="utf-8") as journal:
        baseline = drive(BASELINE, rng, journal)
        stamp = int(time.time())
        # Fixed-duration CPU burner in the target container for the technical pilot.
        cpu = subprocess.Popen([*kubectl, "exec", f"deployment/{service}", "--",
                                "timeout", str(FAULT), "sh", "-c", "while :; do :; done"],
                               stdout=subprocess.DEVNULL)
        time.sleep(3)
        if cpu.poll() is not None:
            raise RuntimeError(f"CPU process did not remain active on {service}")
        fault = drive(FAULT - 3, rng, journal)
        if cpu.wait(timeout=20) != 124:
            raise RuntimeError("CPU fault did not reach the configured timeout")
        recovery = drive(RECOVERY, rng, journal)
    ended = int(time.time())
    (directory / "inject_time.txt").write_text(f"{stamp}\n", encoding="ascii")
    samples, columns = dump_metrics(directory, started, ended)
    traces, spans = dump_traces(directory, started, ended)
    log_lines, log_counts, log_meta = dump_logs(directory, started, ended, kubectl)
    report = dict(role="pilot", service=service, duration_s=ended - started, metric_rows=samples,
                  metric_columns=columns, traces=traces, spans=spans, log_rows=log_lines,
                  log_lines_by_service=log_counts, baseline=baseline, fault=fault, recovery=recovery)
    (directory / "pilot_result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not samples or not spans:
        raise RuntimeError("Pilot export lacks metrics or spans")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kubeconfig", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in ("PREREG", "PILOT_PROTOCOL", "PILOT_PROTOCOL_AMEND1"):
        p = ROOT / f"{name}.md"
        expected = p.with_suffix(".sha256").read_text(encoding="ascii").split()[0]
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unverified {name}")
    command = ["kubectl", "--kubeconfig", str(args.kubeconfig)]
    if subprocess.check_output([*command, "config", "current-context"], text=True).strip() != CLUSTER:
        raise RuntimeError("Refusing to run outside the designated pilot cluster")
    kubectl = [*command, "-n", NAMESPACE]
    subprocess.run([*kubectl, "wait", "--for=condition=Available", "deployment", "--all", "--timeout=180s"], check=True)
    ports = live_ports(kubectl)
    try:
        for _ in range(30):
            try:
                target = api(PROM, "/api/v1/targets")["data"]["activeTargets"]
                api(JAEGER, "/api/services")
                if any(row["health"] == "up" for row in target):
                    break
            except (URLError, OSError):
                pass
            time.sleep(2)
        else:
            sys.exit("Telemetry preflight failed; no pilot episodes started")
        for index, service in enumerate(("geo", "search"), 1):
            run_case(kubectl, args.output / f"pilot-{index:02}", service, 2026 + index)
    finally:
        for p in ports:
            p.terminate()
        for p in ports:
            p.wait(timeout=10)


if __name__ == "__main__":
    main()
