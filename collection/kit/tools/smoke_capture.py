"""Detached 60-second Hotel Compose smoke capture for DEV readiness."""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from collection.kit.adapters.compose_adapter import ComposeAdapter
from collection.kit.manifest_chain import atomic_write


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("LOGRCA_DEV_DIR", ROOT / "dev")) / "smoke-current"


def run(argv: list[str], *, check: bool = True) -> str:
    result = subprocess.run(argv, capture_output=True, text=True, check=False)
    if check and result.returncode:
        raise RuntimeError(f"command failed: {argv[0]} ({result.returncode})")
    return result.stdout


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    state_path = OUT / "state.json"
    atomic_write(state_path, b'{"status":"running"}\n')
    try:
        adapter = ComposeAdapter()
        if not adapter.ready(timeout_seconds=30):
            raise RuntimeError("service readiness failed")
        ps_raw = run([*adapter.compose, "ps", "--format", "json"])
        rows = [json.loads(line) for line in ps_raw.splitlines() if line.strip()]
        running = {r.get("Service"): r.get("State") for r in rows}
        if len(rows) != 26 or any(state != "running" for state in running.values()):
            raise RuntimeError(f"expected 26 running Compose services, observed {len(rows)}")

        start = time.time()
        load_id = adapter.start_load(rate_rps=20, duration_seconds=60)
        time.sleep(65)
        load_log = run(["docker", "logs", load_id], check=False)
        (OUT / "load.log").write_text(load_log, encoding="utf-8")
        collected = adapter.collect(OUT / "window", start, time.time())

        query = urlencode({"query": "container_cpu_usage_seconds_total"})
        with urlopen("http://127.0.0.1:9090/api/v1/query?" + query, timeout=20) as response:
            metrics = json.load(response)
        metric_labels = sorted({x.get("metric", {}).get(
            "container_label_com_docker_compose_service", "")
            for x in metrics.get("data", {}).get("result", [])} - {""})
        missing_metrics = sorted(set(running) - set(metric_labels))
        if missing_metrics:
            raise RuntimeError("missing cAdvisor metric labels for: " + ",".join(missing_metrics))

        traces = list(csv.DictReader(Path(collected["traces"]).open(encoding="utf-8-sig", newline="")))
        observed_services = sorted({x.get("serviceName", "") for x in traces if x.get("serviceName")})
        required = {x["trace_service"] for x in adapter.system["services"]}
        missing_spans = sorted(required - set(observed_services))
        span_by_id = {(x.get("traceID"), x.get("spanID")): x.get("serviceName", "") for x in traces}
        edges = sorted({(span_by_id.get((x.get("traceID"), x.get("parentSpanID")), ""),
                         x.get("serviceName", "")) for x in traces
                        if x.get("parentSpanID") and span_by_id.get(
                            (x.get("traceID"), x.get("parentSpanID")), "")})
        requests = re.search(r"([0-9]+) requests in", load_log)
        rps = re.search(r"Requests/sec:\s*([0-9.]+)", load_log)
        result = {"mode": "dev-smoke", "compose_running": len(rows),
                  "running_services": sorted(running), "metric_service_labels": metric_labels,
                  "missing_metric_services": missing_metrics,
                  "trace_services": observed_services, "required_trace_services": sorted(required),
                  "missing_required_trace_services": missing_spans, "observed_grpc_edges": edges,
                  "span_rows": len(traces), "requests": int(requests.group(1)) if requests else None,
                  "requests_per_second": float(rps.group(1)) if rps else None,
                  "collection": collected}
        (OUT / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
        if missing_spans:
            raise RuntimeError("missing Jaeger spans for configured services: " + ",".join(missing_spans))
        if not edges or not requests:
            raise RuntimeError("smoke did not establish trace edges and request load")
        import hashlib
        digest = hashlib.sha256((OUT / "result.json").read_bytes()).hexdigest()
        atomic_write(state_path, (json.dumps({"status": "done", "result_sha256": digest},
                                             sort_keys=True) + "\n").encode())
        print(json.dumps({"status": "done", "services": len(rows),
                          "metric_labels": len(metric_labels), "trace_services": len(observed_services),
                          "span_rows": len(traces), "edges": len(edges),
                          "requests": result["requests"], "rps": result["requests_per_second"]}), flush=True)
        return 0
    except Exception as exc:
        atomic_write(state_path, (json.dumps({"status": "fail-stop", "reason": type(exc).__name__},
                                             sort_keys=True) + "\n").encode())
        raise


if __name__ == "__main__":
    raise SystemExit(main())
