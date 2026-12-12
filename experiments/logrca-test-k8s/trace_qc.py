"""Fault-free registered Jaeger trace QC for the Hotel Reservation pilot."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


SERVICES = {"frontend", "search", "geo", "rate", "profile", "recommendation", "user", "reservation"}
FRONT = "http://127.0.0.1:18500"
JAEGER = "http://127.0.0.1:18686"
SEED = 1305


def get_json(url):
    with urlopen(url, timeout=15) as response:
        return json.load(response)


def make_request(rng, i):
    operation = rng.choices(("hotels", "recommendations", "user", "reservation"),
                            weights=(60, 20, 10, 10))[0]
    params = dict(inDate="2015-04-09", outDate="2015-04-10", lat="38.0235", lon="-122.095",
                  username=f"Pilot_{rng.randrange(10, 500)}", password="pilot" * 10)
    if operation == "recommendations":
        params["require"] = "dis"
    if operation == "reservation":
        params.update(hotelId=str(rng.randrange(1, 80)), number="1", customerName=f"TraceQC{i}")
    method = "POST" if operation in {"user", "reservation"} else "GET"
    url = FRONT + "/" + operation + "?" + urlencode(params)
    request = Request(url, data=b"" if method == "POST" else None, method=method)
    return operation, request


def send_one(item):
    operation, request = item
    try:
        with urlopen(request, timeout=5) as response:
            response.read()
            return operation, str(response.status)
    except HTTPError as error:
        return operation, str(error.code)
    except (TimeoutError, URLError, OSError) as error:
        return operation, "error:" + type(error).__name__


def load_edges(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return {(r["source_service"], r["target_service"]) for r in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--edges", type=Path, default=Path(__file__).with_name("hotel-documented-edges.csv"))
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--rps", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.seconds != 120 or args.rps != 20:
        raise SystemExit("This QC is preregistered for 120 seconds at 20 requests/second")

    edge_set = load_edges(args.edges)
    services_before = get_json(JAEGER + "/api/services").get("data", [])
    if not SERVICES.issubset(set(services_before)):
        raise SystemExit(f"Jaeger preflight missing services: {sorted(SERVICES - set(services_before))}")

    rng = random.Random(SEED)
    count = args.seconds * args.rps
    requests = [make_request(rng, i) for i in range(count)]
    start = time.time()
    futures = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, item in enumerate(requests):
            target = start + i / args.rps
            delay = target - time.time()
            if delay > 0:
                time.sleep(delay)
            futures.append(pool.submit(send_one, item))
        outcomes = [future.result() for future in as_completed(futures)]
    end = start + args.seconds
    actual_end = time.time()
    time.sleep(12)

    raw_services = get_json(JAEGER + "/api/services")
    (args.output / "services.json").write_text(json.dumps(raw_services, indent=2), encoding="utf-8")
    observed_service_names = set(raw_services.get("data", []))
    traces_by_id = {}
    raw_files = []
    start_us = int(start * 10**6)
    end_us = int(end * 10**6)
    cursor_us = start_us
    part = 0
    while cursor_us < end_us:
        upper_us = min(cursor_us + 60 * 10**6, end_us)
        query = urlencode(dict(service="frontend", start=cursor_us,
                               end=upper_us, limit=10000))
        payload = get_json(JAEGER + "/api/traces?" + query)
        name = f"raw_traces_{part:02d}.json"
        (args.output / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        raw_files.append(name)
        for trace in payload.get("data", []):
            traces_by_id[trace["traceID"]] = trace
        cursor_us = upper_us
        part += 1

    observed_edges = set()
    service_by_trace_span = {}
    spans = []
    for trace in traces_by_id.values():
        processes = trace.get("processes", {})
        for span in trace.get("spans", []):
            service_by_trace_span[(trace["traceID"], span["spanID"])] = \
                processes.get(span.get("processID"), {}).get("serviceName", "")
        for span in trace.get("spans", []):
            service = processes.get(span.get("processID"), {}).get("serviceName", "")
            ts_us = int(span.get("startTime", 0))
            if not (start * 1e6 <= ts_us < end * 1e6):
                continue
            parent_id = next((ref.get("spanID") for ref in span.get("references", [])
                              if ref.get("refType") == "CHILD_OF"), "")
            spans.append((trace["traceID"], span, service, parent_id))
    for trace_id, span, child_service, parent_id in spans:
        parent_service = service_by_trace_span.get((trace_id, parent_id), "")
        if parent_service and child_service and parent_service != child_service:
            observed_edges.add((parent_service, child_service))

    csv_path = args.output / "traces.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("traceID", "spanID", "parentSpanID", "serviceName", "operationName", "startTime", "duration"))
        for trace_id, span, service, parent_id in spans:
            writer.writerow((trace_id, span["spanID"], parent_id, service,
                             span.get("operationName", ""), span["startTime"], span.get("duration", "")))

    per_minute = []
    for minute_start in (start, start + 60):
        names = set()
        for _, span, service, _ in spans:
            ts = span["startTime"] / 1e6
            if minute_start <= ts < minute_start + 60:
                names.add(service)
        per_minute.append({"minute_start_epoch": int(minute_start), "services_with_spans": sorted(names),
                           "missing": sorted(SERVICES - names)})

    edges_rows = [{"source": a, "target": b, "observed_parent_child": (a, b) in observed_edges}
                  for a, b in sorted(edge_set)]
    request_counts = {}
    for operation, status in outcomes:
        key = f"{operation}/{status}"
        request_counts[key] = request_counts.get(key, 0) + 1
    csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    versions = Path(__file__).with_name("VERSIONS.lock").read_text(encoding="utf-8")
    jaeger_pin = next((line.split("=", 1)[1] for line in versions.splitlines()
                       if line.startswith("jaegertracing/all-in-one=")), "unknown")
    manifest = {
        "scope": "fault-free technical trace QC; no labels, model scoring, or injection",
        "seed": SEED, "requested_seconds": args.seconds, "target_rps": args.rps,
        "scheduled_requests": count, "capture_start_epoch": start, "capture_end_epoch": end,
        "actual_workload_end_epoch": actual_end, "exported_at_epoch": time.time(),
        "wait_after_capture_seconds": 12, "query_service": "frontend", "query_limit": 10000,
        "sample_ratio": 1.0, "jaeger_image_pin": jaeger_pin, "jaeger_max_traces": 20000,
        "jaeger_services": sorted(observed_service_names), "expected_services": sorted(SERVICES),
        "missing_services": sorted(SERVICES - observed_service_names),
        "request_outcomes": request_counts, "trace_count": len(traces_by_id), "span_rows": len(spans),
        "span_fields": ["traceID", "spanID", "parentSpanID", "serviceName", "operationName", "startTime", "duration"],
        "time_unit": "Jaeger epoch microseconds", "duration_unit": "microseconds",
        "null_parent_representation": "empty string", "csv_sha256": csv_hash,
        "raw_api_files": raw_files, "per_minute_service_coverage": per_minute,
        "documented_edges_file": args.edges.name,
        "documented_edges_sha256": hashlib.sha256(args.edges.read_bytes()).hexdigest(),
        "documented_edges_count": len(edge_set), "observed_edges": edges_rows,
        "edge_coverage": len(observed_edges & edge_set) / len(edge_set) if edge_set else 0.0,
    }
    (args.output / "meta.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    passed = (not manifest["missing_services"] and
              all(not row["missing"] for row in per_minute) and manifest["edge_coverage"] >= 0.8 and
              len(spans) > 0 and all(row[0] and row[1].get("spanID") and row[1].get("operationName")
                                     for row in spans))
    print(json.dumps({"passed": passed, "meta": manifest}, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
