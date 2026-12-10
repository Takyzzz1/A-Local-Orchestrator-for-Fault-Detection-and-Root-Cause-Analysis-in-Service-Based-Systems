"""Capture an exact Route forwarding failure on disposable loopback endpoints."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from uuid import uuid4


@contextmanager
def serve(handler):
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join(timeout=5)


def request(port, path):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, hashlib.sha256(response.read()).hexdigest()
    finally:
        connection.close()


def collect(group, split, runtime=False):
    route_id = f"{group}/route/inventory"
    app_id = f"{group}/application/inventory"
    received = []
    target = {"path": "/internal/stock"}

    class Backend(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append(self.path)
            self.send_response(200 if self.path == "/internal/stock" else 404)
            self.end_headers()
            self.wfile.write(b"verified inventory" if self.path == "/internal/stock" else b"missing route")

        def log_message(self, *_args):
            return

    with serve(Backend) as backend_port:
        class Proxy(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/shop/stock":
                    self.send_error(404)
                    return
                backend = http.client.HTTPConnection("127.0.0.1", backend_port, timeout=5)
                try:
                    backend.request("GET", target["path"])
                    result = backend.getresponse()
                    body = result.read()
                    self.send_response(result.status)
                    self.end_headers()
                    self.wfile.write(body)
                finally:
                    backend.close()

            def log_message(self, *_args):
                return

        with serve(Proxy) as proxy_port:
            def observation():
                metric_rows = []
                if runtime:
                    for _ in range(3):
                        start = time.time()
                        clock = time.perf_counter()
                        probe_status, _ = request(proxy_port, "/shop/stock")
                        duration = time.perf_counter() - clock
                        available = time.time()
                        cutoff = time.time()
                        while cutoff <= available:
                            cutoff = time.time()
                        metric_rows.append({
                            "observed_at": start, "available_at": available, "cutoff": cutoff,
                            "route_id": route_id, "application_id": app_id,
                            "observed_http_status": probe_status,
                            "observed_backend_path": received[-1],
                            "feature_values": {"routed_response_seconds": duration},
                        })
                observed = time.time()
                direct, _ = request(backend_port, "/internal/stock")
                status, digest = request(proxy_port, "/shop/stock")
                available = time.time()
                cutoff = time.time()
                while cutoff <= available:
                    cutoff = time.time()
                row = {
                    "route_id": route_id, "application_id": app_id, "destination_path": target["path"],
                    "backend_received_path": received[-1], "direct_backend_status": direct,
                    "proxied_status": status, "response_sha256": digest,
                    "observed_at": observed, "available_at": available, "prediction_time": cutoff,
                }
                if runtime:
                    row["runtime_metrics"] = metric_rows
                return row

            normal = observation()
            injection_time = time.time()
            target["path"] = "/internal/missing"
            fault = observation()
            restore_time = time.time()
            target["path"] = "/internal/stock"
            recovery = observation()
    return {
        "group_id": group, "split": split, "normal": normal, "fault": fault, "recovery": recovery,
        "injection_time": injection_time, "restore_time": restore_time,
        "review_status": "pending_independent_review",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", required=True, action="store_true")
    parser.add_argument("--runtime-metrics", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run = uuid4().hex[:8]
    hashes = {}
    for split, count in (("train", 3), ("validation", 2)):
        for index in range(count):
            group = f"gnn12-route-{run}-{split}-{index}"
            row = collect(group, split, args.runtime_metrics)
            path = args.output / f"{group}.json"
            blob = (json.dumps(row, indent=2) + "\n").encode()
            path.write_bytes(blob)
            hashes[path.name] = hashlib.sha256(blob).hexdigest()
            print(f"Collected {group}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "scenario_id": "loopback-route-target-path-mismatch", "status": "pending_independent_review",
        "test_materialized": False, "training_authorized": False, "files": hashes,
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
