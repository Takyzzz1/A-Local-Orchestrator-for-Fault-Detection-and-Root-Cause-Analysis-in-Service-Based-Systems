from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from logrca.preprocessing.dkg_runtime import DkgEvidenceGraph


MAX_REQUEST_BYTES = 128 * 1024


def create_server(graph: DkgEvidenceGraph, port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _write_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any] | None:
            if self.headers.get_content_type() != "application/json":
                self._write_json(415, {"error": "content_type_must_be_application_json"})
                return None
            length_value = self.headers.get("Content-Length")
            if length_value is None:
                self._write_json(411, {"error": "content_length_required"})
                return None
            try:
                length = int(length_value)
            except ValueError:
                self._write_json(400, {"error": "invalid_content_length"})
                return None
            if length <= 0 or length > MAX_REQUEST_BYTES:
                self._write_json(413, {"error": "request_body_size_out_of_range"})
                return None
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._write_json(400, {"error": "invalid_json_body"})
                return None
            if not isinstance(payload, dict):
                self._write_json(400, {"error": "json_body_must_be_an_object"})
                return None
            return payload

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path == "/health":
                self._write_json(
                    200,
                    {
                        "status": "ok",
                        "mode": "local_evidence_replay",
                        "live_telemetry": False,
                        "persistent": False,
                        "allowed_splits": [
                            "train",
                            "validation",
                            "development_only",
                        ],
                        "non_trainable_splits": ["development_only"],
                    },
                )
                return
            if parsed.path != "/snapshot":
                self._write_json(404, {"error": "route_not_found"})
                return
            try:
                query = parse_qs(parsed.query, strict_parsing=True)
            except ValueError:
                self._write_json(400, {"error": "invalid_query"})
                return
            required = {"split", "group_id", "as_of"}
            if set(query) != required or any(len(values) != 1 for values in query.values()):
                self._write_json(400, {"error": "split_group_id_and_as_of_required_once"})
                return
            try:
                result = graph.snapshot(
                    split=query["split"][0],
                    group_id=query["group_id"][0],
                    as_of=float(query["as_of"][0]),
                )
            except ValueError as error:
                self._write_json(422, {"error": str(error)})
                return
            self._write_json(200, result)

        def do_POST(self) -> None:
            route = urlsplit(self.path).path
            if route not in {"/nodes", "/edges"}:
                self._write_json(404, {"error": "route_not_found"})
                return
            payload = self._read_json()
            if payload is None:
                return
            try:
                if route == "/nodes":
                    if set(payload) != {"split", "node"} or not isinstance(
                        payload["node"], dict
                    ):
                        self._write_json(400, {"error": "split_and_node_required"})
                        return
                    created = graph.register_node(payload["node"], payload["split"])
                else:
                    created = graph.ingest_edge(payload)
            except (FileNotFoundError, ValueError) as error:
                self._write_json(422, {"error": str(error)})
                return
            self._write_json(201 if created else 200, {"accepted": created})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve a loopback-only, in-memory DKG evidence replay API."
    )
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    graph = DkgEvidenceGraph(args.evidence_root)
    server = create_server(graph, args.port)
    print(f"Serving local DKG replay at http://127.0.0.1:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
