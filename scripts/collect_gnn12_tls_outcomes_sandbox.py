"""Collect real local TLS and application health outcomes under a name mismatch."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import socket
import ssl
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec


class Endpoint(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except ConnectionResetError:
            # Transport-only observations close the connection before an HTTP request.
            pass

    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b"healthy")

    def log_message(self, *_args):
        return


def certificate(directory, hostname):
    cert, key = directory / "fixture.pem", directory / "fixture.key"
    private_key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, hostname)])
    now = datetime.now(timezone.utc)
    signed = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(private_key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(days=2))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(hostname)]), critical=False)
        .sign(private_key, hashes.SHA256())
    )
    cert.write_bytes(signed.public_bytes(serialization.Encoding.PEM))
    key.write_bytes(private_key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ))
    digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text())).hexdigest()
    return cert, key, digest


def transport_metrics(address, cert):
    context = ssl.create_default_context(cafile=str(cert))
    context.check_hostname = False
    started = time.time()
    watch = time.perf_counter()
    with socket.create_connection(address, timeout=5) as socket_raw:
        tcp_seconds = time.perf_counter() - watch
        watch = time.perf_counter()
        with context.wrap_socket(socket_raw, server_hostname="localhost") as peer:
            handshake_seconds = time.perf_counter() - watch
            peer_sha256 = hashlib.sha256(peer.getpeercert(binary_form=True)).hexdigest()
    verification = ssl.create_default_context(cafile=str(cert))
    verify_code = None
    try:
        with socket.create_connection(address, timeout=5) as socket_raw:
            with verification.wrap_socket(socket_raw, server_hostname="localhost"):
                pass
    except ssl.SSLCertVerificationError as error:
        verify_code = error.verify_code
    available = time.time()
    cutoff = time.time()
    while cutoff <= available:
        cutoff = time.time()
    return {
        "observed_at": started, "available_at": available, "cutoff": cutoff,
        "peer_sha256": peer_sha256,
        "hostname_verified": verify_code is None,
        "hostname_verify_code": verify_code,
        "feature_values": {"tcp_connect_seconds": tcp_seconds,
                           "tls_handshake_seconds": handshake_seconds},
    }


def probe(group, healthy, runtime=False):
    cert_hostname = "localhost" if healthy else "fixture.invalid"
    with tempfile.TemporaryDirectory(prefix="logrca-gnn12-tls-") as path:
        cert, key, fingerprint = certificate(Path(path), cert_hostname)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
            server.socket = context.wrap_socket(server.socket, server_side=True)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                connect_to = ("127.0.0.1", server.server_port)
                started_at = time.time()
                task_id = uuid4().hex
                app_id = f"{group}/application/health-fixture"
                task_entity = f"{group}/task/{task_id}"
                metric_rows = [
                    {**transport_metrics(connect_to, cert), "application_entity_id": app_id,
                     "task_entity_id": task_entity}
                    for _ in range(3)
                ] if runtime else []
                observed = time.time()
                with socket.create_connection(connect_to, timeout=5) as raw:
                    with tls_peer(raw) as peer:
                        peer_fingerprint = hashlib.sha256(peer.getpeercert(binary_form=True)).hexdigest()
                verification = ssl.create_default_context(cafile=str(cert))
                status, body, verify_code = None, None, None
                verification_started_at = time.time()
                if not runtime:
                    started_at = verification_started_at
                try:
                    with socket.create_connection(connect_to, timeout=5) as raw:
                        with verification.wrap_socket(raw, server_hostname="localhost") as connection:
                            connection.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                            response = http.client.HTTPResponse(connection)
                            response.begin()
                            status = response.status
                            body = response.read().decode()
                except ssl.SSLCertVerificationError as error:
                    verify_code = error.verify_code
                available = time.time()
                cutoff = time.time()
                while cutoff <= available:
                    cutoff = time.time()
                if fingerprint != peer_fingerprint or (
                    (status, body, verify_code) != ((200, "healthy", None) if healthy else (None, None, 62))
                ):
                    raise ValueError("Unexpected certificate or application probe outcome")
                row = {
                    "certificate_entity_id": f"{group}/certificate/{fingerprint}",
                    "configured_fingerprint": fingerprint, "observed_peer_fingerprint": peer_fingerprint,
                    "application_entity_id": app_id,
                    "task_entity_id": task_entity,
                    "task_operation": "fetch HTTPS application health",
                    "task_started_at": verification_started_at, "certificate_dns_name": cert_hostname,
                    "requested_dns_name": "localhost", "http_status": status, "response_body": body,
                    "tls_verify_code": verify_code, "observed_at": observed, "available_at": available,
                    "prediction_time": cutoff,
                }
                if runtime:
                    row.update(runtime_metrics=metric_rows, runtime_started_at=started_at,
                               verification_started_at=verification_started_at)
                return row
            finally:
                server.shutdown()
                worker.join(timeout=5)


def tls_peer(raw):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context.wrap_socket(raw, server_hostname="localhost")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", required=True, action="store_true")
    parser.add_argument("--runtime-metrics", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run = uuid4().hex[:8]
    hashes = {}
    for split, count in (("train", 3), ("validation", 2)):
        for index in range(count):
            group = f"gnn12-tls-{run}-{split}-{index}"
            row = {"group_id": group, "split": split, "normal": probe(group, True, args.runtime_metrics),
                   "fault": probe(group, False, args.runtime_metrics), "recovery": probe(group, True, args.runtime_metrics),
                   "review_status": "pending_independent_review"}
            path = args.output / f"{group}.json"
            data = (json.dumps(row, indent=2) + "\n").encode()
            path.write_bytes(data)
            hashes[path.name] = hashlib.sha256(data).hexdigest()
            print(f"Collected {group}", flush=True)
    (args.output / "manifest.json").write_text(json.dumps({
        "scenario_id": "tls-certificate-name-mismatch", "status": "pending_independent_review",
        "test_materialized": False, "training_authorized": False, "files": hashes,
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

