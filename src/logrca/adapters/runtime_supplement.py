"""Collect allowlisted local runtime measurements and pinned Compose declarations."""

import hashlib
import json
import secrets
import time
from collections import Counter, defaultdict
from pathlib import Path

import psutil
import yaml

from logrca.adapters.rcaeval_re2_traces import write_tables
from logrca.schema import SCHEMA_VERSION

REVISION = "10b10b78725e2a7634b425573b1ffc06ae0d3bd2"
REPOSITORY = "https://github.com/open-telemetry/opentelemetry-demo"


def token(scope, value):
    return hashlib.sha256(f"{scope}:{value}".encode()).hexdigest()


def collect(root: Path, output: Path):
    compose = root / "data/raw/otel-demo-declarations-v1/compose.yaml"
    content = compose.read_bytes()
    config = yaml.safe_load(content)
    digest = hashlib.sha256(content).hexdigest()
    scope = f"oteldemo:{REVISION}"
    tables = defaultdict(list)

    def origin(source, uri, revision, sha256, locator):
        return dict(
            source_id=source,
            source_uri=uri,
            source_revision=revision,
            artifact_sha256=sha256,
            locator=locator,
            source_record_id=locator,
        )

    def entity(key, kind, scope, representation, status, provenance, attrs=None):
        base = dict(
            schema_version=SCHEMA_VERSION,
            deployment_id=scope,
            collection_group_id=scope,
            provenance=provenance,
        )
        tables["entities"].append(
            dict(
                base,
                entity_id=key,
                representation=representation,
                identity_resolution_status=status,
                source_case_id=scope,
                attributes=attrs,
            )
        )
        tables["labels"].append(
            dict(
                base,
                label_id=key + ":label",
                target_type="entity_type",
                target_id=key,
                target_entity_id=key,
                value=kind,
                label_source="rule",
                verification_status="source_schema",
                evidence_ids=[provenance["locator"]],
            )
        )
        tables["splits"].append(dict(capture_id=key, group_id=scope, split="train"))

    def relation(src, dst, kind, uri, evidence):
        tables["relations"].append(
            dict(
                schema_version=SCHEMA_VERSION,
                deployment_id=scope,
                relation_id=f"{src}>{dst}",
                source_entity_id=src,
                target_entity_id=dst,
                relation_type=kind,
                evidence_ids=[evidence],
                provenance=uri,
            )
        )

    for name, service in config["services"].items():
        location = f"compose.yaml#/services/{name}"
        provenance = origin(
            "OpenTelemetry Demo",
            f"{REPOSITORY}/blob/{REVISION}/compose.yaml",
            REVISION,
            digest,
            location,
        )
        key = f"{scope}:service:{name}"
        entity(
            key,
            "Service",
            scope,
            "declarative_compose_service",
            "declarative_only",
            provenance,
            [
                ("dependency_count", str(len(service.get("depends_on", {})))),
                ("declared_mount_count", str(len(service.get("volumes", [])))),
            ],
        )
        if service.get("image") or service.get("build"):
            container = f"{scope}:container:{name}"
            entity(
                container,
                "Container",
                scope,
                "declarative_compose_container",
                "declarative_only",
                provenance,
            )
            relation(key, container, "declares", provenance, location)
        for dependency in service.get("depends_on", {}):
            if dependency not in config["services"]:
                raise ValueError(f"Compose dependency is unresolved: {dependency}")
            relation(
                key,
                f"{scope}:service:{dependency}",
                "declared_depends_on",
                provenance,
                f"{location}/depends_on/{dependency}",
            )

    windows_scope = f"local-windows:{secrets.token_hex(16)}"
    measurements = []
    definitions = {}
    for _ in range(2):
        stamp = int(time.time())
        for proc in psutil.process_iter(["pid", "create_time", "memory_info", "num_threads"]):
            info = proc.info
            if not info["create_time"] or not info["memory_info"] or not info["num_threads"]:
                continue
            key = token(windows_scope, f"pid:{info['pid']}:{info['create_time']}")
            definitions[key] = "Process"
            measurements.append(
                dict(
                    identity=key,
                    timestamp=stamp,
                    values={"rss_bytes": info["memory_info"].rss, "threads": info["num_threads"]},
                )
            )
        for name, counters in psutil.net_io_counters(pernic=True, nowrap=False).items():
            key = token(windows_scope, f"nic:{name}")
            definitions[key] = "NetworkInterface"
            measurements.append(
                dict(
                    identity=key,
                    timestamp=stamp,
                    values={
                        "rx_bytes": counters.bytes_recv,
                        "tx_bytes": counters.bytes_sent,
                        "rx_packets": counters.packets_recv,
                        "tx_packets": counters.packets_sent,
                    },
                )
            )
        if _ == 0:
            time.sleep(1.1)
    raw = json.dumps(measurements, separators=(",", ":")).encode()
    raw_sha = hashlib.sha256(raw).hexdigest()
    (output / "local-telemetry.json").write_bytes(raw)
    seen = set()
    for index, obs in enumerate(measurements):
        key = obs["identity"]
        provenance = origin(
            "Local Windows telemetry",
            "local://psutil",
            psutil.__version__,
            raw_sha,
            f"local-telemetry.json#/{index}",
        )
        if key not in seen:
            entity(
                key,
                definitions[key],
                windows_scope,
                "runtime_os_measurement",
                "resolved",
                provenance,
            )
            seen.add(key)
        tables["observations"].append(
            dict(
                schema_version=SCHEMA_VERSION,
                observation_id=f"{key}:{index}",
                entity_id=key,
                timestamp_unix_seconds=obs["timestamp"],
                signal_kind="metric",
                values=list(obs["values"].items()),
                observation_mask=[(k, "observed") for k in obs["values"]],
                deployment_id=windows_scope,
                collection_group_id=windows_scope,
                provenance=provenance,
            )
        )
    write_tables(output, tables)
    counts = dict(
        label_counts=dict(Counter(row["value"] for row in tables["labels"])),
        observations=len(measurements),
        independent_runtime_identities=len(seen),
        relations=dict(Counter(row["relation_type"] for row in tables["relations"])),
        license="Apache-2.0",
        compose_revision=REVISION,
        compose_sha256=digest,
        local_scope="one Windows environment and two samples; per-instance scoped pseudonyms",
    )
    (output / "supplement.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
