"""Local LogRCA v3 UI and frozen A4 incident replay endpoints."""

from __future__ import annotations

import hashlib
import csv
import io
import json
import re
import uuid
from functools import lru_cache
from pathlib import Path
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from logrca.a4_inference import predict_a4_incident
from logrca.app_wiring import a4_checkpoint_manifest, checkpoint_runtime_gate

ROOT = Path(__file__).resolve().parents[2]
V3_UI = ROOT / "web/logrca-v3"
FIXTURE = ROOT / "data/app-fixtures/a4_incidents.jsonl"
FIXTURE_MANIFEST = ROOT / "data/app-fixtures/manifest.json"
router = APIRouter()
MAX_INGEST_BYTES = 4 * 1024 * 1024
MAX_SESSION_COUNT = 32
MAX_SESSION_BYTES = 32 * 1024 * 1024
_INCIDENTS: dict[str, dict] = {}
_RAW_TRACES: dict[str, list[dict]] = {}


def _store_incident(incident: dict) -> None:
    if incident["incident_id"] not in _INCIDENTS and len(_INCIDENTS) >= MAX_SESSION_COUNT:
        raise HTTPException(
            status_code=429, detail="in-memory incident limit reached; reset an incident first"
        )
    current_bytes = sum(
        sum(len(str(event.get("text", "")).encode("utf-8")) for event in row.get("events", []))
        for row in _INCIDENTS.values()
    )
    added_bytes = sum(
        len(str(event.get("text", "")).encode("utf-8")) for event in incident.get("events", [])
    )
    if current_bytes + added_bytes > MAX_SESSION_BYTES:
        raise HTTPException(
            status_code=413,
            detail="in-memory incident store exceeds 32 MiB; reset an incident first",
        )
    _INCIDENTS[incident["incident_id"]] = incident


@lru_cache(maxsize=1)
def _fixtures() -> tuple[dict, ...]:
    try:
        manifest = json.loads(FIXTURE_MANIFEST.read_text(encoding="utf-8"))
        raw = FIXTURE.read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest.get("fixture_sha256"):
            raise ValueError("fixture SHA-256 mismatch")
        records = tuple(
            json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()
        )
        if any(row.get("input_contains_ground_truth_labels") for row in records):
            raise ValueError("fixture input contains ground truth")
        return records
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=503, detail=f"missing_telemetry: fixture unavailable ({exc})"
        ) from exc


def _fixture_incident(record: dict) -> dict:
    """Convert a frozen A4 input into the app's incident/DKG contract."""
    source = record["incident"]
    nodes = list(source["candidates"]) + list(source["downstream"])
    nodes += sorted(
        {value for edge in source["dependency_edges"] for value in (edge["source"], edge["target"])}
        - set(nodes)
    )
    phases = []
    if source["cohort"] == "v4":
        phases = [source["baseline"][-1], source["symptoms"][0]]
    else:
        phases = [source["observed_baseline"], source["observed_symptoms"]]
    phases = [phase.get("nodes", phase) if isinstance(phase, dict) else {} for phase in phases]
    events = []
    for phase, label in zip(phases, ("baseline", "symptoms")):
        for node, value in sorted(phase.items()):
            evidence_id = f"ev:a4:{source['incident_id']}:probe:{label}:{node}"
            events.append(
                {
                    "id": evidence_id,
                    "ts": None,
                    "service": node,
                    "level": "ERROR" if value else "INFO",
                    "type": "metric",
                    "text": f"A4 probe {label}: {value}",
                    "raw_ref": {
                        "source": "verified fixture probe window",
                        "phase": label,
                        "event_id": evidence_id,
                    },
                }
            )
    entities = [
        {
            "id": node,
            "kind": "service",
            "name": node,
            "role": "candidate"
            if node in source["candidates"]
            else "downstream"
            if node in source["downstream"]
            else "relay",
        }
        for node in nodes
    ]
    edges = [
        {
            "id": f"edge-{i}",
            "src": edge["source"],
            "dst": edge["target"],
            "rel": "depends_on",
            "weight": 1.0,
            "evidence": [
                {
                    "event_id": f"ev:a4:{source['incident_id']}:edge:{i}",
                    "raw_ref": {"source": "verified dependency topology", "edge_index": i},
                }
            ],
            "provenance": "observed",
        }
        for i, edge in enumerate(source["dependency_edges"])
    ]
    evidence_by_node = {node: [] for node in nodes}
    for event in events:
        if event["service"] in evidence_by_node:
            evidence_by_node[event["service"]].append(
                {"event_id": event["id"], "raw_ref": event["raw_ref"]}
            )
    for edge in edges:
        edge["evidence"] = [
            {"event_id": event["id"], "raw_ref": event["raw_ref"]}
            for event in events
            if event["service"] in {edge["src"], edge["dst"]}
        ]
    return {
        "incident_id": source["incident_id"],
        "source": "fixture",
        "tier": "derived-from-verified",
        "data_tier": record["data_tier"],
        "prediction_scope": record["prediction_scope"],
        "cohort": source["cohort"],
        "family": record["family"],
        "events": events,
        "entities": entities,
        "warnings": [],
        "dkg": {
            "nodes": [
                {
                    "id": node,
                    "name": node,
                    "role": next(entity["role"] for entity in entities if entity["id"] == node),
                    "type": "service",
                    "gnn0_type": None,
                    "gnn0_conf": None,
                    "fault_score": None,
                    "root_score": None,
                    "impact_score": None,
                    "evidence": evidence_by_node[node],
                }
                for node in nodes
            ],
            "edges": edges,
            "timeline": [
                {"ts": e["ts"], "event_id": e["id"], "node": e["service"]} for e in events
            ],
        },
        "a4_input": source,
        "recorded_prediction": record.get("prediction"),
        "provenance": {
            "label_source": "derived-from-verified",
            "incident_id": source["incident_id"],
        },
    }


_LOG_RE = re.compile(
    r"^(?:(?P<ts>\d{4}-\d\d-\d\d[T ][^ ]+|\d{4}/\d\d/\d\d[ T][^ ]+)\s+)?(?P<level>TRACE|DEBUG|INFO|WARN(?:ING)?|ERROR|FATAL|CRITICAL)\b\s*(?P<rest>.*)$",
    re.I,
)
_SERVICE_RE = re.compile(r"(?:service|app|svc)[=: ]+([\w./-]+)", re.I)


def _event_from_object(obj: dict, line_no: int, filename: str) -> dict:
    ts = obj.get(
        "timestamp",
        obj.get("time", obj.get("ts", obj.get("startTimeUnixNano", obj.get("startTime")))),
    )
    service = obj.get("service", obj.get("serviceName"))
    attrs = _attribute_map(obj.get("attributes", {}))
    if attrs:
        service = attrs.get("service.name") or service or attrs.get("service")
    resource = obj.get("resource", {})
    if isinstance(resource, dict):
        rattrs = _attribute_map(resource.get("attributes", {}))
        service = rattrs.get("service.name") or service
    severity = obj.get("severityText", obj.get("level", obj.get("severity", "INFO")))
    status_obj = obj.get("status", {})
    start_time = obj.get("startTimeUnixNano", obj.get("startTime", obj.get("start_time", ts)))
    end_time = obj.get("endTimeUnixNano", obj.get("endTime", obj.get("end_time")))
    duration_ns = obj.get("durationNano", obj.get("duration_ns"))
    if duration_ns is None and str(start_time).isdigit() and str(end_time).isdigit():
        duration_ns = max(0, int(end_time) - int(start_time))
    body = obj.get("body", obj.get("message", obj.get("text", obj.get("name", "structured event"))))
    if isinstance(body, dict):
        body = next(iter(body.values()), body)
    if isinstance(ts, str) and ts.isdigit():
        ts = _otel_time(ts)
    kind = (
        "span"
        if any(k in obj for k in ("traceId", "trace_id", "spanId", "span_id"))
        else (
            "metric"
            if "value" in obj and any(k in obj for k in ("metric", "metric_name", "measurement"))
            else "log"
        )
    )
    service = service or (obj.get("name") if kind != "span" else None)
    return {
        "id": str(obj.get("id") or f"evt-{line_no}"),
        "ts": ts,
        "service": str(service or "unknown"),
        "level": str(severity).upper(),
        "type": kind,
        "text": str(body),
        "attributes": attrs,
        "trace_id": obj.get("traceId", obj.get("trace_id")),
        "span_id": obj.get("spanId", obj.get("span_id")),
        "parent_span_id": obj.get("parentSpanId", obj.get("parent_span_id")),
        "start_time": start_time,
        "end_time": end_time,
        "duration_ns": duration_ns,
        "status_code": status_obj.get("code") if isinstance(status_obj, dict) else None,
        "_raw_original": obj.get("_raw_original", obj),
        "raw_ref": {"file": filename, "line": line_no},
    }


def _attribute_map(value: object) -> dict:
    if isinstance(value, dict):
        return {
            str(k): (next(iter(v.values())) if isinstance(v, dict) and v else v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        out = {}
        for row in value:
            if isinstance(row, dict) and "key" in row:
                item = row.get("value")
                if isinstance(item, dict) and item:
                    item = next(iter(item.values()))
                out[str(row["key"])] = item
        return out
    return {}


def _otel_time(value: str) -> str:
    try:
        return datetime.fromtimestamp(int(value) / 1_000_000_000, tz=timezone.utc).isoformat()
    except (ValueError, OSError, OverflowError):
        return value


def _otel_events(document: dict, filename: str) -> list[dict]:
    rows = []
    for resource_key, scope_key, item_key, kind in (
        ("resourceSpans", "scopeSpans", "spans", "span"),
        ("resourceLogs", "scopeLogs", "logRecords", "log"),
    ):
        for resource_index, resource_group in enumerate(document.get(resource_key, []) or []):
            if not isinstance(resource_group, dict):
                continue
            attrs = _attribute_map((resource_group.get("resource") or {}).get("attributes", {}))
            for scope in resource_group.get(scope_key, []) or []:
                if not isinstance(scope, dict):
                    continue
                for item in scope.get(item_key, []) or []:
                    if not isinstance(item, dict):
                        continue
                    row = dict(item)
                    row["_raw_original"] = item
                    row["attributes"] = _attribute_map(row.get("attributes", {}))
                    row["resource"] = {"attributes": attrs}
                    row["type"] = kind
                    rows.append(_event_from_object(row, len(rows) + 1, filename))
    for resource_index, resource_group in enumerate(document.get("resourceMetrics", []) or []):
        if not isinstance(resource_group, dict):
            continue
        attrs = _attribute_map((resource_group.get("resource") or {}).get("attributes", {}))
        service = attrs.get("service.name", "unknown")
        for scope in resource_group.get("scopeMetrics", []) or []:
            if not isinstance(scope, dict):
                continue
            for metric in scope.get("metrics", []) or []:
                if not isinstance(metric, dict):
                    continue
                name = metric.get("name", "metric")
                data = metric.get("gauge", metric.get("sum", metric.get("histogram", {})))
                for point in data.get("dataPoints", []) if isinstance(data, dict) else []:
                    if not isinstance(point, dict):
                        continue
                    ts = point.get("timeUnixNano") or point.get("startTimeUnixNano")
                    attrs_point = _attribute_map(point.get("attributes", {}))
                    val = point.get("asDouble", point.get("asInt", point.get("value")))
                    rows.append(
                        {
                            "id": f"metric-{len(rows) + 1}",
                            "ts": _otel_time(str(ts)) if ts else None,
                            "service": attrs_point.get("service.name", service),
                            "level": "INFO",
                            "type": "metric",
                            "text": f"{name}={val}",
                            "raw_ref": {"file": filename, "line": len(rows) + 1},
                        }
                    )
    return rows


def _parse_content(content: str, filename: str) -> tuple[list[dict], list[dict]]:
    events, rejected = [], []
    lines = content.splitlines()
    if filename.lower().endswith(".csv"):
        try:
            for index, row in enumerate(csv.DictReader(io.StringIO(content)), 2):
                if not row:
                    continue
                obj = dict(row)
                if "value" in obj:
                    obj.setdefault("metric", obj.get("metric_name", "metric"))
                events.append(_event_from_object(obj, index, filename))
            return events, rejected
        except (csv.Error, UnicodeError) as exc:
            return [], [{"line": 1, "reason": f"CSV parse error: {exc}"}]
    stripped = content.lstrip()
    if stripped.startswith("{"):
        try:
            value = json.loads(content)
            if isinstance(value, list):
                return [
                    _event_from_object(row, index, filename)
                    for index, row in enumerate(value, 1)
                    if isinstance(row, dict)
                ], rejected
            otel = _otel_events(value, filename)
            if otel:
                return otel, rejected
            if isinstance(value, dict) and isinstance(value.get("spans"), list):
                for index, span in enumerate(value["spans"], 1):
                    events.append(
                        _event_from_object(span if isinstance(span, dict) else {}, index, filename)
                    )
                return events, rejected
            if isinstance(value, dict) and isinstance(value.get("events"), list):
                for index, event in enumerate(value["events"], 1):
                    events.append(
                        _event_from_object(
                            event if isinstance(event, dict) else {}, index, filename
                        )
                    )
                return events, rejected
            if isinstance(value, dict):
                return [_event_from_object(value, 1, filename)], rejected
        except json.JSONDecodeError:
            pass
    for line_no, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    event = _event_from_object(obj, line_no, filename)
                    event["_raw_original"] = {"raw_line": raw, "parsed": obj}
                    events.append(event)
                    continue
                rejected.append({"line": line_no, "reason": "JSON value is not an object"})
                continue
            except json.JSONDecodeError:
                pass  # Keep malformed JSON as an untrusted plain-text log row.
        match = _LOG_RE.match(line)
        level = match.group("level").upper() if match else "UNKNOWN"
        timestamp = match.group("ts") if match else None
        rest = match.group("rest") if match else line
        service_match = _SERVICE_RE.search(line)
        service = service_match.group(1) if service_match else "unknown"
        events.append(
            {
                "id": f"evt-{line_no}",
                "ts": timestamp,
                "service": service,
                "level": level,
                "type": "log",
                "text": line,
                "raw_ref": {"file": filename, "line": line_no},
            }
        )
    return events, rejected


def _summarize_events(events: list[dict], rejected: list[dict]) -> dict:
    services = sorted({row["service"] for row in events if row.get("service") != "unknown"})
    times = sorted(str(row["ts"]) for row in events if row.get("ts"))
    types = {row.get("type") for row in events}
    warnings = []
    if not any(kind == "span" for kind in types):
        warnings.append("missing_telemetry: no spans detected")
    if not any(kind == "metric" for kind in types):
        warnings.append("missing_telemetry: no metrics detected")
    if any(row.get("service") == "unknown" for row in events):
        warnings.append("missing_telemetry: service identity unknown for some events")
    if any(row.get("instruction_like_data") for row in events):
        warnings.append(
            "untrusted_data: instruction-like text is retained as event content and never sent as a command"
        )
    return {
        "event_count": len(events),
        "service_count": len(services),
        "services": services,
        "time_range": [times[0], times[-1]] if times else None,
        "dropped_count": len(rejected),
        "rejected": rejected,
        "warnings": warnings,
    }


def _sse(name: str, payload: dict) -> str:
    return (
        f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"
    )


@router.get("/", include_in_schema=False)
def local_index():
    return FileResponse(V3_UI / "index.html", headers={"Cache-Control": "no-store"})


@router.get("/api/runtime")
def runtime():
    return {
        "checkpoints": a4_checkpoint_manifest(),
        "gate": {task: checkpoint_runtime_gate(None, task) for task in ("fault", "root", "impact")},
        "advisor": "playbook only; not validated by outcomes; human confirmation required",
        "gnn3": "NOT RUN",
        "gnn0_corpus_b": "NOT RUN",
        "network": "local only",
    }


@router.get("/api/replay/summary")
def replay_summary():
    try:
        records = _fixtures()
        manifest = json.loads(FIXTURE_MANIFEST.read_text(encoding="utf-8"))
        return {
            "source": "A4 shared inference adapter; sanitized incident inputs",
            "status": "ok",
            "counts": manifest["counts"],
            "incidents": len(records),
            "tiers": {"v4": {"difficulty": "simpler tier"}, "v5": {"difficulty": "harder tier"}},
            "unopened_holdout_included": manifest.get("unopened_holdout_included", False),
        }
    except HTTPException as exc:
        return {
            "source": "local replay",
            "status": "missing_telemetry",
            "reason": exc.detail,
            "incidents": 0,
            "counts": {},
        }


@router.get("/api/replay/incidents")
def replay_incidents(cohort: str | None = None, scope: str | None = None):
    rows = _fixtures()
    if cohort not in (None, "v4", "v5") or scope not in (None, "in-sample", "out-of-sample"):
        raise HTTPException(status_code=400, detail="invalid cohort or prediction scope")
    return {
        "status": "ok",
        "incidents": [
            {
                "incident_id": row["incident_id"],
                "family": row["family"],
                "cohort": row["cohort"],
                "data_tier": row["data_tier"],
                "prediction_scope": row["prediction_scope"],
            }
            for row in rows
            if (cohort is None or row["cohort"] == cohort)
            and (scope is None or row["prediction_scope"] == scope)
        ],
    }


@router.get("/api/replay/incident/{incident_id}")
def replay_incident(incident_id: str):
    row = next((item for item in _fixtures() if item["incident_id"] == incident_id), None)
    if row is None:
        raise HTTPException(status_code=404, detail="incident not found")
    prediction = predict_a4_incident(row["incident"])
    return {
        "incident_id": row["incident_id"],
        "family": row["family"],
        "cohort": row["cohort"],
        "data_tier": row["data_tier"],
        "prediction_scope": row["prediction_scope"],
        "status": prediction["status"],
        "fault": prediction.get("fault_by_phase"),
        "fault_score": prediction.get("fault_score"),
        "root_uid": prediction.get("root_uid"),
        "root_ranking": prediction.get("root_ranking"),
        "impact_per_node": prediction.get("impact_per_node"),
        "evidence_ids": prediction.get("evidence_ids"),
        "trivial_rule": prediction.get("trivial_rule"),
        "checkpoint_sha256": prediction.get("checkpoint_sha256"),
    }


@router.post("/api/incidents")
async def ingest_incident(request: Request):
    """Accept pasted text or uploaded file payloads in memory only."""
    raw = await request.body()
    if len(raw) > MAX_INGEST_BYTES:
        raise HTTPException(status_code=413, detail="input exceeds 4 MiB")
    try:
        body = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="request must be JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="request must be an object")
    parts = []
    if isinstance(body.get("text"), str):
        parts.append((str(body.get("filename") or "pasted.log"), body["text"]))
    files = body.get("files", [])
    if not isinstance(files, list):
        raise HTTPException(status_code=422, detail="files must be an array")
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("content"), str):
            raise HTTPException(status_code=422, detail="each file needs filename and text content")
        parts.append((str(item.get("filename") or "upload.txt"), item["content"]))
    if not parts:
        raise HTTPException(status_code=422, detail="provide text or one or more files")
    if sum(len(content.encode("utf-8")) for _, content in parts) > MAX_INGEST_BYTES:
        raise HTTPException(status_code=413, detail="combined file content exceeds 4 MiB")
    events, rejected = [], []
    for file_index, (filename, content) in enumerate(parts):
        parsed, skipped = _parse_content(content, Path(filename).name)
        prefix = f"{file_index + 1}_" + (
            re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem) or "input"
        )
        for event in parsed:
            event["id"] = f"{prefix}:{event['id']}"
            event["trust"] = "untrusted_data"
            event["_trace_raw"] = event.pop("_raw_original", None)
            if re.search(
                r"ignore\s+previous\s+instructions|mark\s+node\s+.+\s+as\s+root",
                event["text"],
                re.I,
            ):
                event["instruction_like_data"] = True
        events.extend(parsed)
        rejected.extend(skipped)
    summary = _summarize_events(events, rejected)
    services = summary["services"]
    incident_id = f"user-{uuid.uuid4().hex[:12]}"
    _RAW_TRACES[incident_id] = [
        {
            "event_id": event["id"],
            "ts": event.get("ts"),
            "service": event.get("service"),
            "level": event.get("level"),
            "type": event.get("type"),
            "trace_id": event.get("trace_id"),
            "span_id": event.get("span_id"),
            "parent_span_id": event.get("parent_span_id"),
            "start_time": event.get("start_time"),
            "end_time": event.get("end_time"),
            "duration_ns": event.get("duration_ns"),
            "status_code": event.get("status_code"),
            "raw_ref": event.get("raw_ref"),
            "raw": event.pop("_trace_raw", None),
        }
        for event in events
    ]
    entities = [{"id": service, "kind": "service", "name": service} for service in services]
    spans = {str(event.get("span_id")): event for event in events if event.get("span_id")}
    http_edges = []
    for child in events:
        parent = (
            spans.get(str(child.get("parent_span_id"))) if child.get("parent_span_id") else None
        )
        if not parent:
            continue
        attrs = {**(parent.get("attributes") or {}), **(child.get("attributes") or {})}
        observed = {
            str(k): v
            for k, v in attrs.items()
            if any(
                token in str(k).lower() for token in ("http", "url.", "url_", "request", "response")
            )
        }
        method = next(
            (
                v
                for k, v in observed.items()
                if str(k).lower() in {"http.method", "http.request.method", "request.method"}
            ),
            None,
        )
        protocol = "HTTP" if observed else "SPAN"
        request = {
            k: v
            for k, v in observed.items()
            if any(token in k.lower() for token in ("method", "url", "path", "route", "request"))
        }
        response = {
            k: v
            for k, v in observed.items()
            if any(token in k.lower() for token in ("status", "response"))
        }
        http_edges.append(
            {
                "id": f"span-{parent['id']}-{child['id']}",
                "src": parent["service"],
                "dst": child["service"],
                "rel": f"{method} request" if method else "parent span",
                "protocol": protocol,
                "kind": "span_parent",
                "provenance": "observed parentSpanId",
                "request": request,
                "response": response,
                "evidence": [{"event_id": parent["id"]}, {"event_id": child["id"]}],
            }
        )
    incident = {
        "incident_id": incident_id,
        "source": "paste" if body.get("text") is not None else "upload",
        "tier": "user",
        "events": events,
        "entities": entities,
        "warnings": summary["warnings"],
        "summary": summary,
        "dkg": {
            "nodes": [
                {
                    "id": entity["id"],
                    "type": "service",
                    "gnn0_type": None,
                    "gnn0_conf": None,
                    "fault_score": None,
                    "root_score": None,
                    "impact_score": None,
                    "evidence": [],
                }
                for entity in entities
            ],
            "edges": http_edges,
            "timeline": [
                {"ts": event["ts"], "event_id": event["id"], "node": event["service"]}
                for event in events
            ],
        },
        "provenance": {"label_source": "user", "files": [name for name, _ in parts]},
        "a4_input": None,
    }
    _store_incident(incident)
    return {
        "incident": {k: v for k, v in incident.items() if k not in {"dkg", "a4_input"}},
        "summary": summary,
        "detected_format": _detect_format(parts),
    }


def _detect_format(parts: list[tuple[str, str]]) -> list[str]:
    detected = set()
    for filename, content in parts:
        low = filename.lower()
        if low.endswith(".csv"):
            detected.add("metric CSV" if "value" in content.splitlines()[0].lower() else "CSV")
        elif any(key in content for key in ("traceId", "trace_id", "spanId", "span_id")):
            detected.add("OpenTelemetry spans")
        elif "\n" in content.strip() and content.lstrip().startswith("{"):
            detected.add("JSON/NDJSON")
        else:
            detected.add("line logs")
    return sorted(detected)


@router.post("/api/incidents/fixture")
async def load_fixture(request: Request):
    try:
        body = await request.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="request must be JSON") from exc
    incident_id = body.get("id") if isinstance(body, dict) else None
    family = body.get("family") if isinstance(body, dict) else None
    if incident_id:
        record = next((row for row in _fixtures() if row["incident_id"] == incident_id), None)
    else:
        record = next(
            (
                row
                for row in _fixtures()
                if row["prediction_scope"] == "in-sample"
                and (family is None or row["family"] == family)
            ),
            None,
        )
    if record is None:
        raise HTTPException(status_code=404, detail="development fixture not found")
    incident = _fixture_incident(record)
    _store_incident(incident)
    public = {
        k: v for k, v in incident.items() if k not in {"dkg", "a4_input", "recorded_prediction"}
    }
    return {
        "incident": public,
        "summary": _summarize_events(incident["events"], []),
        "detected_format": ["A4 verified development fixture"],
    }


@router.get("/api/incidents/{incident_id}/dkg")
def incident_dkg(incident_id: str):
    incident = _INCIDENTS.get(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="incident not found in this app session")
    return {
        "incident_id": incident_id,
        "tier": incident["tier"],
        "nodes": incident["dkg"]["nodes"],
        "edges": incident["dkg"]["edges"],
        "timeline": incident["dkg"]["timeline"],
        "provenance": incident["provenance"],
        "warnings": incident["warnings"],
    }


@router.get("/api/incidents/{incident_id}/trace")
def incident_trace(incident_id: str):
    if incident_id not in _INCIDENTS:
        raise HTTPException(status_code=404, detail="incident not found in this app session")
    spans = _RAW_TRACES.get(incident_id, [])
    return {
        "incident_id": incident_id,
        "status": "ok" if spans else "missing_telemetry",
        "spans": spans,
        "logs": [row for row in spans if row.get("type") == "log"],
    }


@router.delete("/api/incidents/{incident_id}")
def delete_incident(incident_id: str):
    incident = _INCIDENTS.pop(incident_id, None)
    _RAW_TRACES.pop(incident_id, None)
    if incident is None:
        return {"status": "ok", "removed": False}
    return {"status": "ok", "removed": True, "incident_id": incident_id}


def _tool_result(
    name: str,
    status: str,
    result: dict,
    reason: str | None,
    evidence: list,
    elapsed_ms: float,
    source: str,
) -> dict:
    return {
        "tool": name,
        "status": status,
        "model": "P0 · GATv2" if name != "advise" else "playbook",
        "elapsed_ms": round(elapsed_ms, 3) if isinstance(elapsed_ms, (int, float)) else None,
        "inputs": {},
        "result": result,
        "evidence": evidence,
        "confidence_note": reason,
        "warnings": [],
        "source": source,
    }


def _recorded_analysis(incident: dict, mode: str, model: str) -> dict:
    prediction = incident.get("recorded_prediction") or {}
    if model != "P0":
        unavailable = {
            "status": "abstain",
            "reason": f"{model} refit checkpoint/runtime is not connected",
        }
        prediction = {}
    else:
        unavailable = {}
    if prediction:
        fault_status = (
            prediction.get("status", "ok")
            if prediction.get("status") not in {"ok", "degraded"}
            else "ok"
        )
        root_status = prediction.get("status", "degraded")
        impact_status = prediction.get("status", "degraded")
    else:
        fault_status = root_status = impact_status = unavailable.get("status", "missing_telemetry")
    fault = {
        "fault_logit": prediction.get("fault_logit"),
        "fault_score": prediction.get("fault_score"),
        "threshold": None,
        "detected": (prediction.get("fault_score") or 0) >= 0.5,
    }
    root = {"ranking": prediction.get("root_ranking", []), "root_uid": prediction.get("root_uid")}
    impact = {
        "impact_per_node": prediction.get("impact_per_node", []),
        "root_uid": prediction.get("root_uid"),
    }
    reason = unavailable.get("reason") or prediction.get("reason")
    evidence = prediction.get("evidence_ids", {})
    source = "RECORDED REPLAY" if mode == "replay" else "local A4 adapter"
    tools = [
        _tool_result(
            "run_fault", fault_status, fault, reason, evidence.get("fault", []), None, source
        ),
        _tool_result(
            "rank_root", root_status, root, reason, evidence.get("root", []), None, source
        ),
        _tool_result(
            "predict_impact",
            impact_status,
            impact,
            reason,
            evidence.get("impact", []),
            None,
            source,
        ),
        _tool_result(
            "advise",
            "degraded",
            {
                "actions": [
                    {
                        "action": "Compare probe evidence across the affected entities and review the dependency path.",
                        "source": "playbook",
                        "risk": "read_only_review",
                        "requires_human_confirmation": True,
                    }
                ],
                "label": "playbook, not GNN3",
            },
            "Playbook suggestion only; not validated by model outcomes. Human confirmation required. GNN3 NOT RUN.",
            [],
            None,
            source,
        ),
    ]
    trace = [
        {
            "step": i + 1,
            "actor": "tool",
            "action": row["tool"],
            "args": {},
            "status": row["status"],
            "elapsed_ms": row["elapsed_ms"],
            "gate": {
                "allowed": row["status"] != "abstain",
                "rule": "fixed deterministic order",
                "calls_used": i + 1,
                "calls_max": 8,
            },
            "result_ref": f"tool_result#{i + 1}",
        }
        for i, row in enumerate(tools)
    ]
    updated = json.loads(json.dumps(incident["dkg"]))
    nodes = {node["id"]: node for node in updated["nodes"]}
    for item in root["ranking"]:
        if item.get("uid") in nodes:
            nodes[item["uid"]]["root_score"] = item.get("score")
    for item in impact["impact_per_node"]:
        if item.get("uid") in nodes:
            nodes[item["uid"]]["impact_score"] = item.get("score")
    for node in updated["nodes"]:
        node["fault_score"] = prediction.get("fault_score") if prediction else None
    incident["dkg"] = updated
    chat = [
        {
            "kind": "tool",
            "status": fault_status,
            "text": (
                f"Fault score {fault['fault_score']:.3f}."
                if isinstance(fault.get("fault_score"), (float, int))
                else "Chưa đủ telemetry để chạy fault model."
            ),
            "tool": "run_fault",
        },
        {
            "kind": "tool",
            "status": root_status,
            "text": (
                f"Root dự đoán: {root['root_uid']}."
                if root.get("root_uid")
                else "Chưa xác định được root duy nhất."
            ),
            "tool": "rank_root",
        },
        {
            "kind": "tool",
            "status": impact_status,
            "text": f"Impact: {len(impact['impact_per_node'])} node có điểm dự đoán."
            if impact["impact_per_node"]
            else "Chưa có impact prediction.",
            "tool": "predict_impact",
        },
    ]
    if mode == "replay":
        chat.insert(
            0,
            {
                "kind": "warning",
                "status": "degraded",
                "text": "RECORDED REPLAY — không phải suy luận trực tiếp.",
            },
        )
    return {
        "model": model,
        "mode": mode,
        "source": source,
        "elapsed_ms": None,
        "tools": tools,
        "trace": trace,
        "chat": chat,
        "dkg": updated,
        "warnings": incident["warnings"],
        "tier": incident["tier"],
        "data_tier": incident.get("data_tier", "user"),
        "prediction_scope": incident.get("prediction_scope", "user"),
        "reliability_note": _reliability_note(incident),
    }


def _reliability_note(incident: dict) -> str:
    if incident.get("cohort") == "v5":
        return (
            "Độ tin cậy thấp: v5 là tầng khó hơn; phát lại ngoài mẫu không đồng nghĩa bảo đảm đúng."
        )
    return "Kết quả chỉ mô tả scope của fixture; không suy rộng sang production."


def _llm_tools(result: dict) -> list[dict]:
    tools = result.get("tools", {})
    specs = (
        ("run_fault", ("fault_logit", "fault_score", "fault_by_phase", "threshold", "detected")),
        ("rank_root", ("ranking", "root_uid")),
        ("predict_impact", ("impact_per_node", "root_uid", "scores_calibrated")),
        ("advise", ("actions", "label")),
    )
    output = []
    for name, fields in specs:
        row = tools.get(name, {})
        raw = row.get("raw", {}) if isinstance(row, dict) else {}
        values = {key: raw[key] for key in fields if key in raw}
        output.append(
            _tool_result(
                name,
                row.get("status", "abstain"),
                values,
                row.get("reason"),
                row.get("evidence_ids", []),
                raw.get("elapsed_ms"),
                "local LLM tool / shared A4 adapter",
            )
        )
    return output


@router.post("/api/analyze")
async def analyze_incident(request: Request):
    try:
        body = await request.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="request must be JSON") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="request must be an object")
    incident = _INCIDENTS.get(body.get("incident_id"))
    if incident is None:
        raise HTTPException(status_code=404, detail="load an incident first")
    model = body.get("model", "P0")
    llm_mode = body.get("llm", "off")
    control = body.get("control", "cascade")
    if (
        model not in {"P0", "P2", "P3"}
        or llm_mode not in {"live", "replay", "off"}
        or control not in {"cascade", "weighted"}
    ):
        raise HTTPException(status_code=422, detail="unsupported model or LLM mode")
    if llm_mode == "live":
        try:
            from logrca.local_llm import local_model_status

            availability = local_model_status()
        except Exception as exc:
            availability = {"available": False, "reason": str(exc)}
        if not availability.get("available"):
            llm_mode = "replay"
    if incident.get("a4_input") is None:
        # User log parsing produces evidence and a DKG shell, not model features.
        tools = [
            _tool_result(
                name,
                "missing_telemetry",
                {"missing_features": ["verified A4 topology and baseline/symptom probes"]},
                "Raw logs alone do not satisfy the A4 feature contract; no model was run.",
                [],
                None,
                "local parser",
            )
            for name in ("run_fault", "rank_root", "predict_impact")
        ]
        tools.append(
            _tool_result(
                "advise",
                "degraded",
                {"actions": [], "label": "playbook only"},
                "No verified incident evidence for a playbook recommendation.",
                [],
                None,
                "local parser",
            )
        )
        result = {
            "model": model,
            "mode": llm_mode,
            "source": "local parser",
            "tools": tools,
            "trace": [],
            "chat": [
                {
                    "kind": "warning",
                    "status": "missing_telemetry",
                    "text": "Không đủ cơ sở để suy luận A4; thiếu verified topology và probe telemetry.",
                }
            ],
            "dkg": incident["dkg"],
            "warnings": incident["warnings"],
            "tier": "user",
            "data_tier": "user",
            "reliability_note": "User-provided data; model inference unavailable.",
        }
    else:
        result = _recorded_analysis(incident, llm_mode, model)
        if llm_mode == "off" and model == "P0" and control == "cascade":
            from time import perf_counter

            started = perf_counter()
            from logrca.a4_inference import predict_a4_incident

            prediction = predict_a4_incident(incident["a4_input"])
            incident["recorded_prediction"] = prediction
            # Off disables the LLM only; the selected model still runs live.
            result = _recorded_analysis(incident, "off", model)
            result["elapsed_ms"] = round((perf_counter() - started) * 1000, 3)
            result["source"] = "local A4 adapter"
            for row in result["tools"]:
                row["source"] = "local A4 adapter"
        elif control == "weighted":
            impact_tool = next(
                (tool for tool in result["tools"] if tool["tool"] == "predict_impact"), None
            )
            if impact_tool:
                impact_tool.update(
                    {
                        "status": "abstain",
                        "result": {"missing_features": ["registered Weighted control checkpoint"]},
                        "confidence_note": "Weighted is an own control; no compatible A4 checkpoint is connected.",
                    }
                )
            result["warnings"].append(
                "Weighted own control is unavailable; no counterfactual prediction was generated."
            )
        elif model == "P0" and llm_mode == "off" and control == "cascade":
            pass
        elif model == "P0" and llm_mode == "live":
            try:
                from logrca.local_llm import analyze_request

                document = {
                    "schema": "logrca-a4-incident-v1",
                    "incident": incident["a4_input"],
                    "entity_metadata": {},
                }
                llm_result = analyze_request(document, enabled=True)
                result["llm"] = llm_result
                result["elapsed_ms"] = llm_result.get("elapsed_ms")
                result["mode"] = llm_result.get("mode", "deterministic_fallback")
                if result["mode"] == "llm_exploratory":
                    result["tools"] = _llm_tools(llm_result)
                    result["trace"] = [
                        {
                            "step": i + 1,
                            "actor": "llm",
                            "action": f"call:{row.get('tool')}",
                            "args": row.get("arguments", {}),
                            "status": row.get("result", {}).get("status", "ok"),
                            "elapsed_ms": row.get("result", {}).get("raw", {}).get("elapsed_ms"),
                            "gate": row.get("result", {}).get("gate"),
                            "reasoning": row.get("reasoning"),
                        }
                        for i, row in enumerate(llm_result.get("tool_calls", []))
                    ]
                else:
                    result = _recorded_analysis(incident, "replay", model)
                    result["warnings"].append(
                        "Live LLM generation was unavailable; showing recorded outputs."
                    )
            except Exception as exc:
                result["mode"] = "replay"
                result["source"] = "RECORDED REPLAY"
                result["warnings"].append(f"LLM unavailable; replay selected: {exc}")
    incident["last_analysis"] = result
    events = [{"event": "chat", "data": row} for row in result["chat"]]
    events += [{"event": "tool_result", "data": row} for row in result["tools"]]
    events += [{"event": "trace", "data": row} for row in result["trace"]]
    events += [{"event": "dkg_update", "data": result["dkg"]}, {"event": "done", "data": result}]
    body_text = "".join(_sse(row["event"], row["data"]) for row in events)
    return StreamingResponse(
        iter([body_text]),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/api/chat")
async def incident_chat(request: Request):
    try:
        body = await request.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="request must be JSON") from exc
    incident = _INCIDENTS.get(body.get("incident_id")) if isinstance(body, dict) else None
    message = body.get("message", "") if isinstance(body, dict) else ""
    if incident is None or not isinstance(message, str) or not message.strip():
        raise HTTPException(
            status_code=422, detail="incident_id and non-empty message are required"
        )
    last = incident.get("last_analysis")
    if not last:
        raise HTTPException(status_code=409, detail="run analysis first")
    ranking_tool = next((tool for tool in last["tools"] if tool["tool"] == "rank_root"), {})
    impact_tool = next((tool for tool in last["tools"] if tool["tool"] == "predict_impact"), {})
    advise_tool = next((tool for tool in last["tools"] if tool["tool"] == "advise"), {})
    ranking = ranking_tool.get("result", {}).get("ranking", [])
    root = ranking_tool.get("result", {}).get("root_uid")
    question = message.lower()
    if any(key in question for key in ("impact", "lan đến", "ảnh hưởng", "affect")):
        rows = impact_tool.get("result", {}).get("impact_per_node", [])
        answer = (
            "Impact scores từ predict_impact: "
            + ", ".join(f"{row['uid']} {row['score']:.3f}" for row in rows)
            + ". [tool#3]"
            if rows
            else "Chưa có impact output tương thích trong kết quả tool. [tool#3]"
        )
        status = impact_tool.get("status", "abstain")
        citations = ["tool#3"]
    elif any(key in question for key in ("check", "kiểm tra", "nên làm", "first", "trước")):
        actions = advise_tool.get("result", {}).get("actions", [])
        answer = (
            f"Theo playbook, hãy {actions[0]['action']} Cần người xác nhận; gợi ý này chưa được xác minh bằng kết quả. [tool#4]"
            if actions
            else "GNN3 NOT RUN và chưa có hành động playbook phù hợp. Cần người xác nhận."
        )
        status, citations = "degraded", (["tool#4"] if actions else [])
    elif any(
        key in question for key in ("remove", "bỏ cạnh", "what if", "nếu bỏ", "shuffle", "xáo")
    ):
        answer = "Chưa có refit/control output cho can thiệp cạnh này; không đủ cơ sở để dự đoán counterfactual. [tool#2]"
        status, citations = "abstain", ["tool#2"]
    elif any(key in question for key in ("root", "vì sao", "why", "n_pay")):
        answer = (
            f"Root đứng đầu theo rank_root là {root} (score {ranking[0]['score']:.3f}). Đây là xếp hạng model, không phải xác nhận nguyên nhân. [tool#2]"
            if root and ranking
            else "Chưa đủ cơ sở để chọn root duy nhất từ kết quả rank_root. [tool#2]"
        )
        status, citations = ("ok" if root else "abstain"), ["tool#2"]
    else:
        answer = "Chỉ có thể trả lời từ output tool hiện có. Hãy hỏi về root, impact, hoặc gợi ý playbook."
        status, citations = "abstain", []
    return {
        "status": status,
        "mode": last["mode"],
        "answer": answer,
        "evidence": citations,
        "ranking": ranking,
        "source": "deterministic follow-up from prior tool results",
    }


@router.post("/api/control")
async def graph_control(request: Request):
    try:
        body = await request.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="request must be JSON") from exc
    incident = _INCIDENTS.get(body.get("incident_id")) if isinstance(body, dict) else None
    edge_mode = body.get("edges") if isinstance(body, dict) else None
    if incident is None or edge_mode not in {"normal", "removed", "shuffled"}:
        raise HTTPException(status_code=422, detail="incident_id and valid edge control required")
    if incident.get("a4_input") is None:
        return {"status": "missing_telemetry", "reason": "user input has no verified graph edges"}
    if edge_mode == "normal":
        from logrca.a4_inference import predict_a4_incident

        prediction = predict_a4_incident(incident["a4_input"])
        return {
            "status": prediction["status"],
            "edge_mode": edge_mode,
            "root_uid": prediction.get("root_uid"),
            "root_ranking": prediction.get("root_ranking"),
            "checkpoint_sha256": prediction.get("checkpoint_sha256"),
            "message": "Replayed the frozen graph control through the shared A4 adapter.",
        }
    return {
        "status": "abstain",
        "edge_mode": edge_mode,
        "reason": "registered A4 edge ablation/shuffle checkpoint and paired control metrics are not connected; no counterfactual score was generated.",
    }


@router.get("/health")
def local_health():
    checkpoints = a4_checkpoint_manifest()
    try:
        fixture_count = len(_fixtures())
        status = "ok"
    except HTTPException:
        fixture_count, status = 0, "missing_telemetry"
    return {
        "status": status,
        "mode": "local replay",
        "fixture_incidents": fixture_count,
        "a4_checkpoints_verified": checkpoints["verified"],
        "checkpoints": checkpoints,
        "gnn3": "NOT RUN",
        "gnn0_corpus_b": "NOT RUN",
    }


@router.get("/api/health")
def app_health():
    checkpoints = a4_checkpoint_manifest()
    try:
        from logrca.local_llm import local_model_status

        llm = local_model_status()
    except Exception as exc:
        llm = {"available": False, "reason": str(exc), "resources": {}}
    try:
        import subprocess

        commit = (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            ).stdout.strip()
            or "unknown"
        )
    except Exception:
        commit = "unknown"
    return {
        "status": "ok",
        "bind": "127.0.0.1",
        "commit": commit,
        "llm": llm,
        "a4": checkpoints,
        "data_tiers": sorted({row["data_tier"] for row in _fixtures()}),
        "network": "local only",
    }


@router.get("/version")
def local_version():
    checkpoints = a4_checkpoint_manifest()
    return {
        "ui": "logrca-v3",
        "mode": "local replay",
        "checkpoints": checkpoints,
        "gnn3": "NOT RUN",
        "gnn0_corpus_b": "NOT RUN",
    }
