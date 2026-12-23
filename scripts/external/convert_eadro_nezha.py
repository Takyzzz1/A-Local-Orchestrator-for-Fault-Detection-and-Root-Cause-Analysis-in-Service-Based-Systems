#!/usr/bin/env python3
"""Normalize local Eadro and Nezha telemetry into a shared RCAEval-like layout.

Raw downloads and converted telemetry stay outside the repository.  This script
does not load, train, or score any LogRCA model.
"""
from __future__ import annotations

import csv
import argparse
import hashlib
import io
import json
import re
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from cryptography.fernet import Fernet

EXTERNAL = Path(r"C:\Users\12050\k8s-work\external")
OUT = Path(r"C:\Users\12050\k8s-work\unified_v2")
NEZHA_COMMIT = "d8140101fdb4e7dfb60d3ef9f64706f382b68470"
NEZHA_DAYS = {
    "2022-08-22": ("OB", "hipster-2022-08-22", "2022-08-22 03:51"),
    "2022-08-23": ("OB", "hipster-2022-08-23", "2022-08-23 17:00"),
    "2023-01-29": ("TT", "ts-2023-01-29", "2023-01-29 08:50"),
    "2023-01-30": ("TT", "ts-2023-01-30", "2023-01-30 11:39"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def service_name(value: str) -> str:
    value = (value or "").strip().lower().replace("dockercomposemanifests_", "")
    value = re.sub(r"-[0-9a-f]{8,10}-[a-z0-9]{4,6}$", "", value)
    value = re.sub(r"-[0-9a-f]{8,10}$", "", value)
    value = re.sub(r"_\d+$", "", value)
    if value.startswith("socialnetwork-"):
        value = value[len("socialnetwork-"):]
    return value


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def number(value: str):
    try:
        x = float(value)
        return value if x == x and abs(x) != float("inf") else ""
    except (TypeError, ValueError):
        return ""


def write_wide_metrics(files, output: Path, *, timestamp_column: str,
                       service_column: str | None = None, service_from_name=None,
                       timestamp_scale: float = 1.0):
    rows: dict[float, dict[str, str]] = defaultdict(dict)
    columns: set[str] = set()
    for file, reader_factory in files:
        with reader_factory(file) as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                try:
                    t = float(row[timestamp_column]) * timestamp_scale
                except (KeyError, TypeError, ValueError):
                    continue
                svc_value = row.get(service_column, "") if service_column else ""
                if not svc_value:
                    svc_value = row.get("ServiceName", "") or row.get("PodName", "")
                svc = service_name(svc_value) if svc_value else service_from_name(file)
                if not svc:
                    continue
                for key, value in row.items():
                    if key in {timestamp_column, "Time", "TimeStamp", "PodName", "ServiceName"} or value is None:
                        continue
                    val = number(value)
                    if val == "":
                        continue
                    metric = slug(key)
                    col = f"{svc}_{metric}"
                    rows[t][col] = val
                    columns.add(col)
                # Preserve the success signal as an explicit error channel.
                success_key = next((k for k in row if slug(k) in {"successrate", "pod_success_rate"}), None)
                if success_key and row.get(success_key):
                    try:
                        col = f"{svc}_error_rate"
                        rows[t][col] = str(100.0 - float(row[success_key]))
                        columns.add(col)
                    except ValueError:
                        pass
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["time", *sorted(columns)]
    with output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for t in sorted(rows):
            w.writerow({"time": format(t, ".6f"), **rows[t]})
    return {"rows": len(rows), "columns": len(columns), "time_min": min(rows) if rows else None,
            "time_max": max(rows) if rows else None}


def text_open(path: Path):
    return path.open("r", encoding="utf-8-sig", newline="")


def convert_nezha_day(root: Path, day: str, entries: list, out: Path):
    system, session, baseline = NEZHA_DAYS[day]
    dest = out / "sessions" / "nezha" / system / session
    dest.mkdir(parents=True, exist_ok=True)
    metric_files = [p for p in sorted((root / day / "metric").glob("*.csv")) if p.name != "dependency.csv"]
    metric_stats = write_wide_metrics(
        [(p, text_open) for p in metric_files], dest / "metrics.csv",
        timestamp_column="TimeStamp", service_column="PodName",
        service_from_name=lambda p: service_name(p.stem.removesuffix("_metric")),
    )
    trace_out = dest / "traces.csv"
    trace_rows = 0
    with trace_out.open("w", newline="", encoding="utf-8") as out_f:
        w = csv.DictWriter(out_f, fieldnames=["traceID", "spanID", "parentSpanID", "serviceName",
                                                "methodName", "operationName", "startTime", "duration", "statusCode"])
        w.writeheader()
        for p in sorted((root / day / "trace").glob("*.csv")):
            with text_open(p) as f:
                for row in csv.DictReader(f):
                    try:
                        start_ns = int(row.get("StartTimeUnixNano") or 0)
                        dur_us = int(float(row.get("Duration") or 0))
                    except ValueError:
                        continue
                    w.writerow({"traceID": row.get("TraceID", ""), "spanID": row.get("SpanID", ""),
                                "parentSpanID": "" if row.get("ParentID") == "root" else row.get("ParentID", ""),
                                "serviceName": service_name(row.get("PodName", "")),
                                "methodName": "", "operationName": row.get("OperationName", ""),
                                "startTime": start_ns // 1000, "duration": dur_us, "statusCode": ""})
                    trace_rows += 1
    log_out = dest / "logs.csv"
    log_rows = 0
    with log_out.open("w", newline="", encoding="utf-8") as out_f:
        w = csv.DictWriter(out_f, fieldnames=["timestamp", "container_name", "message"])
        w.writeheader()
        for p in sorted((root / day / "log").glob("*.csv")):
            with text_open(p) as f:
                for row in csv.DictReader(f):
                    try:
                        t = int(row.get("TimeUnixNano") or 0)
                    except ValueError:
                        continue
                    w.writerow({"timestamp": t, "container_name": service_name(row.get("PodName", "")),
                                "message": row.get("Log", "")})
                    log_rows += 1
    cases = []
    for ordinal, item in enumerate(entries, 1):
        # Nezha's own analysis uses inject_time, while Jan 29's supplied epoch
        # differs by eight hours. Keep both fields and base conversion on the
        # documented/source-code string aligned with the telemetry clock.
        dt = datetime.strptime(item["inject_time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        event_time = dt.timestamp()
        pod = item["inject_pod"]
        root_service = service_name(pod)
        raw_epoch = float(item.get("inject_timestamp", event_time))
        cases.append({"source": "nezha", "system": system, "session_id": session,
                      "case_id": f"nezha_{system.lower()}_{day.replace('-', '')}_{ordinal:03d}",
                      "inject_time_unix_s": event_time, "inject_time_source": "fault_list.inject_time",
                      "inject_timestamp_raw": raw_epoch, "inject_time_raw": item["inject_time"],
                      "root_service": root_service, "root_pod": pod,
                      "fault_raw": item["inject_type"], "fault_type_mapped": map_fault(item["inject_type"]),
                      "role": "DEV", "baseline_session": f"nezha-construct-{day}",
                      "modalities": {"metrics": metric_stats["rows"] > 0, "traces": trace_rows > 0,
                                     "logs": log_rows > 0},
                      "timestamp_warning_seconds": round(raw_epoch - event_time, 3)})
    with (dest / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cases[0]) if cases else ["case_id"])
        w.writeheader(); w.writerows(cases)
    meta = {"source": "Nezha", "source_url": "https://github.com/IntelligentDDS/Nezha",
            "source_commit": NEZHA_COMMIT, "system": system, "source_session": session,
            "baseline_reference": baseline, "baseline_source": f"construct_data/{day}",
            "metrics": metric_stats, "trace_rows": trace_rows, "log_rows": log_rows,
            "case_count": len(cases), "time_note": "inject_time is retained as source's event time; raw inject_timestamp kept for audit."}
    (dest / "session.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cases, [dest / "metrics.csv", trace_out, log_out, dest / "cases.csv", dest / "session.json"]


def convert_nezha_baseline(root: Path, day: str, out: Path):
    """Normalize the fault-free metric reference explicitly listed by Nezha."""
    source = root / day / "metric"
    dest = out / "baselines" / "nezha" / NEZHA_DAYS[day][0] / f"nezha-construct-{day}"
    dest.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(source.glob("*.csv")) if p.name != "dependency.csv"]
    stats = write_wide_metrics(
        [(p, text_open) for p in files], dest / "metrics.csv", timestamp_column="TimeStamp",
        service_column="PodName", service_from_name=lambda p: service_name(p.stem.removesuffix("_metric")),
    )
    meta = {"source": "Nezha fault-free phase", "system": NEZHA_DAYS[day][0],
            "source_commit": NEZHA_COMMIT, "source_day": day,
            "source_readme_normal_time": NEZHA_DAYS[day][2], "metrics": stats}
    (dest / "baseline.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return [dest / "metrics.csv", dest / "baseline.json"]


def map_fault(raw: str) -> str:
    text = (raw or "").strip().lower()
    if re.search(r"(^|[^a-z])cpu([^a-z]|$)|cpu[_ -]", text): return "cpu"
    if re.search(r"(^|[^a-z])(memory|mem)([^a-z]|$)|memory[_ -]", text): return "mem"
    if re.search(r"(^|[^a-z])(disk|i/o|io|iowait|block)([^a-z]|$)|disk[_ -]", text): return "disk"
    if re.search(r"delay|latency", text): return "delay"
    if re.search(r"loss|packet[_ -]?drop", text): return "loss"
    if re.search(r"socket", text): return "socket"
    return "unmapped-code/other"


def eadro_root(system: str, name: str) -> str:
    value = name.strip()
    if system == "SN":
        return service_name(value)
    value = value.replace("dockercomposemanifests_", "")
    return service_name(value)


def convert_eadro(root: Path, system: str, role: str, out: Path, test_cipher=None):
    data = root / "data"
    sessions = []
    case_rows, output_files, sealed = [], [], []
    for fault_file in sorted(data.glob(f"{system}.fault-*.json")):
        session_id = fault_file.name.replace(f"{system}.fault-", "").removesuffix(".json")
        session_dir = data / f"{system}.{session_id}"
        dest = out / "sessions" / "eadro" / ("SN" if system == "SN" else "TT") / session_id
        dest.mkdir(parents=True, exist_ok=True)
        metric_files = sorted((session_dir / "metrics").glob("*.csv"))
        metric_stats = write_wide_metrics(
            [(p, text_open) for p in metric_files], dest / "metrics.csv",
            timestamp_column="timestamp", service_from_name=lambda p: service_name(p.stem),
        )
        spans_data = json.loads((session_dir / "spans.json").read_text(encoding="utf-8"))
        trace_out = dest / "traces.csv"; trace_rows = 0
        with trace_out.open("w", newline="", encoding="utf-8") as f:
            fields = ["traceID", "spanID", "parentSpanID", "serviceName", "methodName", "operationName", "startTime", "duration", "statusCode"]
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for trace in spans_data:
                processes = trace.get("processes", {})
                for span in trace.get("spans", []):
                    process = processes.get(span.get("processID"), {})
                    svc = service_name(process.get("serviceName", ""))
                    refs = span.get("references", [])
                    parent = next((x.get("spanID", "") for x in refs if x.get("refType") == "CHILD_OF"), "")
                    tags = {x.get("key"): x.get("value") for x in span.get("tags", [])}
                    # Eadro span clocks are UTC+8 wall-time encoded as if UTC;
                    # session bounds show a consistent +8h offset vs metrics.
                    start_us = int(span.get("startTime", 0)) - 8 * 3600 * 1_000_000
                    w.writerow({"traceID": span.get("traceID", trace.get("traceID", "")),
                                "spanID": span.get("spanID", ""), "parentSpanID": parent,
                                "serviceName": svc, "methodName": "", "operationName": span.get("operationName", ""),
                                "startTime": start_us, "duration": int(span.get("duration", 0)),
                                "statusCode": tags.get("http.status_code", "")})
                    trace_rows += 1
        log_obj = json.loads((session_dir / "logs.json").read_text(encoding="utf-8"))
        log_out = dest / "logs.csv"; log_rows = 0
        with log_out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["timestamp", "container_name", "message"]); w.writeheader()
            for svc, messages in log_obj.items():
                for message in messages:
                    m = re.match(r"^\[([^]]+)\]\s*(.*)$", message)
                    if not m: continue
                    try:
                        dt = datetime.strptime(m.group(1), "%Y-%b-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
                    except ValueError:
                        continue
                    # Logs use the same local wall clock as Eadro's span data.
                    ns = int((dt.timestamp() - 8 * 3600) * 1_000_000_000)
                    w.writerow({"timestamp": ns, "container_name": eadro_root(system, svc), "message": m.group(2)})
                    log_rows += 1
        labels = json.loads(fault_file.read_text(encoding="utf-8"))
        events = sorted(labels.get("faults", []), key=lambda x: float(x["start"]))
        for i, event in enumerate(events, 1):
            case_id = f"eadro_{system.lower()}_{session_id.replace('-', '').replace('T','t')}_{i:02d}"
            base = {"source": "eadro", "system": "SN" if system == "SN" else "TT",
                    "session_id": session_id, "case_id": case_id, "inject_time_unix_s": float(event["start"]),
                    "inject_time_source": "Eadro fault JSON start", "role": role,
                    "baseline_reference": "no-fault run for same Eadro system",
                    "modalities": {"metrics": metric_stats["rows"] > 0, "traces": trace_rows > 0, "logs": log_rows > 0}}
            if role == "TEST-B":
                sealed.append({"case_id": case_id, "root_service": eadro_root(system, event["name"]),
                               "fault_raw": event["fault"], "duration_s": event.get("duration")})
                case_rows.append(base)
            else:
                case_rows.append({**base, "root_service": eadro_root(system, event["name"]),
                                  "fault_raw": event["fault"], "fault_type_mapped": map_fault(event["fault"]),
                                  "duration_s": event.get("duration")})
        session_meta = {"source": "Eadro", "system": system, "session_id": session_id,
                        "case_count": len(events), "metrics": metric_stats, "trace_rows": trace_rows,
                        "log_rows": log_rows, "trace_timestamp_shift_seconds": -28800,
                        "baseline_reference": "same-system no-fault telemetry; no-fault data remains a separate session"}
        (dest / "session.json").write_text(json.dumps(session_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        output_files.extend([dest / "metrics.csv", trace_out, log_out, dest / "session.json"])
    index_dir = out / "index"; index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / f"eadro_{system.lower()}_cases.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        fields = sorted({k for r in case_rows for k in r})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(case_rows)
    output_files.append(index_path)
    if sealed:
        if test_cipher is None: raise ValueError("Eadro-SN TEST labels require encryption")
        (index_dir / "eadro_sn_labels.sealed").write_bytes(test_cipher.encrypt(json.dumps(sealed, sort_keys=True).encode("utf-8")))
        output_files.append(index_dir / "eadro_sn_labels.sealed")
    return case_rows, output_files


def convert_eadro_baselines(root: Path, system: str, out: Path):
    """Normalize no-fault metric traces without unpacking unrelated files."""
    baseline_paths = sorted((root / "no fault").glob("*.tar.xz"))
    result = []
    for archive in baseline_paths:
        sid = archive.name.removesuffix(".tar.xz")
        dest = out / "baselines" / "eadro" / system / sid
        dest.mkdir(parents=True, exist_ok=True)
        rows: dict[float, dict[str, str]] = defaultdict(dict)
        columns: set[str] = set()
        files = 0
        with tarfile.open(archive, "r:xz") as tar:
            for member in tar.getmembers():
                if not member.isfile() or "/metrics/" not in member.name or not member.name.endswith(".csv"):
                    continue
                raw = tar.extractfile(member)
                if raw is None: continue
                svc = service_name(Path(member.name).stem)
                with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
                    for row in csv.DictReader(stream):
                        try: t = float(row["timestamp"])
                        except (KeyError, TypeError, ValueError): continue
                        for key, value in row.items():
                            if key == "timestamp" or value is None: continue
                            val = number(value)
                            if val == "": continue
                            col = f"{svc}_{slug(key)}"
                            rows[t][col] = val; columns.add(col)
                files += 1
        with (dest / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            w = csv.DictWriter(stream, fieldnames=["time", *sorted(columns)]); w.writeheader()
            for t in sorted(rows): w.writerow({"time": format(t, ".6f"), **rows[t]})
        meta = {"source": "Eadro no-fault run", "system": system, "archive": archive.name,
                "archive_sha256": sha256(archive), "metric_service_files": files,
                "metric_rows": len(rows), "metric_columns": len(columns),
                "time_min": min(rows) if rows else None, "time_max": max(rows) if rows else None}
        (dest / "baseline.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        result.extend([dest / "metrics.csv", dest / "baseline.json"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eadro-only", action="store_true",
                        help="resume Eadro conversion after Nezha sessions already exist")
    parser.add_argument("--reindex-only", action="store_true",
                        help="rebuild aggregate case index and hashes from converted files")
    args = parser.parse_args()
    out = OUT
    if out.exists() and any(out.iterdir()) and not (args.eadro_only or args.reindex_only):
        raise FileExistsError(f"Refusing to overwrite existing converted data: {out}")
    out.mkdir(parents=True, exist_ok=True)
    key_dir = OUT / "keys"; key_dir.mkdir(parents=True, exist_ok=True)
    key_path = key_dir / "test-labels.key"
    if not key_path.exists(): key_path.write_bytes(Fernet.generate_key())
    cipher = Fernet(key_path.read_bytes())
    all_cases, output_files = [], []
    if args.reindex_only:
        for cases_path in sorted((out / "sessions").rglob("cases.csv")):
            with cases_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                if row.get("fault_raw"):
                    row["fault_type_mapped"] = map_fault(row["fault_raw"])
            if rows:
                with cases_path.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            all_cases.extend(rows)
        for cases_path in sorted((out / "index").glob("eadro_*_cases.csv")):
            with cases_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                if row.get("fault_raw"):
                    row["fault_type_mapped"] = map_fault(row["fault_raw"])
            if rows:
                with cases_path.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            all_cases.extend(rows)
        index = out / "index"; index.mkdir(parents=True, exist_ok=True)
        with (index / "cases.csv").open("w", newline="", encoding="utf-8") as f:
            fields = sorted({k for r in all_cases for k in r})
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(all_cases)
        files = [p for p in out.rglob("*") if p.is_file() and p.name != "OUTPUT_MANIFEST.json"
                 and p != key_path]
        manifest = [{"path": str(f.relative_to(out)), "bytes": f.stat().st_size, "sha256": sha256(f)}
                    for f in sorted(files)]
        (out / "OUTPUT_MANIFEST.json").write_text(json.dumps({"source_commit_nezha": NEZHA_COMMIT,
            "case_count": len(all_cases), "files": manifest}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(out), "cases": len(all_cases), "session_files": len(manifest),
                          "bytes": sum(x["bytes"] for x in manifest),
                          "sealed_test_labels": sum(1 for x in all_cases if x.get("role") == "TEST-B")}, indent=2))
        return
    nezha_root = EXTERNAL / "nezha" / "rca_data"
    if not args.eadro_only:
        for day in NEZHA_DAYS:
            output_files.extend(convert_nezha_baseline(nezha_root.parent / "construct_data", day, out))
            fault_file = nezha_root / day / f"{day}-fault_list.json"
            data = json.loads(fault_file.read_text(encoding="utf-8"))
            entries = [x for values in data.values() for x in values]
            rows, files = convert_nezha_day(nezha_root, day, entries, out)
            all_cases.extend(rows); output_files.extend(files)
    else:
        for cases_path in sorted((out / "sessions" / "nezha").glob("*/*/cases.csv")):
            with cases_path.open("r", newline="", encoding="utf-8") as f:
                all_cases.extend(csv.DictReader(f))
        output_files.extend(p for p in (out / "sessions" / "nezha").glob("*/*/*") if p.is_file())
        output_files.extend(p for p in (out / "baselines" / "nezha").glob("*/*/*") if p.is_file())
        output_files.extend(p for p in (out / "baselines" / "nezha").glob("*/*/*/*") if p.is_file())
    for system, path, role in [
        ("SN", EXTERNAL / "eadro_sn" / "SN Dataset", "TEST-B"),
        ("TT", EXTERNAL / "eadro_tt" / "TT Dataset", "DEV"),
    ]:
        # Remove only the incomplete generated output from the interrupted run.
        partial = out / "sessions" / "eadro" / system
        if partial.exists():
            import shutil
            shutil.rmtree(partial)
        old_index = out / "index" / f"eadro_{system.lower()}_cases.csv"
        if old_index.exists(): old_index.unlink()
        output_files.extend(convert_eadro_baselines(path, system, out))
        rows, files = convert_eadro(path, system, role, out, cipher if system == "SN" else None)
        all_cases.extend(rows); output_files.extend(files)
    index = out / "index"; index.mkdir(parents=True, exist_ok=True)
    with (index / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        fields = sorted({k for r in all_cases for k in r})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(all_cases)
    output_files.append(index / "cases.csv")
    manifest = []
    for f in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "OUTPUT_MANIFEST.json"
                    and p != key_path):
        manifest.append({"path": str(f.relative_to(out)), "bytes": f.stat().st_size, "sha256": sha256(f)})
    (out / "OUTPUT_MANIFEST.json").write_text(json.dumps({"source_commit_nezha": NEZHA_COMMIT,
        "case_count": len(all_cases), "files": manifest}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "cases": len(all_cases), "session_files": len(manifest),
                      "bytes": sum(x["bytes"] for x in manifest),
                      "sealed_test_labels": sum(1 for x in all_cases if x.get("role") == "TEST-B")}, indent=2))


if __name__ == "__main__":
    main()
