"""Read Nezha metrics from the dated session containing a case's injection."""
from __future__ import annotations

import csv
import datetime as dt
import math
from pathlib import Path


def _column_parts(columns, kind, compatible):
    """Split wide service_metric headers at the rightmost valid metric suffix."""
    mapped = []
    for column in columns:
        if column == "time":
            continue
        candidates = []
        for i, char in enumerate(column):
            if char != "_":
                continue
            service, metric = column[:i], column[i + 1:]
            alias = metric.casefold().replace("-", "_") in {
                "successrate", "podsuccessrate"
            }
            channel = "error" if alias else kind(metric)
            compatible_metric = alias or (channel and compatible(metric, channel))
            if service and channel and compatible_metric:
                builder_metric = "error_rate" if alias else metric
                candidates.append((i, service, builder_metric, channel))
        if candidates:
            _, service, metric, channel = max(candidates)
            if not service.startswith(("gke-", "worker-", "k8s-")):
                mapped.append((column, service.lower(), metric, channel))
    return mapped


def read_nezha_session(session_root: Path, system: str, injection: float, kind, compatible):
    """Return metric rows and candidate names from the UTC-date-matched source session."""
    date = dt.datetime.fromtimestamp(injection, tz=dt.timezone.utc).date().isoformat()
    if system == "OB":
        session = session_root / "OB" / f"hipster-{date}"
    elif system == "TT":
        session = session_root / "TT" / f"ts-{date}"
    else:
        raise ValueError(f"unsupported Nezha system: {system}")
    path = session / "metrics.csv"
    if not path.is_file():
        raise FileNotFoundError(f"dated Nezha metrics session not found: {path.name}")
    rows = []
    names = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        mapped = _column_parts(reader.fieldnames or (), kind, compatible)
        for col, service, metric, _channel in mapped:
            names.add(service)
        for row in reader:
            try:
                stamp = float(row["time"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(stamp) or not injection - 180 <= stamp < injection + 60:
                continue
            for col, service, metric, _channel in mapped:
                raw = row.get(col)
                if raw in (None, ""):
                    continue
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    rows.append({"service": service, "metric": metric, "time": stamp, "value": value})
    return rows, sorted({r["time"] for r in rows}), sorted(names), path
