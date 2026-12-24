"""Read-only 15-second evidence frames, separate from model inputs."""

from collections import defaultdict
from math import isfinite

import numpy as np

START, INJECT, CUTOFF, END, WIDTH = -180, 0, 60, 120, 15


def frames_for(telemetry, graph):
    if not telemetry:
        return {"frames": [], "reason": "Snapshot không có telemetry gốc theo thời gian."}

    # Load the same metric-family mapping as the structured Workbench path.
    from prepare_rcaeval_phase1 import CHANNELS, kind

    origin = float(telemetry["observation_start"])
    names = {node["id"] for node in graph["nodes"]}
    first = {}
    offsets = list(range(START, END, WIDTH))

    def offset(stamp):
        return START + int((stamp - START) // WIDTH) * WIDTH

    def record(name, stamp):
        if name in names and isfinite(stamp) and START <= stamp < END:
            first[name] = min(first.get(name, END), offset(stamp))

    series = defaultdict(list)
    for row in telemetry.get("metrics", ()):
        name, metric = row.get("service"), row.get("metric", "")
        stamp, value = row.get("time"), row.get("value")
        if (
            name not in names
            or not isinstance(stamp, (int, float))
            or not isinstance(value, (int, float))
        ):
            continue
        stamp -= origin
        record(name, stamp)
        channel = kind(metric)
        if channel in CHANNELS and isfinite(stamp) and isfinite(value):
            series[name, metric, channel].append((stamp, value))
    scores = defaultdict(dict)
    onsets = {}
    for (name, metric, channel), rows in series.items():
        times, values = np.asarray(sorted(rows)).T
        if metric.endswith(("-total", "_total")):
            dt = np.diff(times, prepend=np.nan)
            dv = np.diff(values, prepend=np.nan)
            values = np.divide(dv, dt, out=np.full_like(dv, np.nan), where=(dt > 0) & (dv >= 0))
        base = values[(times >= START) & (times < -60) & np.isfinite(values)]
        if len(base) < 3:
            continue
        center = float(np.median(base))
        scale = max(1.4826 * np.median(np.abs(base - center)), 0.01 * abs(center), 1e-9)
        for frame in offsets:
            valid = (times >= frame) & (times < frame + WIDTH) & np.isfinite(values)
            if valid.any():
                points = np.abs(values[valid] - center) / scale
                z = min(30.0, float(abs(np.median(values[valid]) - center) / scale))
                group = scores[frame, name]
                group[channel] = max(group.get(channel, 0.0), z)
                if frame >= INJECT and z >= 3:
                    stamp = float(times[valid][np.flatnonzero(points >= 3)[0]])
                    onsets[name] = min(onsets.get(name, END), stamp)

    spans = {}
    for row in telemetry.get("spans", ()):
        stamp, duration = row.get("time"), row.get("duration_ms")
        if not isinstance(stamp, (int, float)) or not isinstance(duration, (int, float)):
            continue
        stamp -= origin
        if (
            not isfinite(stamp)
            or not isfinite(duration)
            or duration < 0
            or not START <= stamp < END
        ):
            continue
        record(row.get("service"), stamp)
        if row.get("trace_id") and row.get("span_id"):
            spans[row["trace_id"], row["span_id"]] = (stamp, stamp + duration / 1000, row)
    for row in telemetry.get("logs", ()):
        if isinstance(row.get("time"), (int, float)):
            record(row.get("service"), row["time"] - origin)

    calls = defaultdict(list)
    for (trace, _), (start, end, child) in spans.items():
        parent = spans.get((trace, child.get("parent_span_id")))
        if parent is None:
            continue
        src, dst = parent[2].get("service"), child.get("service")
        frame = offset(start)
        if src not in names or dst not in names or src == dst:
            continue
        if frame <= parent[0] and max(end, parent[1]) < frame + WIDTH:
            error = str(child.get("status", "")).upper() in {"ERROR", "FAILED", "STATUS_CODE_ERROR"}
            code = child.get("status_code")
            calls[frame, src, dst].append(
                (child["duration_ms"], error or isinstance(code, int) and code >= 400)
            )

    documented = [e for e in graph["edges"] if e.get("provenance") == "documented"]
    for edge in documented:
        for node in (edge["src"], edge["dst"]):
            first.setdefault(node, START)
    frames, last = [], {}
    for frame in offsets:
        for (moment, src, dst), rows in calls.items():
            if moment == frame:
                last[src, dst] = (moment, rows)
        edges = list(documented)
        for (src, dst), (moment, rows) in last.items():
            age = (frame - moment) // WIDTH
            if age < 4:
                edges.append(
                    dict(
                        id=f"timeline:{src}:{dst}",
                        src=src,
                        dst=dst,
                        rel="CALL",
                        provenance="observed" if age == 0 else "previous-frame",
                        age=age,
                        calls=len(rows),
                        error_rate=sum(error for _, error in rows) / len(rows),
                        p95_ms=float(np.percentile([ms for ms, _ in rows], 95)),
                    )
                )
        nodes = []
        for name in sorted(first):
            if first[name] <= frame:
                channels = scores.get((frame, name), {})
                onset = onsets.get(name)
                nodes.append(
                    dict(
                        id=name,
                        z=[channels.get(channel) for channel in CHANNELS],
                        onset=onset
                        if onset is not None and frame <= onset < frame + WIDTH
                        else None,
                    )
                )
        frames.append(
            dict(
                start=frame,
                end=frame + WIDTH,
                model_visible=frame + WIDTH <= CUTOFF,
                nodes=nodes,
                edges=edges,
            )
        )
    return dict(
        frames=frames, channels=list(CHANNELS), inject=INJECT, cutoff=CUTOFF, has_spans=bool(spans)
    )
