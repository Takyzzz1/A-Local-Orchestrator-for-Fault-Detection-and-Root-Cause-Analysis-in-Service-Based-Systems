"""Build the frozen runtime's snapshot from timestamped structured telemetry."""

from collections import defaultdict
import math

import numpy as np


def snapshot_from_telemetry(doc):
    from logrca.prompt_d import engine

    engine()
    from gnn_app_telemetry import encode
    from prepare_rcaeval_phase1 import CHANNELS, kind
    from run_rcaeval_phase_a_followup import PROTOCOLS
    from run_rcaeval_nested_dev import diagnostic_features, bfs

    start = float(doc["observation_start"])
    if not math.isfinite(start):
        raise ValueError("Invalid observation_start")
    readings = doc["metrics"]
    if not isinstance(readings, list) or not readings:
        raise ValueError("Provide timestamped metric series and observation_start")
    names = sorted({r["service"] for r in readings})
    if not 0 < len(names) <= 128 or any(not isinstance(n, str) or not n for n in names):
        raise ValueError("Invalid service catalog")
    ids = {k: i for i, k in enumerate(names)}
    n = len(names)
    series = defaultdict(list)
    for row in readings:
        metric = row["metric"]
        ch = kind(metric)
        time = float(row["time"]) - start
        value = float(row["value"])
        if ch and time < 60 and math.isfinite(time) and math.isfinite(value):
            series[ids[row["service"]], metric, ch].append((time, value))
    anchor = np.full((n, len(CHANNELS)), np.nan)
    z = np.full(n, -1.0)
    frames = {w: np.full((2, n, 60 // w, len(CHANNELS)), np.nan) for w in (15, 30)}
    display_scores = defaultdict(dict)
    display_details = defaultdict(dict)
    for (node, metric, channel), raw in series.items():
        col = CHANNELS.index(channel)
        t, v = np.array(sorted(raw)).T
        if metric.endswith(("-total", "_total")):
            dt = np.diff(t, prepend=np.nan)
            dv = np.diff(v, prepend=np.nan)
            v = np.divide(dv, dt, out=np.full_like(dv, np.nan), where=(dt > 0) & (dv >= 0))
        base = v[(t >= -180) & (t < -60)]
        if np.isfinite(base).sum() < 3:
            continue
        center = float(np.nanmedian(base))
        scale = max(1.4826 * np.nanmedian(np.abs(base - center)), 0.01 * abs(center), 1e-9)
        anchor[node, col] = np.fmax(anchor[node, col], np.log1p(abs(center)))
        for width, array in frames.items():
            for slot, offset in enumerate((-60, 0)):
                for frame in range(60 // width):
                    a = offset + frame * width
                    in_frame = (t >= a) & (t < a + width)
                    vals = v[in_frame]
                    if np.isfinite(vals).any():
                        median = float(np.nanmedian(vals))
                        score = abs(median - center) / scale
                        array[slot, node, frame, col] = np.fmax(
                            array[slot, node, frame, col], min(30, score)
                        )
                        if slot == 1 and width == 15:
                            display_scores[node].setdefault(metric, np.full(4, np.nan))[frame] = (
                                score
                            )
                            if score >= 3 and metric not in display_details[node]:
                                crossing = np.flatnonzero(
                                    np.isfinite(vals) & (np.abs(vals - center) / scale >= 3)
                                )[0]
                                display_details[node][metric] = dict(
                                    baseline_median=center,
                                    window_median=median,
                                    first_observed_offset=float(t[in_frame][crossing]),
                                    first_observed_value=float(vals[crossing]),
                                )
                        if slot == 1 and width == 30:
                            z[node] = max(z[node], score)
    if not np.isfinite(frames[30]).any(axis=(1, 3)).all():
        raise ValueError("Each normal and observation frame must have a measured metric")
    edges = set()
    protocol = np.zeros((n, 2 * len(PROTOCOLS)))
    for edge in doc.get("dependencies", []):
        caller, callee, stamp = edge["caller"], edge["callee"], float(edge["time"])
        if caller not in ids or callee not in ids or not math.isfinite(stamp) or stamp >= start:
            continue
        a, b = ids[caller], ids[callee]
        edges.add((a, b))
        name = edge.get("protocol", "unknown")
        j = PROTOCOLS.index(name) if name in PROTOCOLS else len(PROTOCOLS) - 1
        protocol[b, j] = protocol[a, j + len(PROTOCOLS)] = 1
    edges = sorted(edges)
    case = doc.get("case", "new-telemetry")
    old = diagnostic_features((case, 0, edges, anchor, frames[30][1], None), "GNN2")[0]
    degree = old[:, 21:23]
    entries = np.flatnonzero((degree[:, 0] == 0) & (degree[:, 1] > 0))
    distance = (
        np.min([bfs(edges, n, int(i)) for i in entries], axis=0)
        if len(entries)
        else np.full(n, n + 1)
    )
    encoded = [encode(anchor, frames[30][k], frames[15][k])[:, :-3].tolist() for k in (0, 1)]
    evidence = {}
    for i in range(n):
        ranked = []
        for metric, values in display_scores[i].items():
            if np.isfinite(values).any():
                positions = np.flatnonzero(values >= 3)
                ranked.append(
                    dict(
                        metric=metric,
                        z=float(np.nanmax(values)),
                        onset=int(positions[0]) * 15 if len(positions) else None,
                        **display_details[i].get(metric, {}),
                    )
                )
        evidence[str(i)] = sorted(ranked, key=lambda r: -r["z"])[:3]
    return dict(
        case=case,
        names=names,
        edges=edges,
        root=encoded[1],
        fault=encoded,
        max_z=z.tolist(),
        old_root=np.column_stack((old[:, :21], old[:, -1], degree, distance, protocol)).tolist(),
        manifest=doc.get("manifest", {}),
        diagnostic_evidence=evidence,
    )
