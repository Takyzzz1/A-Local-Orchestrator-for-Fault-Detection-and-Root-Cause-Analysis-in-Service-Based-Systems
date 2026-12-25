"""Onset-agnostic 60 s sliding robust-z detector, 15 s stride."""
from __future__ import annotations

import math
import statistics
from typing import Iterable


def median_mad(values: Iterable[float]) -> tuple[float, float]:
    data = [float(x) for x in values if math.isfinite(float(x))]
    if not data:
        raise ValueError("baseline is empty")
    med = statistics.median(data)
    mad = statistics.median(abs(x - med) for x in data)
    return med, mad


def robust_z(value: float, baseline: Iterable[float], floor: float = 1e-9) -> float:
    med, mad = median_mad(baseline)
    scale = max(1.4826 * mad, floor)
    return (float(value) - med) / scale


def sliding_alerts(samples: list[tuple[float, float]], *, window_s: int = 60,
                   step_s: int = 15, baseline_s: int = 120,
                   threshold: float = 6.0, consecutive: int = 2) -> list[dict]:
    """Return high-side alerts without accepting or consulting an onset time."""
    if not samples:
        return []
    samples = sorted((float(t), float(v)) for t, v in samples)
    first, last = samples[0][0], samples[-1][0]
    alerts, run = [], 0
    end = first + baseline_s + window_s
    while end <= last + 1e-9:
        base_start, base_end = end - window_s - baseline_s, end - window_s
        win_start, win_end = end - window_s, end
        baseline = [v for t, v in samples if base_start <= t < base_end]
        window = [v for t, v in samples if win_start <= t <= win_end]
        if baseline and window:
            value = statistics.median(window)
            z = robust_z(value, baseline)
            run = run + 1 if z >= threshold else 0
            if run >= consecutive:
                alerts.append({"window_start": win_start, "window_end": win_end,
                               "median": value, "robust_z": z})
        end += step_s
    return alerts
