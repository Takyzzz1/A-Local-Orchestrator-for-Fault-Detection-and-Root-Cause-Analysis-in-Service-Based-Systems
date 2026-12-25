"""Pre-registered measurable effect gates; thresholds are not modified by results."""
from __future__ import annotations

import statistics
from typing import Iterable


THRESHOLDS = {"cpu_core_delta": 0.8, "memory_bytes_delta": 256 * 1024 * 1024,
              "disk_write_bytes_per_second_delta": 1024 * 1024,
              "delay_p95_ms_delta": 100.0, "loss_error_rate_pp_delta": 5.0,
              "loss_latency_p95_delta_ms": 10.0}


def _median(values: Iterable[float]) -> float | None:
    data = [float(x) for x in values if x is not None]
    return statistics.median(data) if data else None


def _p95(values: Iterable[float]) -> float | None:
    data = sorted(float(x) for x in values if x is not None)
    if not data:
        return None
    return data[min(len(data) - 1, max(0, int(0.95 * len(data) + 0.999999) - 1))]


def evaluate(fault: str, before: dict, during: dict) -> dict:
    cpu0, cpu1 = _median(before.get("cpu_cores", [])), _median(during.get("cpu_cores", []))
    mem0, mem1 = _median(before.get("memory_bytes", [])), _median(during.get("memory_bytes", []))
    disk0 = _median(before.get("disk_write_bytes_per_second", []))
    disk1 = _median(during.get("disk_write_bytes_per_second", []))
    lat0, lat1 = _p95(before.get("span_latency_ms", [])), _p95(during.get("span_latency_ms", []))
    err0, err1 = _median(before.get("span_error_pct", [])), _median(during.get("span_error_pct", []))
    measure = {"cpu_delta_cores": None if cpu0 is None or cpu1 is None else cpu1 - cpu0,
               "memory_delta_bytes": None if mem0 is None or mem1 is None else mem1 - mem0,
               "disk_write_rate_delta_bytes_per_second": None if disk0 is None or disk1 is None else disk1 - disk0,
               "delay_p95_delta_ms": None if lat0 is None or lat1 is None else lat1 - lat0,
               "error_rate_delta_pp": None if err0 is None or err1 is None else err1 - err0}
    if fault == "CPU":
        passed = measure["cpu_delta_cores"] is not None and measure["cpu_delta_cores"] >= THRESHOLDS["cpu_core_delta"]
    elif fault == "MEM":
        passed = measure["memory_delta_bytes"] is not None and measure["memory_delta_bytes"] >= THRESHOLDS["memory_bytes_delta"]
    elif fault == "DISK":
        passed = (measure["disk_write_rate_delta_bytes_per_second"] is not None and
                  measure["disk_write_rate_delta_bytes_per_second"] >= THRESHOLDS["disk_write_bytes_per_second_delta"])
    elif fault == "DELAY":
        passed = measure["delay_p95_delta_ms"] is not None and measure["delay_p95_delta_ms"] >= THRESHOLDS["delay_p95_ms_delta"]
    elif fault == "LOSS":
        observed = measure["error_rate_delta_pp"] is not None and measure["error_rate_delta_pp"] >= THRESHOLDS["loss_error_rate_pp_delta"]
        confirmed = (bool(during.get("netem_confirmed")) and
                     measure["delay_p95_delta_ms"] is not None and
                     measure["delay_p95_delta_ms"] >= THRESHOLDS["loss_latency_p95_delta_ms"])
        passed = observed or confirmed
        measure["loss_netem_latency_gate"] = confirmed
    elif fault == "SHAM":
        enough_data = any(x is not None for x in measure.values())
        passed = enough_data and not any((measure["cpu_delta_cores"] is not None and measure["cpu_delta_cores"] >= .8,
                          measure["memory_delta_bytes"] is not None and measure["memory_delta_bytes"] >= 256 * 1024 * 1024,
                          measure["disk_write_rate_delta_bytes_per_second"] is not None and measure["disk_write_rate_delta_bytes_per_second"] >= 1024 * 1024,
                          measure["delay_p95_delta_ms"] is not None and measure["delay_p95_delta_ms"] >= 100,
                          measure["error_rate_delta_pp"] is not None and measure["error_rate_delta_pp"] >= 5))
    else:
        raise ValueError(f"unknown fault kind: {fault}")
    return {"fault": fault, "valid": bool(passed), "thresholds": THRESHOLDS, "measurements": measure}
