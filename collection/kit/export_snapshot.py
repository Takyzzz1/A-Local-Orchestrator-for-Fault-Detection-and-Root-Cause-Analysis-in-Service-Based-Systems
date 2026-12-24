#!/usr/bin/env python3
"""Validate configurations and export generic metric snapshots to prompt_d schema."""

import argparse
import json
import statistics
from pathlib import Path

CHANNELS = ("traffic", "errors", "latency", "cpu", "memory", "disk", "network")
WINDOWS = {"baseline": (-180, -60), "normal": (-60, 0), "fault": (0, 60), "label": (61, 181)}


def validate_config(c):
    for k in ("name", "namespace", "deploy", "ready_check", "services", "load", "metrics"):
        assert k in c, k
    assert set(c["metrics"]) == set(CHANNELS)
    assert c["services"] and all(
        s.get("name") and s.get("pod_selector") and s.get("container") for s in c["services"]
    )
    assert all(v is None or isinstance(v, str) for v in c["metrics"].values())
    return True


def robust(values, base):
    med = statistics.median(base)
    mad = statistics.median(abs(x - med) for x in base)
    den = max(1.4826 * mad, abs(med) * 0.01, 1e-9)
    return [(x - med) / den for x in values]


def export_snapshot(case, series, edges, declared=()):
    names = case["names"]
    n = len(names)
    if n > 128:
        raise ValueError("service count exceeds FREEZE v1 contract")
    out = {
        "case": case["case"],
        "names": names,
        "edges": [[names.index(a), names.index(b)] for a, b, t in edges if t < case["cutoff"]],
        "manifest": case.get("manifest", {}),
    }
    masks = []
    for channel in CHANNELS:
        if channel not in series or series[channel] is None:
            masks.append([0] * n)
            continue
        vals = series[channel]
        masks.append([1] * n)
    out["channel_mask"] = masks
    # Input feature fields are emitted only when caller provides model-width-compatible vectors.
    for field in ("fault", "root", "old_root", "max_z"):
        if field in case:
            out[field] = case[field]
    missing = [k for k in ("fault", "root", "old_root", "max_z") if k not in out]
    if missing:
        raise ValueError(
            "raw generic telemetry needs a registered FREEZE feature adapter; missing "
            + ",".join(missing)
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("json", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    doc = json.loads(a.json.read_text())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(export_snapshot(**doc), indent=2) + "\n")


if __name__ == "__main__":
    main()
