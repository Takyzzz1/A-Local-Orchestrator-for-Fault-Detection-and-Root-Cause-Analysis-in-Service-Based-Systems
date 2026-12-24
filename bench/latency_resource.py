#!/usr/bin/env python3
"""Measure latency and resource use from already captured dev telemetry snapshot files."""

import argparse
import json
import statistics
import time
import os
from pathlib import Path


def _rss_bytes():
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "snapshot",
        type=Path,
        help="directory containing existing CSV/JSON/Parquet/NPZ dev snapshot files",
    )
    ap.add_argument("--output", type=Path, default=Path("bench/a7_results.json"))
    args = ap.parse_args()
    files = [
        p
        for p in args.snapshot.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".csv", ".json", ".jsonl", ".parquet", ".npz", ".npy"}
    ]
    timings = []
    total = 0
    for p in files:
        t = time.perf_counter()
        data = p.read_bytes()
        timings.append((time.perf_counter() - t) * 1000)
        total += len(data)
    result = {
        "snapshot": str(args.snapshot.resolve()),
        "files": len(files),
        "bytes": total,
        "read_ms_median": statistics.median(timings) if timings else None,
        "read_ms_p90": sorted(timings)[max(0, int(0.9 * len(timings)) - 1)] if timings else None,
        "max_rss_bytes": _rss_bytes(),
        "scope": "development snapshot file-read benchmark; no model scoring",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
