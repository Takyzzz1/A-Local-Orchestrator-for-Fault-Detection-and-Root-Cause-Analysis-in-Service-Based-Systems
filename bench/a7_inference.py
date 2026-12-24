#!/usr/bin/env python
"""Read-only inference benchmark using the original repo's prompt_d adapter."""

import json
import os
import pathlib
import statistics
import sys
import time
import tracemalloc

ORIG = pathlib.Path(os.environ["LOGRCA_ORIG"])
OUT = pathlib.Path(os.environ["LOGRCA_BENCH_OUT"])
sys.path.insert(0, str(ORIG / "src"))
from logrca import prompt_d

fixture = json.loads(
    (ORIG / "web/logrca-v3/prompt-d-fixtures/00b947602d1aac9fa82b4715.json").read_text(
        encoding="utf-8"
    )
)


# Model contract explicitly caps catalog at 128. Keep native frozen feature widths.
def expand(n):
    d = json.loads(json.dumps(fixture))
    old = len(d["names"])
    if n > 128:
        raise ValueError("prompt_d MAX_NODES=128")
    d["names"] = [f"svc-{i:03d}" for i in range(n)]
    d["edges"] = [[i, i + 1] for i in range(n - 1)]
    for key in ("fault", "root", "old_root", "max_z"):
        v = d[key]
        if key == "fault":
            import numpy as np

            a = np.asarray(v, dtype="float32")
            d[key] = np.resize(a, (2, n, a.shape[2])).tolist()
        elif key == "max_z":
            d[key] = [float(v[i % old]) for i in range(n)]
        else:
            import numpy as np

            a = np.asarray(v, dtype="float32")
            d[key] = np.resize(a, (n, a.shape[1])).tolist()
    d["manifest"] = {name: {} for name in d["names"]}
    return d


def quant(xs, q):
    return sorted(xs)[max(0, __import__("math").ceil(q * len(xs)) - 1)]


res = {
    "machine": {
        "platform": sys.platform,
        "python": sys.version,
        "processor": __import__("platform").processor(),
        "logical_cpus": os.cpu_count(),
    },
    "adapter": str(ORIG / "src/logrca/prompt_d.py"),
    "fixture": str(ORIG / "web/logrca-v3/prompt-d-fixtures/00b947602d1aac9fa82b4715.json"),
    "runs_per_configuration": 30,
    "limitations": "MAX_NODES=128; raw logs/spans are not accepted by analyze schema; build-snapshot stage is synthetic serialization only.",
    "results": [],
}
for n in (10, 32, 64, 128):
    for scale in (1, 10, 100):
        doc = expand(n)
        doc["synthetic_scale"] = scale
        # Snapshot construction measured as in-memory JSON serialization, independent of inference.
        build = []
        for _ in range(30):
            t = time.perf_counter()
            raw = json.dumps(doc, separators=(",", ":")).encode()
            build.append((time.perf_counter() - t) * 1000)
        for method in ("p1", "dense"):
            wall = []
            cpu = []
            rss = []
            for _ in range(30):
                tracemalloc.start()
                c0 = time.process_time()
                t = time.perf_counter()
                out = prompt_d.analyze(doc, method=method)
                wall.append((time.perf_counter() - t) * 1000)
                cpu.append((time.process_time() - c0) * 1000)
                rss.append(tracemalloc.get_traced_memory()[1])
                tracemalloc.stop()
                if out.get("stages", {}).get("root", {}).get("status") == "degraded":
                    raise RuntimeError(f"{method} degraded")
            res["results"].append(
                {
                    "services": n,
                    "scale": scale,
                    "method": method,
                    "runs": 30,
                    "snapshot_build_ms_median": statistics.median(build),
                    "snapshot_build_ms_p95": quant(build, 0.95),
                    "feature_stage_ms": "not independently exposed by analyze(); included in adapter wall/CPU time",
                    "inference_and_adapter_ms_median": statistics.median(wall),
                    "inference_and_adapter_ms_p95": quant(wall, 0.95),
                    "cpu_ms_median": statistics.median(cpu),
                    "peak_rss_bytes_max": max(rss),
                }
            )
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "a7_inference_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
print(json.dumps(res, indent=2))
