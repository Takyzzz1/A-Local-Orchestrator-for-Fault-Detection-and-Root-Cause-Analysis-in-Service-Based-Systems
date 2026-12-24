import sys
import json
import time
import statistics
import cProfile
import pstats
import io
import psutil
import pathlib
import collections

ORIG = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ORIG / "src"))
from logrca import prompt_d

f = ORIG / "web/logrca-v3/prompt-d-fixtures/00b947602d1aac9fa82b4715.json"
d = json.loads(f.read_text(encoding="utf-8"))
proc = psutil.Process()


def rss_mb():
    return proc.memory_info().rss / 1048576


def pct(a, p):
    return sorted(a)[max(0, int((len(a) - 1) * p))]


out = []
for method in ("p1", "dense"):
    r0 = rss_mb()
    t = time.perf_counter()
    prompt_d.analyze(d, method)
    cold = (time.perf_counter() - t) * 1000
    rc = rss_mb()
    vals = []
    for _ in range(30):
        t = time.perf_counter()
        prompt_d.analyze(d, method)
        vals.append((time.perf_counter() - t) * 1000)
    rw = rss_mb()
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(10):
        prompt_d.analyze(d, method)
    pr.disable()
    stats = pstats.Stats(pr)
    rows = sorted(stats.stats.items(), key=lambda kv: kv[1][3], reverse=True)[:25]
    groups = collections.Counter()
    total = sum(v[3] for _, v in stats.stats.items())
    for (fn, line, name), (cc, nc, tt, ct, callers) in stats.stats.items():
        key = (fn + " " + name).lower()
        group = (
            "hash"
            if any(x in key for x in ("checked", "sha256", "hashlib"))
            else "checkpoint"
            if any(x in key for x in ("joblib", "pickle", "checkpoint"))
            else "inference"
            if any(
                x in key for x in ("predict", "forward", "torch", "frozen_logits", "frozen_sources")
            )
            else "other"
        )
        groups[group] += ct
    sio = io.StringIO()
    pstats.Stats(pr, stream=sio).sort_stats("cumulative").print_stats(25)
    out.append(
        {
            "method": method,
            "cold_ms": cold,
            "rss_before_mb": r0,
            "rss_after_cold_mb": rc,
            "warm_median_ms": statistics.median(vals),
            "warm_p95_ms": pct(vals, 0.95),
            "rss_after_warm_mb": rw,
            "profile_10_calls_total_s": total,
            "group_percent": {k: round(v / total * 100, 2) for k, v in groups.items()},
            "top25": sio.getvalue(),
        }
    )
print(json.dumps(out, indent=2))
