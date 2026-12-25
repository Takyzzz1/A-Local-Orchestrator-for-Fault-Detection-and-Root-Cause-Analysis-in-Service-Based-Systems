"""Collect a bundle-disjoint evaluation cohort without changing the v2 training set."""
import csv
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import run_data_expansion_v3 as collector
from check_split_v2_collection_gate import probe
from split_v2_sprint_common import DATASET, ROOT, RUNS, TZ, counts, finish, key, read, sha, status, write

OUT = RUNS / "data-expansion-v3-eval-v1"
TRACE = RUNS / "data-expansion-v2/disk-trace.csv"
DEADLINE = datetime(2026, 12, 4, 9, tzinfo=TZ)
MIN_FREE = 6_000_000_000
TARGET = 600
RECIPES = {r[0]: r for r in collector.RECIPES}
ORDER = (
    "tls-dynamic-history", "cronjob-dynamic-history", "route-dynamic-history",
    "storage-dynamic-history", "mount-dynamic-history", "controller-dynamic-history",
    "joint-hpa-namespace-telemetry", "joint-topology-telemetry", "config-dynamic-history",
    "access-dynamic-history", "deployment-entity-history-sandbox", "pod-entity-history-sandbox",
    "tls-dynamic-history", "route-dynamic-history",
)


def disk_guard(ticket, family):
    n = shutil.disk_usage(ROOT).free
    new = not TRACE.exists()
    with TRACE.open("a", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream)
        if new:
            w.writerow(["time", "run", "ticket", "family", "drive", "free_bytes", "threshold_bytes", "decision"])
        w.writerow([datetime.now(TZ).isoformat(), OUT.name, ticket, family, ROOT.drive,
                    n, MIN_FREE, "DISK_STOP" if n < MIN_FREE else "PASS"])
    if n < MIN_FREE:
        return "DISK_STOP"
    return "DEADLINE" if datetime.now(TZ) >= DEADLINE else None


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    collector.OUT = OUT
    collector.DEADLINE = DEADLINE
    collector.SEED = 2026120601
    OUT.mkdir()
    for name in ("logs", "built", "checkpoints"):
        (OUT / name).mkdir()
    ready = probe("kubectl", "--context", "kind-kind", "--request-timeout=5s", "get", "--raw=/readyz")
    nodes = probe("kubectl", "--context", "kind-kind", "--request-timeout=5s", "get", "nodes", "-o", "name")
    write(OUT / "launch.json", {"sandbox": ready, "nodes": nodes, "deadline": DEADLINE.isoformat(),
                               "seed_base": collector.SEED, "target_new_rows": TARGET})
    reason = disk_guard(0, "startup")
    if not reason and (ready["code"] != 0 or nodes["output"] != "node/kind-control-plane"):
        reason = "SANDBOX_GATE_FAILED"
    status(f"A-fresh START · 600+ dòng mới chỉ để đánh giá, cổng {reason or 'PASS'}, ngưỡng 6 GB.")
    used = set()
    data = {s: [] for s in ("test-fresh", "validation-new")}
    meta, failures = [], []
    bad = Counter()
    expected = {}
    assigned = {}
    sizes = Counter()
    ticket = ckpt = 0
    cadence = time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as workers:
        while not reason and sum(sizes.values()) < TARGET:
            gained = 0
            for start in range(0, len(ORDER), 3):
                jobs = []
                virtual = sizes.copy()
                for family in ORDER[start:start+3]:
                    if bad[family] >= 2:
                        continue
                    ticket += 1
                    reason = disk_guard(ticket, family)
                    if reason:
                        break
                    size = expected.get(family, 30)
                    sides = ("test-fresh", "validation-new")
                    total = sum(virtual.values()) + size
                    missing_side = [s for s in sides if s not in assigned.get(family, set())]
                    split = min(missing_side or sides, key=lambda s:
                                abs(virtual["test-fresh"] + (size if s == "test-fresh" else 0) - .6 * total))
                    virtual[split] += size
                    jobs.append(workers.submit(collector.collect, RECIPES[family], ticket, split))
                for job in jobs:
                    m, bundle, error = job.result()
                    if not error:
                        try:
                            rows = collector.materialize(bundle)
                            keys = {key(r["group_id"]) for r, _ in rows}
                            ids = {(r["group_id"], r["target_entity_id"], r["prediction_time"]) for r, _ in rows}
                            if not rows or len(ids) != len(rows) or keys & used:
                                raise ValueError("Empty or overlapping bundle")
                            used.update(keys)
                            side, family = m["split"], m["family"]
                            m["rows"] = expected[family] = len(rows)
                            m["derived_sha256"] = {
                                n: sha(OUT / "built" / bundle.name / n)
                                for n in ("entity-histories.jsonl", "label-review.csv", "report.json")
                            }
                            data[side].extend(rows)
                            sizes[side] += len(rows)
                            assigned.setdefault(family, set()).add(side)
                            gained += len(rows)
                            meta.append(m)
                        except (Exception, SystemExit) as exc:
                            error = f"Entire bundle excluded: {exc}"
                    if error:
                        bad[m["family"]] += 1
                        failures.append({**m, "reason": error})
                    with (OUT / "events.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({**m, "error": error}) + "\n")
                    print(m["name"], m.get("rows", 0), m["split"], error or "validated", flush=True)
                if time.monotonic() - cadence >= 7200:
                    ckpt += 1
                    collector.checkpoint(ckpt, meta, failures, sizes)
                    cadence = time.monotonic()
                if reason or sum(sizes.values()) >= TARGET:
                    break
            if not gained:
                reason = reason or "NO_VALID_BUNDLE_IN_CYCLE"
    collector.checkpoint(ckpt+1, meta, failures, sizes)
    stats = {s: counts(rows) for s, rows in data.items()}
    classes = sorted(read(DATASET / "report.json")["classes"])
    for s, rows in data.items():
        with (OUT / f"{s}.jsonl").open("x", encoding="utf-8") as stream:
            for r, a in rows:
                stream.write(json.dumps({"history": r, "proposal": a}, separators=(",", ":")) + "\n")
    with (OUT / "splits.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["key", "bundle", "evaluation_split"])
        writer.writerows(sorted({(key(r["group_id"]), r["source_bundle"], s)
                                for s, rows in data.items() for r, _ in rows}))
    reason = reason or "TARGET_REACHED"
    write(OUT / "report.json", {
        "status": "DATA FREEZE", "scope": "development proxy; same scenario generator",
        "reason": reason, "new_rows": sum(sizes.values()), "original_rows": 1400,
        "training_rows_added": 0, "test_fresh_opened_at_freeze": False, "split_counts": stats,
        "below_3": {s: [name for name in classes if d["classes"].get(name, 0) < 3] for s,d in stats.items()},
        "bundles": meta, "excluded": failures, "files": {s: sha(OUT / f"{s}.jsonl") for s in data},
    })
    finish(OUT)
    status(f"A-fresh DATA FREEZE · {sum(sizes.values())} mới, {len(meta)} bundle; {reason}; Train +0.")


if __name__ == "__main__":
    main()
