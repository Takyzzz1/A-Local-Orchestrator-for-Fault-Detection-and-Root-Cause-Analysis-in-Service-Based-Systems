"""Collect a sealed evaluation-only cohort for the independent audit."""
import json
import shutil
from collections import Counter
from datetime import datetime

import run_data_expansion_v3 as collector
from check_split_v2_collection_gate import probe
from collect_fresh_for_frozen_v2 import ORDER, RECIPES
from split_v2_sprint_common import DATASET, ROOT, RUNS, TZ, counts, finish, key, read, sha, status, write


def main():
    out = RUNS / "independent-test-fresh-2-v1"
    out.mkdir()
    for child in ("logs", "built", "checkpoints"):
        (out / child).mkdir()
    collector.OUT = out
    collector.SEED = 20261207
    collector.DEADLINE = datetime(2026, 12, 4, 22, tzinfo=TZ)
    ready = probe("kubectl", "--context", "kind-kind", "--request-timeout=5s", "get", "--raw=/readyz")
    nodes = probe("kubectl", "--context", "kind-kind", "--request-timeout=5s", "get", "nodes", "-o", "name")
    write(out / "launch.json", {"target": 500, "sandbox": ready, "nodes": nodes, "deadline": collector.DEADLINE.isoformat()})
    status("Independent audit fresh-2 collection started, 8 GB floor.")
    reason = None if ready["code"] == nodes["code"] == 0 and nodes["output"] == "node/kind-control-plane" else "SANDBOX_GATE_FAILED"
    accepted, failed, rows = [], [], []
    protected = set(read(DATASET / "report.json")["source_manifests_sha256"])
    prior = read(RUNS / "data-expansion-v3-eval-v1/report.json")
    protected.update(b["name"] for b in prior["bundles"])
    seen = set()
    failures = Counter()
    for ticket, family in enumerate(ORDER * 3, 1):
        if reason or len(rows) >= 500:
            break
        if failures[family] >= 2:
            continue
        free = shutil.disk_usage(ROOT).free
        reason = "DISK_STOP" if free < 8_000_000_000 else None
        if datetime.now(TZ) >= collector.DEADLINE:
            reason = reason or "DEADLINE"
        with (out / "disk-trace.csv").open("a", encoding="utf-8") as trace:
            trace.write(f"{datetime.now(TZ).isoformat()},{ticket},{family},{free},{reason or 'PASS'}\n")
        if reason:
            break
        if collector.next_version(family) in protected:
            raise ValueError("Protected bundle collision")
        meta, bundle, error = collector.collect(RECIPES[family], ticket, "test-fresh-2")
        if not error:
            try:
                if shutil.disk_usage(ROOT).free < 8_000_000_000:
                    raise RuntimeError("DISK_STOP before materialization")
                materialized = collector.materialize(bundle)
                keys = {key(r["group_id"]) for r, _ in materialized}
                ids = {(r["group_id"], r["target_entity_id"], r["prediction_time"]) for r, _ in materialized}
                if not materialized or seen & keys or len(ids) != len(materialized):
                    raise ValueError("Duplicate or empty bundle")
                seen.update(keys)
                meta["rows"] = len(materialized)
                rows.extend(materialized)
                accepted.append(meta)
            except (Exception, SystemExit) as exc:
                error = str(exc)
                if "DISK_STOP" in error:
                    reason = "DISK_STOP"
        if error:
            failures[family] += 1
            failed.append({**meta, "reason": error})
        collector.checkpoint(ticket, accepted, failed, {"test-fresh-2": len(rows)})
        print(ticket, family, len(rows), error or "PASS", flush=True)
    path = out / "test-fresh-2.jsonl"
    if shutil.disk_usage(ROOT).free >= 8_000_000_000:
        with path.open("x", encoding="utf-8") as stream:
            for history, proposal in rows:
                stream.write(json.dumps({"history": history, "proposal": proposal}, separators=(",", ":")) + "\n")
    write(out / "report.json", {"status": "LOCKED" if rows and path.exists() else "BLOCKED",
        "reason": reason or ("TARGET_REACHED" if len(rows) >= 500 else "RECIPES_EXHAUSTED"),
        "target": 500, "scope": "development proxy; unseen bundles; same scenario generator",
        "support": counts(rows), "bundles": accepted, "excluded": failed,
        "sealed_sha256": sha(path) if path.exists() else None})
    finish(out)
    status(f"Independent audit fresh-2 collection stopped at {len(rows)} rows; {reason or 'collection complete'}; sealed, never scored.")


if __name__ == "__main__":
    main()
