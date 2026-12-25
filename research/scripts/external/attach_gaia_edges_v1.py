"""Attach one-pass v1 GAIA trace edges to metric-only external snapshots."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/external-eval-v1/continuous-conversion-20261216-final"
TRACE = ROOT / "runs/external-eval-v1/gaia-trace-attempt-20261216/TRACE_DEPENDENCIES.json"
WHITELIST = ROOT / "runs/external-eval-v1/metadata-whitelist-v2/inject_time_whitelist.json"
OUT = ROOT / "runs/external-eval-v1/continuous-conversion-20261216-final-trace"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if OUT.exists():
        raise RuntimeError(f"refuse overwrite: {OUT}")
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    from logrca import prompt_d
    from run_rcaeval_nested_dev import bfs
    from run_rcaeval_phase_a_followup import PROTOCOLS

    raw_manifest = json.loads((SOURCE / "CONVERSION_MANIFEST.json").read_text(encoding="utf-8"))
    trace_dependencies = json.loads(TRACE.read_text(encoding="utf-8"))
    allowed_times = {
        row["case_token"]: float(row["inject_time_unix_s"])
        for row in json.loads(WHITELIST.read_text(encoding="utf-8"))["records"]
        if row.get("system") == "MicroSS"
    }
    shutil.copytree(SOURCE / "snapshots", OUT / "snapshots")
    case_rows = raw_manifest["cases"]
    attached_cases = edge_total = dropped_names = 0
    for row in case_rows:
        if row.get("source") != "GAIA" or row.get("status") != "ok":
            continue
        token = row["case_token"]
        time = allowed_times.get(token)
        if time is None:
            raise RuntimeError("successful GAIA case has no whitelisted injection time")
        deps = trace_dependencies.get(token, [])
        if not deps:
            row["has_trace"] = False
            row["n_graph_edges"] = 0
            continue
        path = OUT / "snapshots" / row["snapshot"]
        doc = json.loads(path.read_text(encoding="utf-8"))
        names = doc["names"]
        ids = {name: i for i, name in enumerate(names)}
        edges = set()
        protocol = np.zeros((len(names), 2 * len(PROTOCOLS)), dtype=float)
        for dep in deps:
            caller, callee = dep["caller"], dep["callee"]
            # edges_before emits timestamps in the trace parquet's unit: Unix microseconds.
            stamp = float(dep["time"]) / 1_000_000.0
            if not stamp < time or caller not in ids or callee not in ids or caller == callee:
                dropped_names += 1
                continue
            a, b = ids[caller], ids[callee]
            edges.add((a, b))
            unknown = len(PROTOCOLS) - 1
            protocol[b, unknown] = 1
            protocol[a, unknown + len(PROTOCOLS)] = 1
        edge_list = sorted(edges)
        n = len(names)
        indegree = np.bincount([b for _, b in edge_list], minlength=n)
        outdegree = np.bincount([a for a, _ in edge_list], minlength=n)
        degree = np.column_stack((indegree, outdegree))
        entries = np.flatnonzero((indegree == 0) & (outdegree > 0))
        distance = (
            np.min([bfs(edge_list, n, int(i)) for i in entries], axis=0)
            if len(entries) else np.full(n, n + 1)
        )
        old = np.asarray(doc["old_root"], dtype=float)
        if old.shape != (n, 25 + 2 * len(PROTOCOLS)):
            raise RuntimeError(f"unexpected frozen RF feature shape for {token}: {old.shape}")
        rebuilt = np.column_stack((old[:, :22], degree, distance, protocol))
        if rebuilt.shape != old.shape:
            raise RuntimeError("graph feature width changed")
        doc["edges"] = [list(x) for x in edge_list]
        doc["old_root"] = rebuilt.tolist()
        prompt_d.validate(doc)
        path.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        row["has_trace"] = bool(edge_list)
        row["n_graph_edges"] = len(edge_list)
        row["snapshot_sha256"] = sha(path)
        attached_cases += bool(edge_list)
        edge_total += len(edge_list)

    dry = []
    for row in case_rows:
        if row.get("source") != "GAIA" or row.get("status") != "ok":
            continue
        if len(dry) >= 3:
            break
        doc = json.loads((OUT / "snapshots" / row["snapshot"]).read_text(encoding="utf-8"))
        try:
            result = prompt_d.analyze(doc, method="p1")
            dry.append({"source": "GAIA", "case_token": row["case_token"], "status": "ok",
                        "stages": {k: v.get("status", "ok") for k, v in result.get("stages", {}).items()}})
        except Exception as exc:
            dry.append({"source": "GAIA", "case_token": row["case_token"], "status": "error",
                        "error_type": type(exc).__name__})

    raw_manifest["cases"] = case_rows
    raw_manifest["dry_inference"] = dry
    raw_manifest["gaia_trace_attempt_sha256"] = sha(TRACE)
    raw_manifest["trace_unit_normalization"] = "edges_before output microseconds divided by 1e6 to Unix seconds for snapshot contract"
    manifest_path = OUT / "CONVERSION_MANIFEST.json"
    manifest_path.write_text(json.dumps(raw_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_hash = sha(manifest_path)
    manifest_path.with_suffix(manifest_path.suffix + ".sha256").write_text(
        f"{manifest_hash}  {manifest_path.name}\n", encoding="ascii")
    summary = {
        "counts": {source: {status: sum(1 for r in case_rows if r.get("source") == source and r.get("status") == status)
                            for status in ("ok", "missing_telemetry")} for source in ("Nezha", "GAIA")},
        "gaia_cases_with_trace_edges": attached_cases,
        "gaia_edges_attached": edge_total,
        "trace_dependencies_dropped_by_candidate_or_cutoff": dropped_names,
        "dry_inference": dry,
        "manifest_sha256": manifest_hash,
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
