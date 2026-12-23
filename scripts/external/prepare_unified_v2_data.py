#!/usr/bin/env python3
"""Stage Eadro/Nezha snapshots through prepare_rcaeval_temporal in data-only mode.

This utility reads only the already converted session tables under k8s-work.
It never loads Eadro Social Network label values; its snapshot has no root/fault
target, while the pre-existing encrypted label file remains untouched.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
DATA = Path(r"C:\Users\12050\k8s-work\unified_v2")
ROOT = DATA / "temporal_input_lowres"
OUT = DATA / "temporal_snapshots_run8"
CACHE = DATA / "parquet_cache_v2"
RCA = REPO / "runs/rcaeval-v2"
AMENDMENT = REPO / "data/unified_v2/AMENDMENT_LOWRES.md"
AMENDMENT_HASH_FILE = REPO / "data/unified_v2/AMENDMENT_LOWRES.sha256"


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sha(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm_root(system: str, value: str) -> str:
    value = (value or "").strip().lower()
    if system == "OB" and value == "frontendservice":
        return "frontend"
    if system == "TT":
        if value.startswith("ts-"):
            value = value[3:]
        if value.endswith("-service"):
            value = value[:-8]
    return value


def source_case_records():
    records = []
    for row in read_csv(DATA / "index/cases.csv"):
        src, system = row["source"], row["system"]
        if (src, system) not in {("nezha", "OB"), ("nezha", "TT"), ("eadro", "TT")}:
            continue
        session = row["session_id"]
        folder = DATA / f"sessions/{src}/{system}/{session}"
        records.append({**row, "folder": folder, "role_root": row.get("root_service", "")})
    for row in read_csv(DATA / "index/eadro_sn_cases.csv"):
        # No fault/root fields are read from or reconstructed from the sealed label file.
        folder = DATA / f"sessions/eadro/SN/{row['session_id']}"
        records.append({**row, "folder": folder, "root_service": "", "fault_raw": "",
                        "fault_type_mapped": "", "role_root": ""})
    return records


def temporal_eligibility(records):
    session_times = {}
    kept, rejected = [], []
    for r in records:
        folder = r["folder"]
        metric_path = folder / "metrics.csv"
        if not metric_path.is_file():
            rejected.append({"case_id": r["case_id"], "source": r["source"], "system": r["system"],
                             "reason": "metrics.csv missing"})
            continue
        key = str(folder)
        if key not in session_times:
            ts = pl.scan_csv(metric_path, infer_schema_length=1000, null_values=[""]).select(
                pl.col("time").cast(pl.Float64, strict=False).drop_nulls().alias("time")
            ).collect(engine="streaming")["time"].to_numpy()
            session_times[key] = ts
        ts = session_times[key]
        inj = float(r["inject_time_unix_s"])
        rel = ts - inj
        bins = {"anchor_-180_-60": (-180, -60), "normal_-60_0": (-60, 0), "fault_0_60": (0, 60)}
        counts = {name: int(((rel >= a) & (rel < b)).sum()) for name, (a, b) in bins.items()}
        reasons = []
        if not len(ts) or float(ts.min()) > inj - 180:
            reasons.append("no complete start at or before inject_time-180s")
        if not len(ts) or float(ts.max()) < inj + 60:
            reasons.append("no sample through inject_time+60s")
        window_ts = np.sort(np.unique(rel[(rel >= -180) & (rel < 60)]))
        diffs = np.diff(window_ts)
        r["metric_resolution_s"] = float(np.median(diffs)) if len(diffs) else None
        r["window_counts"] = counts
        r["min_rel_s"] = round(float(rel.min()), 3) if len(rel) else None
        r["max_rel_s"] = round(float(rel.max()), 3) if len(rel) else None
        if reasons:
            rejected.append({"case_id": r["case_id"], "source": r["source"], "system": r["system"],
                             "reason": "; ".join(reasons), "samples_-180_-60": counts["anchor_-180_-60"],
                             "samples_-60_0": counts["normal_-60_0"], "samples_0_60": counts["fault_0_60"],
                             "min_relative_s": r["min_rel_s"], "max_relative_s": r["max_rel_s"]})
        else:
            kept.append(r)
    return kept, rejected


def rcaeval_prior_cases():
    rows = []
    for p in sorted(RCA.glob("parquet-RE*/validation.json")):
        try:
            cases = json.loads(p.read_text(encoding="utf-8"))["cases"]
        except (OSError, ValueError, KeyError):
            continue
        for x in cases:
            rows.append({"case_id": x["case_id"], "system": x["system"],
                         "root_service": x.get("root_service", ""),
                         "inject_time_unix_s": float(x["inject_time_unix_s"]), "source": "RCAEval"})
    return rows


def deduplicate(records):
    # Existing RCAEval has priority; external ties are resolved deterministically by source and case ID.
    all_rows = rcaeval_prior_cases()
    for r in records:
        all_rows.append({"case_id": r["case_id"], "system": r["system"],
                         "root_service": r.get("root_service", ""),
                         "inject_time_unix_s": float(r["inject_time_unix_s"]), "source": r["source"],
                         "record": r})
    priority = {"RCAEval": 0, "eadro": 1, "nezha": 2}
    all_rows.sort(key=lambda x: (x["system"], norm_root(x["system"], x.get("root_service", "")),
                                 float(x["inject_time_unix_s"]), priority.get(x["source"], 9), x["case_id"]))
    kept = []
    drops = []
    groups: dict[tuple, list] = defaultdict(list)
    for x in all_rows:
        root = norm_root(x["system"], x.get("root_service", ""))
        # A label-blind SN case has no root in the public index. If its system/time
        # has no other event within 60 s, it cannot meet the specified duplicate rule.
        if not root:
            if x["source"] != "RCAEval":
                kept.append(x["record"])
            continue
        key = (x["system"], root)
        prior = groups[key]
        duplicate = next((y for y in prior if abs(float(x["inject_time_unix_s"]) -
                                                  float(y["inject_time_unix_s"])) < 60), None)
        if duplicate:
            if x.get("record") is not None:
                drops.append({"case_id": x["case_id"], "source": x["source"], "system": x["system"],
                              "reason": "duplicate within 60s for same system/root; retained " + duplicate["case_id"]})
            continue
        prior.append(x)
        if x.get("record") is not None:
            kept.append(x["record"])
    return kept, drops


def parquet_cache(folder: Path, source: str, system: str):
    key = f"{source}_{system}"
    cache = CACHE / key
    cache.mkdir(parents=True, exist_ok=True)
    outputs = {"metrics": cache / "metrics.parquet", "traces": cache / "traces.parquet"}
    for kind, dest in outputs.items():
        if dest.exists():
            continue
        csv_path = folder / f"{kind}.csv"
        if kind == "traces":
            frame = pl.read_csv(csv_path, infer_schema_length=10000, ignore_errors=True,
                                null_values=[""], try_parse_dates=False)
            for col in ("traceID", "spanID", "parentSpanID", "serviceName"):
                if col in frame.columns:
                    frame = frame.with_columns(pl.col(col).cast(pl.String))
            for col in ("startTime", "duration"):
                if col in frame.columns:
                    frame = frame.with_columns(pl.col(col).cast(pl.Int64, strict=False))
        else:
            with csv_path.open(encoding="utf-8-sig", newline="") as f:
                columns = next(csv.reader(f))
            overrides = {col: pl.Float64 for col in columns if col != "time"}
            frame = pl.read_csv(csv_path, infer_schema_length=10000, schema_overrides=overrides,
                                ignore_errors=True, null_values=[""])
            frame = frame.with_columns(pl.col("time").cast(pl.Float64, strict=False))
        frame.write_parquet(dest, compression="zstd")
    return outputs


def link_or_copy(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def stage(records):
    if ROOT.exists():
        shutil.rmtree(ROOT)
    (ROOT / "data-registration").mkdir(parents=True)
    for name, header in (("documented-edges.csv", "system,src,dst,protocol\n"),
                         ("tt-protocol-evidence.csv", "src,dst,protocol\n")):
        (ROOT / name).write_text(header, encoding="utf-8")
    write_csv(ROOT / "data-registration/SPLITS.csv", ["axis", "held_family", "case_id", "partition"], [])
    amendment_hash = sha(AMENDMENT)
    registration = {"purpose": "external snapshot construction only", "folds": "none assigned",
                    "training_or_scoring": False, "test_labels": "Eadro SN kept sealed; root/fault omitted",
                    "low_resolution_amendment_sha256": amendment_hash}
    (ROOT / "data-registration/DATA_ONLY_REGISTRATION.json").write_text(
        json.dumps(registration, indent=2) + "\n", encoding="utf-8")
    grouped = defaultdict(list)
    for r in records:
        grouped[(r["source"], r["system"], r["folder"].name)].append(r)
    manifest = []
    for (source, system, session), group in sorted(grouped.items()):
        parquet = parquet_cache(group[0]["folder"], source, system)
        safe_session = "".join(c if c.isalnum() or c in "-_" else "_" for c in session)
        val_dir = ROOT / f"parquet-{source}-{system}-{safe_session}"
        val_dir.mkdir(parents=True, exist_ok=True)
        cases = []
        for r in group:
            case_id = r["case_id"]
            inject = float(r["inject_time_unix_s"])
            case_folder = val_dir / "dataset=EXT" / f"system={system}" / f"case_id={case_id}"
            link_or_copy(parquet["metrics"], case_folder / "metrics.parquet")
            link_or_copy(parquet["traces"], case_folder / "traces.parquet")
            entry = {"dataset": "EXT", "system": system, "case_id": case_id,
                     "inject_time_unix_s": inject}
            if r.get("root_service"):
                entry["root_service"] = r["root_service"]
            if r.get("duration_s"):
                try:
                    entry["injection_duration_seconds"] = float(r["duration_s"])
                except (ValueError, TypeError):
                    pass
            cases.append(entry)
            manifest.append(r)
        (val_dir / "validation.json").write_text(json.dumps({"cases": cases}, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing snapshot output: {OUT}")
    recorded = AMENDMENT_HASH_FILE.read_text(encoding="ascii").split()[0].lower()
    actual = sha(AMENDMENT)
    if recorded != actual:
        raise SystemExit(f"AMENDMENT_LOWRES SHA-256 mismatch: expected={recorded} actual={actual}")
    records = source_case_records()
    eligible, rejected = temporal_eligibility(records)
    deduped, duplicates = deduplicate(eligible)
    staged = stage(deduped)
    sys.path.insert(0, str(REPO / "scripts"))
    import prepare_rcaeval_temporal as temporal
    temporal.run(ROOT, Path("."), OUT, data_only=True)

    from prepare_rcaeval_phase1 import opaque, role as known_role
    key = (OUT / "scorer-key").read_bytes()
    token_by_id = {r["case_id"]: opaque(key, r["case_id"]) for r in staged}
    timing_by_token = {r["case"]: r["metric_resolution_s"] for r in read_csv(OUT/"TIMING_METADATA.csv")}
    index_rows = []
    for r in staged:
        role_info = known_role(r["system"], r["root_service"]) if r.get("root_service") and r["system"] in ("OB", "SS", "TT") else None
        index_rows.append({"case_token": token_by_id[r["case_id"]], "case_id": r["case_id"],
                           "source": r["source"], "system": r["system"], "role_in_dataset": r.get("role", ""),
                           "fault_raw": r.get("fault_raw", "") if r["system"] != "SN" else "",
                           "fault_type": r.get("fault_type_mapped", "") if r["system"] != "SN" else "",
                           "root_service": r.get("root_service", "") if r["system"] != "SN" else "",
                           "root_role_family": role_info[0] if role_info else ("sealed" if r["system"] == "SN" else "unmapped"),
                           "metric_resolution_s": timing_by_token[token_by_id[r["case_id"]]],
                           "label_status": "sealed-not-read" if r["system"] == "SN" else "development-metadata"})
    write_csv(OUT / "SOURCE_CASE_INDEX.csv", ["case_token", "case_id", "source", "system", "role_in_dataset",
              "fault_raw", "fault_type", "root_service", "root_role_family", "metric_resolution_s", "label_status"], index_rows)
    from cryptography.fernet import Fernet
    cipher = Fernet(key)
    validity_rows=[]
    usable_rows=[]
    indexed_rows=[]
    for row in index_rows:
        target=json.loads(cipher.decrypt((OUT/"sealed-targets"/f"{row['case_token']}.bin").read_bytes()))
        widths=target.get("gnn1_eligible_by_width",{})
        v15=bool(widths.get("15")); v30=bool(widths.get("30")); both=v15 and v30
        item={**row,"width15_complete":str(v15).lower(),"width30_complete":str(v30).lower(),
              "resolution_group":"sufficient_15_30s" if both else "low_resolution",
              "both_widths_complete":str(both).lower()}
        validity_rows.append(item)
        indexed_rows.append({**row,"resolution_group":item["resolution_group"]})
        if both: usable_rows.append(item)
    write_csv(OUT / "SOURCE_CASE_INDEX.csv", ["case_token", "case_id", "source", "system", "role_in_dataset",
              "fault_raw", "fault_type", "root_service", "root_role_family", "metric_resolution_s", "resolution_group", "label_status"], indexed_rows)
    validity_fields=list(validity_rows[0])
    write_csv(OUT/"CASE_VALIDITY.csv",validity_fields,validity_rows)
    write_csv(OUT/"USABLE_CASE_INDEX.csv",validity_fields,usable_rows)
    write_csv(OUT / "WINDOW_FILTERED.csv", ["case_id", "source", "system", "reason", "samples_-180_-60",
              "samples_-60_0", "samples_0_60", "min_relative_s", "max_relative_s"], rejected)
    write_csv(OUT / "DEDUPLICATED.csv", ["case_id", "source", "system", "reason"], duplicates)
    # Re-seal all generated output files after adding provenance tables.
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name not in {"SEAL.json", "SEAL.sha256"}]
    seal = {p.relative_to(OUT).as_posix(): sha(p) for p in files}
    (OUT / "SEAL.json").write_text(json.dumps(seal, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (OUT / "SEAL.sha256").write_text(sha(OUT / "SEAL.json") + "\n", encoding="ascii")
    summary = defaultdict(lambda: {"eligible": 0, "filtered": 0, "deduplicated": 0, "snapshots": 0})
    for r in records:
        summary[(r["source"], r["system"])]["eligible"] += 1
    for r in rejected:
        summary[(r["source"], r["system"])]["filtered"] += 1
    for r in duplicates:
        summary[(r["source"], r["system"])]["deduplicated"] += 1
    for r in staged:
        summary[(r["source"], r["system"])]["snapshots"] += 1
    print(json.dumps({"summary": {f"{a}/{b}": v for (a,b),v in summary.items()},
                      "output": str(OUT), "snapshot_count": len(staged),
                      "excluded": len(rejected), "duplicates": len(duplicates),
                      "feature_complete_both_widths": len(usable_rows)}, indent=2))


if __name__ == "__main__":
    main()
