#!/usr/bin/env python3
"""Create filtered, resealed data-only snapshots using injection times only.

The ID adapters reproduce existing opaque IDs. The overlap decision receives
only (case_id, injection_time) pairs and never reads sealed outcome labels.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from prepare_rcaeval_phase1 import opaque

WORK = Path(r"C:\Users\12050\k8s-work\unified_v2")
GAIA_SRC = WORK / "testb_gaia_otel_utc8_run2"
GAIA_OUT = WORK / "testb_gaia_otel_utc8_overlap_run1"
GAIA_LABELS = Path(r"C:\Users\12050\k8s-work\external\gaia-micross\testb_seal_utc8_run2")
GAIA_LABELS_OUT = Path(r"C:\Users\12050\k8s-work\external\gaia-micross\testb_seal_utc8_overlap_run1")
GAIA_KEY = Path(r"C:\Users\12050\k8s-work\keys\gaia_testb_utc8_run2_fernet.key")
GAIA_RAW = Path(r"C:\Users\12050\k8s-work\external\gaia-micross\extracted_run2\MicroSS")
GAIA_CONVERTER = REPO / "scripts/external/convert_gaia_micross_testb_utc8.py"
EADRO_SRC = WORK / "temporal_snapshots_run8"
EADRO_OUT = WORK / "temporal_snapshots_overlap_run1"
EADRO_CASES = Path(r"C:\Users\12050\k8s-work\external\eadro_cases.csv")

AMENDMENT = REPO / "data/unified_v2/AMENDMENT_GAIA_OVERLAP.md"
AMENDMENT_SHA_FILE = REPO / "data/unified_v2/AMENDMENT_GAIA_OVERLAP.sha256"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def check_tree_manifest(root: Path, manifest_name: str, hash_name: str | None = None) -> None:
    manifest = json.loads((root / manifest_name).read_text(encoding="utf-8"))
    missing, bad = [], []
    for rel, expected in manifest.items():
        p = root / Path(rel)
        if not p.is_file():
            missing.append(rel)
        elif sha(p).lower() != expected.lower():
            bad.append(rel)
    if missing or bad:
        raise RuntimeError(f"input manifest invalid: missing={len(missing)} mismatched={len(bad)}")
    if hash_name:
        expected = (root / hash_name).read_text(encoding="ascii").strip().lower()
        if sha(root / manifest_name).lower() != expected:
            raise RuntimeError("input seal digest does not match its sidecar")


def timestamp_only_exclusions(pairs: list[tuple[str, float]]) -> set[str]:
    """Closed-window predicate: another injection in [t-180, t+181]."""
    ordered = sorted((float(t), cid) for cid, t in pairs)
    dropped: set[str] = set()
    for i, (t, cid) in enumerate(ordered):
        j = i - 1
        while j >= 0 and ordered[j][0] >= t - 180:
            if ordered[j][1] != cid:
                dropped.add(cid)
                break
            j -= 1
        if cid in dropped:
            continue
        j = i + 1
        while j < len(ordered) and ordered[j][0] <= t + 181:
            if ordered[j][1] != cid:
                dropped.add(cid)
                break
            j += 1
    return dropped


def gaia_case_times() -> tuple[dict[str, float], dict[str, str]]:
    """Return existing public case token -> time and public token -> label-file token.

    Raw root/fault strings are used only to reproduce the deterministic opaque
    ID created by the already-frozen conversion; they are not passed to the
    timestamp-only exclusion predicate and never written to output.
    """
    spec = importlib.util.spec_from_file_location("gaia_converter_for_ids", GAIA_CONVERTER)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the frozen GAIA ID adapter")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    input_key = GAIA_KEY.read_bytes()
    scorer_key = (GAIA_SRC / "temporal_snapshots" / "scorer-key").read_bytes()
    times: dict[str, float] = {}
    input_by_public: dict[str, str] = {}
    for e in module.events_from_run():
        input_token = hashlib.sha256(
            input_key + b"|" + f"{e['source']}|{e['root']}|{e['fault']}|{e['t']:.6f}".encode()
        ).hexdigest()[:24]
        public_id = opaque(scorer_key, input_token)
        times[public_id] = float(e["t"])
        input_by_public[public_id] = input_token
    return times, input_by_public


def eadro_sn_case_times() -> dict[str, float]:
    """Read only source/folder/case ID and injection timestamp columns."""
    by_folder: dict[str, list[tuple[float, str]]] = defaultdict(list)
    with EADRO_CASES.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"source", "folder", "case_id", "fault_time_unix_s"}
        if not required.issubset(reader.fieldnames or []):
            raise RuntimeError("Eadro injection-time index schema is incomplete")
        for row in reader:
            if row["source"] != "Eadro-SN":
                continue
            # The row's case ID is a within-session ordinal; the timestamp is
            # the sole selection signal. No root/fault columns are accessed.
            by_folder[row["folder"]].append((float(row["fault_time_unix_s"]), row["case_id"]))
    result: dict[str, float] = {}
    for folder, items in by_folder.items():
        items.sort()
        session = folder.replace("-", "").replace("T", "t")
        for ordinal, (t, _source_case_id) in enumerate(items, 1):
            result[f"eadro_sn_{session}_{ordinal:02d}"] = t
    return result


def remove_case_files(snapshot: Path, ids: set[str]) -> None:
    for dirname in ("graphs", "inputs", "gnn1-inputs", "sealed-targets"):
        folder = snapshot / dirname
        if not folder.exists():
            continue
        for cid in ids:
            for suffix in (".json", ".bin"):
                p = folder / f"{cid}{suffix}"
                if p.exists():
                    p.unlink()
    for p in snapshot.rglob("case_id=*"):
        if p.is_dir() and p.name.removeprefix("case_id=") in ids:
            shutil.rmtree(p)


def filter_case_csvs(root: Path, ids: set[str]) -> None:
    for p in root.rglob("*.csv"):
        try:
            fields, rows = csv_rows(p)
        except (UnicodeDecodeError, csv.Error):
            continue
        key = next((k for k in ("case", "case_token", "case_id", "snapshot_case_token") if k in fields), None)
        if key and any(row.get(key) in ids for row in rows):
            kept = [row for row in rows if row.get(key) not in ids]
            write_csv(p, fields, kept)


def recalc_summary(snapshot: Path) -> None:
    """Do not recreate randomized normal/fault or impact aggregates without labels."""
    case_count = len(list((snapshot / "gnn1-inputs").glob("*.json")))
    write_json(snapshot / "SUMMARY.json", {
        "data_only": True,
        "cases_after_overlap_filter": case_count,
        "sensitivity": [],
        "summary_status": "Per-side aggregates omitted: side order is randomized and its mapping remains sealed; no label was read.",
        "position_metrics_status": "not-computed-data-only",
    })


def reseal_snapshot(snapshot: Path) -> None:
    files = [p for p in snapshot.rglob("*") if p.is_file() and p.name not in {"SEAL.json", "SEAL.sha256"}]
    write_json(snapshot / "SEAL.json", {p.relative_to(snapshot).as_posix(): sha(p) for p in sorted(files)})
    (snapshot / "SEAL.sha256").write_text(sha(snapshot / "SEAL.json") + "\n", encoding="ascii")


def filter_eadro_snapshot(excluded_case_ids: set[str], report: dict) -> None:
    if EADRO_OUT.exists():
        raise RuntimeError(f"refusing to overwrite {EADRO_OUT}")
    check_tree_manifest(EADRO_SRC, "SEAL.json", "SEAL.sha256")
    shutil.copytree(EADRO_SRC, EADRO_OUT)
    snapshot = EADRO_OUT
    fields, rows = csv_rows(snapshot / "SOURCE_CASE_INDEX.csv")
    selected = [r for r in rows if r.get("case_id") in excluded_case_ids and r.get("role_in_dataset") == "TEST-B"]
    if len(selected) != len(excluded_case_ids):
        raise RuntimeError(f"Eadro SN ID mapping mismatch: {len(selected)} != {len(excluded_case_ids)}")
    tokens = {r["case_token"] for r in selected}
    remove_case_files(snapshot, tokens)
    filter_case_csvs(snapshot, tokens | excluded_case_ids)
    active_index = csv_rows(snapshot / "SOURCE_CASE_INDEX.csv")[1]
    active_count = len(active_index)
    conversion_path = snapshot / "CONVERSION.json"
    if conversion_path.is_file():
        conversion = json.loads(conversion_path.read_text(encoding="utf-8"))
        conversion["case_count"] = active_count
        conversion["overlap_amendment_sha256"] = hashlib.sha256(AMENDMENT.read_bytes()).hexdigest()
        conversion["overlap_excluded_case_count"] = len(excluded_case_ids)
        write_json(conversion_path, conversion)
    registration_path = snapshot / "data-registration" / "DATA_ONLY_REGISTRATION.json"
    if registration_path.is_file():
        registration = json.loads(registration_path.read_text(encoding="utf-8"))
        registration["case_count"] = active_count
        registration["overlap_amendment_sha256"] = hashlib.sha256(AMENDMENT.read_bytes()).hexdigest()
        write_json(registration_path, registration)
    write_json(snapshot / "OVERLAP_FILTER_REPORT.json", report)
    recalc_summary(snapshot)
    reseal_snapshot(snapshot)


def filter_gaia_package(excluded_ids: set[str], input_by_public: dict[str, str], report: dict, amendment_sha: str) -> None:
    if GAIA_OUT.exists() or GAIA_LABELS_OUT.exists():
        raise RuntimeError("refusing to overwrite a prior GAIA overlap-filter output")
    check_tree_manifest(GAIA_SRC, "TESTB_SEAL.json", "TESTB_SEAL.sha256")
    current_fields, current_rows = csv_rows(GAIA_SRC / "TESTB_CASE_INDEX.csv")
    current_ids = {r["snapshot_case_token"] for r in current_rows}
    if not excluded_ids.issubset(current_ids):
        raise RuntimeError("GAIA exclusion list contains an ID not present in current TEST-B")
    shutil.copytree(GAIA_SRC, GAIA_OUT)
    GAIA_LABELS_OUT.mkdir(parents=True)
    for f in GAIA_LABELS.glob("*.bin"):
        shutil.copy2(f, GAIA_LABELS_OUT / f.name)
    snapshot = GAIA_OUT / "temporal_snapshots"
    remove_case_files(snapshot, excluded_ids)
    filter_case_csvs(snapshot, excluded_ids)
    write_json(snapshot / "OVERLAP_FILTER_REPORT.json", report)
    recalc_summary(snapshot)
    reseal_snapshot(snapshot)
    # Filter the public index without including injection times or labels.
    write_csv(GAIA_OUT / "TESTB_CASE_INDEX.csv", current_fields,
              [r for r in current_rows if r["snapshot_case_token"] not in excluded_ids])
    kept_public = current_ids - excluded_ids
    keep_input = {input_by_public[cid] for cid in kept_public}
    for f in GAIA_LABELS_OUT.glob("*.bin"):
        if f.stem not in keep_input:
            f.unlink()
    label_manifest = [{"file": p.name, "sha256": sha(p)} for p in sorted(GAIA_LABELS_OUT.glob("*.bin"))]
    label_meta = json.loads((GAIA_OUT / "LABELS_SEALED.json").read_text(encoding="utf-8"))
    label_meta["records"] = len(label_manifest)
    label_meta["ciphertext_manifest"] = label_manifest
    write_json(GAIA_OUT / "LABELS_SEALED.json", label_meta)
    conversion = json.loads((GAIA_OUT / "CONVERSION.json").read_text(encoding="utf-8"))
    kept_rows = [r for r in current_rows if r["snapshot_case_token"] not in excluded_ids]
    conversion["cases"] = len(kept_rows)
    conversion["cases_with_observed_trace_edge"] = sum(r.get("trace_present", "").lower() == "true" for r in kept_rows)
    conversion["cases_without_observed_trace_edge"] = sum(r.get("trace_present", "").lower() != "true" for r in kept_rows)
    conversion["observed_interservice_edges_total"] = sum(int(r.get("observed_interservice_edges") or 0) for r in kept_rows)
    conversion["overlap_amendment_sha256"] = amendment_sha
    conversion["overlap_rule"] = "exclude if any other injection start in closed [t_inj-180s, t_inj+181s], same continuous MicroSS timeline"
    write_json(GAIA_OUT / "CONVERSION.json", conversion)
    registration_path = GAIA_OUT / "data-registration" / "DATA_ONLY_REGISTRATION.json"
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    registration["case_count"] = len(kept_rows)
    registration["overlap_amendment_sha256"] = amendment_sha
    write_json(registration_path, registration)
    write_json(GAIA_OUT / "OVERLAP_FILTER_REPORT.json", report)
    files = [p for p in GAIA_OUT.rglob("*") if p.is_file() and p.name not in {"TESTB_SEAL.json", "TESTB_SEAL.sha256"}]
    write_json(GAIA_OUT / "TESTB_SEAL.json", {p.relative_to(GAIA_OUT).as_posix(): sha(p) for p in sorted(files)})
    (GAIA_OUT / "TESTB_SEAL.sha256").write_text(sha(GAIA_OUT / "TESTB_SEAL.json") + "\n", encoding="ascii")


def main() -> None:
    amendment_sha = hashlib.sha256(AMENDMENT.read_bytes()).hexdigest()
    declared = AMENDMENT_SHA_FILE.read_text(encoding="ascii").split()[0].lower()
    if amendment_sha != declared:
        raise RuntimeError("registered amendment SHA-256 mismatch")

    gaia_times, input_by_public = gaia_case_times()
    gaia_rows = csv_rows(GAIA_SRC / "TESTB_CASE_INDEX.csv")[1]
    gaia_ids = {r["snapshot_case_token"] for r in gaia_rows}
    if len(gaia_ids & gaia_times.keys()) != len(gaia_ids):
        raise RuntimeError("GAIA token-to-time mapping incomplete; no output modified")
    # Use every injection in the source's continuous MicroSS timeline as the
    # comparison set, including events omitted by earlier eligibility filters.
    all_gaia_drops = timestamp_only_exclusions(list(gaia_times.items()))
    gaia_drop = all_gaia_drops & gaia_ids
    gaia_pairs = [(cid, gaia_times[cid]) for cid in gaia_ids]
    gaia_report = {"source": "GAIA MicroSS", "role": "TEST-B", "amendment_sha256": amendment_sha,
                   "input_cases": len(gaia_pairs), "kept_cases": len(gaia_pairs) - len(gaia_drop),
                   "excluded_cases": len(gaia_drop), "excluded_case_ids": sorted(gaia_drop),
                   "criterion": "time-only; any other injection start in closed [-180,+181] seconds"}

    eadro_times = eadro_sn_case_times()
    idx_fields, eadro_index = csv_rows(EADRO_SRC / "SOURCE_CASE_INDEX.csv")
    sn_rows = [r for r in eadro_index if r.get("source") == "eadro" and r.get("system") == "SN"
               and r.get("role_in_dataset") == "TEST-B"]
    all_eadro_pairs = list(eadro_times.items())
    all_eadro_drops = timestamp_only_exclusions(all_eadro_pairs)
    selected_eadro_ids = {r["case_id"] for r in sn_rows}
    eadro_drop = all_eadro_drops & selected_eadro_ids
    eadro_pairs = [(r["case_id"], eadro_times[r["case_id"]]) for r in sn_rows if r["case_id"] in eadro_times]
    if len(eadro_pairs) != len(sn_rows):
        raise RuntimeError("Eadro SN ID-to-time mapping incomplete; no output modified")
    eadro_report = {"source": "Eadro Social Network", "role": "TEST-B", "amendment_sha256": amendment_sha,
                    "input_cases": len(eadro_pairs), "kept_cases": len(eadro_pairs) - len(eadro_drop),
                    "excluded_cases": len(eadro_drop), "excluded_case_ids": sorted(eadro_drop),
                    "criterion": "time-only within each continuous SN fault folder; any other injection start in closed [-180,+181] seconds"}

    # Source audit result: the other extant timestamped streams were checked
    # independently; only the IDs/counts relevant to the amendment are output.
    audit = {"GAIA MicroSS": gaia_report, "Eadro Social Network": eadro_report,
             "other_sources": [
                 {"source": "Eadro Train Ticket", "checked": True, "overlapping_selected_cases": 0},
                 {"source": "Nezha OB/TT", "checked": True, "overlapping_selected_cases": 0},
                 {"source": "OpenRCA otel-demo", "checked": True, "overlapping_selected_cases": 0,
                  "basis": "each retained case is an independent single-fault run"},
                 {"source": "RCAEval v1", "checked": True, "overlapping_selected_cases": 0,
                  "basis": "each case is an independent run; no shared injection timeline"},
             ]}
    filter_eadro_snapshot(set(eadro_drop), audit)
    filter_gaia_package(gaia_drop, input_by_public, audit, amendment_sha)
    # The GAIA report is the public audit report for the GAIA package. Print
    # only totals and excluded IDs, as preregistered.
    print(json.dumps({"GAIA": {k: gaia_report[k] for k in ("input_cases", "kept_cases", "excluded_cases", "excluded_case_ids")},
                      "Eadro_SN": {k: eadro_report[k] for k in ("input_cases", "kept_cases", "excluded_cases", "excluded_case_ids")},
                      "other_sources": audit["other_sources"],
                      "GAIA_output": str(GAIA_OUT), "Eadro_output": str(EADRO_OUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
