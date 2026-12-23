#!/usr/bin/env python3
"""Build a non-destructive DEV eligibility index excluding duration-overlap cases."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(r"C:\Users\12050\k8s-work\unified_v2")
AMENDMENT = ROOT / "data/unified_v2/AMENDMENT_DEV_DURATION.md"
AMENDMENT_SHA_FILE = ROOT / "data/unified_v2/AMENDMENT_DEV_DURATION.sha256"
FLAGS = ROOT / "data/unified_v2/DEV_DURATION_FLAGS.csv"
RCA_INDEX = ROOT / "data/final_v1/cases_index.parquet"
EXT_INDEX = WORK / "temporal_snapshots_overlap_run1/SOURCE_CASE_INDEX.csv"
OPENRCA_INDEX = WORK / "dev_openrca_otel_run5/SOURCE_CASE_INDEX.csv"
OUT = ROOT / "data/unified_v2/DEV_CASE_INDEX_DURATION_CLEAN.csv"
MANIFEST = ROOT / "data/unified_v2/DEV_DURATION_FILTER_MANIFEST.json"
MANIFEST_SHA = ROOT / "data/unified_v2/DEV_DURATION_FILTER_MANIFEST.sha256"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    actual_amendment_sha = sha(AMENDMENT)
    declared = AMENDMENT_SHA_FILE.read_text(encoding="ascii").split()[0].lower()
    if actual_amendment_sha != declared:
        raise RuntimeError("AMENDMENT_DEV_DURATION SHA-256 mismatch")

    flags = csv_dicts(FLAGS)
    excluded_ids = {row["case_id"] for row in flags}
    if len(excluded_ids) != 77:
        raise RuntimeError(f"Expected 77 unique duration flags, got {len(excluded_ids)}")

    rows: list[dict[str, str]] = []
    # Read only non-label columns from the frozen final-v1 development index.
    rca = pq.read_table(RCA_INDEX, columns=["case_id", "system"]).to_pylist()
    rows.extend({"case_id": row["case_id"], "system": row["system"], "source": "RCAEval"}
                for row in rca)

    for path in (EXT_INDEX, OPENRCA_INDEX):
        for row in csv_dicts(path):
            role = row.get("role_in_dataset", "")
            if role and role != "DEV":
                continue
            if row.get("role") and row.get("role") != "DEV":
                continue
            case_id = row.get("case_id", "")
            if not case_id:
                continue
            rows.append({"case_id": case_id,
                         "system": row.get("system", ""),
                         "source": row.get("source", "")})

    all_ids = [row["case_id"] for row in rows]
    if len(all_ids) != len(set(all_ids)):
        dupes = [case_id for case_id, n in Counter(all_ids).items() if n > 1]
        raise RuntimeError(f"Duplicate DEV IDs in source indexes: {dupes[:5]}")
    missing_exclusions = excluded_ids - set(all_ids)
    if missing_exclusions:
        raise RuntimeError(f"Duration flags not found in DEV index: {len(missing_exclusions)}")

    eligible = [row for row in rows if row["case_id"] not in excluded_ids]
    if len(rows) != 921 or len(eligible) != 844:
        raise RuntimeError(f"Unexpected DEV row counts: before={len(rows)} after={len(eligible)}")
    eligible.sort(key=lambda row: (row["system"], row["source"], row["case_id"]))

    with OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "system", "source"])
        writer.writeheader()
        writer.writerows(eligible)

    manifest = {
        "purpose": "DEV train/validate eligibility only; raw snapshots remain unchanged",
        "amendment_sha256": actual_amendment_sha,
        "duration_flag_cases_excluded": len(excluded_ids),
        "eligible_dev_cases": len(eligible),
        "system_counts": dict(sorted(Counter(row["system"] for row in eligible).items())),
        "source_counts": dict(sorted(Counter(row["source"] for row in eligible).items())),
        "input_sha256": {
            "duration_flags": sha(FLAGS),
            "rcaeval_cases_index": sha(RCA_INDEX),
            "external_dev_source_index": sha(EXT_INDEX),
            "openrca_dev_source_index": sha(OPENRCA_INDEX),
        },
        "eligible_index_sha256": sha(OUT),
        "sealed_test_data_accessed": False,
        "training_or_scoring": False,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                        encoding="utf-8")
    MANIFEST_SHA.write_text(sha(MANIFEST) + "  DEV_DURATION_FILTER_MANIFEST.json\n", encoding="ascii")
    print(json.dumps({"eligible_cases": len(eligible), "excluded_duration_flags": len(excluded_ids),
                      "systems": manifest["system_counts"], "sources": manifest["source_counts"],
                      "eligible_index_sha256": manifest["eligible_index_sha256"],
                      "amendment_sha256": actual_amendment_sha}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
