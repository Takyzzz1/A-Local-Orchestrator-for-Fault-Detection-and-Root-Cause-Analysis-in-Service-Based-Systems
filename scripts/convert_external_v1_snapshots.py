"""Stage label-free external snapshots in the frozen FREEZE-v1 input schema.

Only deterministic, already-built v1 input JSON files are accepted. This utility
does not traverse raw source trees or open labels; unsupported/missing inputs are
recorded as missing_telemetry so their cases remain in the evaluation denominator.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
INDEXES = {
    "test-a": (ROOT / "data/unified_v2/TEST_A_INDEX.csv",
               "5a170d2e120500e030a28ccd2b05f1534b25ed6393de39ef5e9c20d24f5ace5e", 93),
    "test-b": (ROOT / "data/unified_v2/TEST_B_INDEX.csv",
               "180983419e8a20d8a51e6d470e7b57e492216b09cce37e57d499e56a5d5e5617", 979),
}
PREREG = ROOT / "experiments/external-eval/PREREG_EVAL_V1_EXTERNAL.md"
LOWRES = ROOT / "data/unified_v2/AMENDMENT_LOWRES.md"
GAIA_TZ = ROOT / "data/unified_v2/AMENDMENT_GAIA_TZ.md"
FREEZE = ROOT / "experiments/logrca-product-freeze-20261209/FREEZE.json"
FORBIDDEN_KEYS = {"label", "labels", "root_service", "root_instance", "fault_type", "ground_truth", "target"}
REQUIRED_KEYS = {"case", "names", "edges", "fault", "root", "old_root", "max_z",
                 "resolution_group", "has_trace", "candidate_scope"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_json(path: Path) -> dict:
    # Never open files whose path/name denotes labels, sealed targets or gold data.
    low = str(path).casefold().replace("\\", "/")
    if any(token in low for token in ("label", "sealed-target", "groundtruth", "/target/", "testb_seal")):
        raise ValueError("input path is in a forbidden label/sealed location")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or FORBIDDEN_KEYS.intersection(k.casefold() for k in value):
        raise ValueError("snapshot contains a label/target field or is not an object")
    if not REQUIRED_KEYS.issubset(value):
        raise ValueError("snapshot lacks required frozen v1 fields")
    if value.get("candidate_scope") != "application_services_v1":
        raise ValueError("v1 application-service candidate catalog is not certified")
    if value.get("resolution_group") not in {"sufficient_15_30s", "low_resolution"}:
        raise ValueError("missing locked resolution-group metadata")
    if type(value.get("has_trace")) is not bool:
        raise ValueError("missing trace-presence metadata")
    return value


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=tuple(INDEXES))
    p.add_argument("--nezha-root", type=Path, required=True)
    p.add_argument("--otel-root", type=Path, required=True)
    p.add_argument("--gaia-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    index, index_sha, expected_n = INDEXES[a.dataset]
    if digest(index) != index_sha:
        raise SystemExit("index hash mismatch")
    for path in (PREREG, LOWRES, FREEZE):
        if not path.is_file():
            raise SystemExit(f"missing required locked input: {path.name}")
    if a.dataset == "test-b" and digest(GAIA_TZ) != "c3087c41bee0234a175933b16bba904807f37e984936a05096989d4d5217c667":
        raise SystemExit("GAIA timezone amendment hash mismatch")
    sidecar = PREREG.with_suffix(".md.sha256")
    if not sidecar.is_file() or digest(PREREG) != sidecar.read_text(encoding="ascii").split()[0]:
        raise SystemExit("prereg hash mismatch")
    sys.path.insert(0, str(ROOT / "src"))
    from logrca import prompt_d
    freeze = prompt_d.config()
    fault_bundle = prompt_d.checkpoint(freeze, "GNN-fault.joblib")
    root_bundle = prompt_d.checkpoint(freeze, "GNN-root.joblib")

    with index.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != expected_n or not all(r.get("case_id") and r.get("system") for r in rows):
        raise SystemExit("index metadata count/schema mismatch")
    if a.output.exists() and any(a.output.iterdir()):
        raise SystemExit(f"output must be empty before conversion: {a.output}")
    a.output.mkdir(parents=True, exist_ok=True)
    entries = []
    for row in rows:
        case = row["case_id"]
        source = (row.get("source") or "").casefold()
        source_root = a.nezha_root if source == "nezha" else a.otel_root if source == "openrca2" else a.gaia_root if source == "gaia" else None
        # Explicit fixed input paths only; do not recursively search source data.
        candidates = (() if source_root is None else
                      (source_root / "v1-inputs" / f"{case}.json",
                       source_root / "input-snapshots-v1" / f"{case}.json"))
        source = next((x for x in candidates if x.is_file()), None)
        entry = {"case_id": case, "system": row.get("system"), "source": row.get("source"),
                 "status": "missing_telemetry", "reason": "no mapped label-free FREEZE-v1 snapshot at supported input path",
                 "resolution_group": "unspecified", "has_trace": "unspecified",
                 "n_candidates": None, "snapshot": None, "snapshot_sha256": None}
        if source is not None:
            try:
                doc = safe_json(source)
                if str(doc.get("case")) != case:
                    raise ValueError("snapshot case ID mismatch")
                prompt_d.validate(doc)
                n = len(doc["names"])
                fw = fault_bundle["checkpoint"]["rf"].n_features_in_ // 2
                rw = (root_bundle["checkpoint"]["feature_width"] - 32 - 3 -
                      root_bundle["checkpoint"]["projection"].n_components)
                prompt_d.view(doc, "fault", (2, n, fw))
                prompt_d.view(doc, "root", (n, rw))
                prompt_d.view(doc, "old_root", (n, root_bundle["checkpoint"]["rf"].n_features_in_))
                prompt_d.view(doc, "max_z", (n,))
                entry.update(status="ok", reason=None,
                             resolution_group=doc["resolution_group"], has_trace=doc["has_trace"],
                             n_candidates=len(doc["names"]))
                output_name = f"{case}.json"
                output_path = a.output / output_name
                shutil.copyfile(source, output_path)
                entry.update(snapshot=output_name, snapshot_sha256=digest(output_path))
            except Exception as exc:  # preserve the case as a recorded missing-input outcome
                entry.update(status="missing_telemetry", reason=f"label-free conversion validation failed: {type(exc).__name__}: {exc}")
        entries.append(entry)
    manifest = {"schema": "logrca-external-v1-conversion-manifest-v1", "dataset": a.dataset,
                "index_sha256": index_sha, "freeze_sha256": digest(FREEZE),
                "prereg_sha256": digest(PREREG), "lowres_amendment_sha256": digest(LOWRES),
                "gaia_tz_amendment_sha256": digest(GAIA_TZ) if a.dataset == "test-b" else None,
                "label_files_opened": False, "raw_source_telemetry_opened": False,
                "cases": entries}
    manifest_path = a.output / "CONVERSION_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_sha = digest(manifest_path)
    manifest_path.with_suffix(".json.sha256").write_text(f"{manifest_sha}  {manifest_path.name}\n", encoding="ascii")
    successes = sum(e["status"] == "ok" for e in entries)
    failures = len(entries) - successes
    by_group = {}
    for e in entries:
        key = (e["source"] or e["system"] or "unknown")
        slot = by_group.setdefault(key, {"total": 0, "ok": 0, "missing_telemetry": 0})
        slot["total"] += 1
        slot[e["status"]] += 1
    print(json.dumps({"dataset": a.dataset, "cases": len(entries), "converted": successes,
                      "missing_telemetry": failures, "by_source_system": by_group,
                      "manifest_sha256": manifest_sha,
                      "snapshot_hashes": sum(e["snapshot_sha256"] is not None for e in entries),
                      "labels_opened": False, "raw_source_telemetry_opened": False},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
