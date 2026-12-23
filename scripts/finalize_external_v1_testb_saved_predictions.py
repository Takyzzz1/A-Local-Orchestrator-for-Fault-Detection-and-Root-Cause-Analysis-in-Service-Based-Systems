"""Join the one already-written TEST-B prediction pass to its sealed GAIA labels.

This recovery path never reruns inference. It accepts only the existing prediction
file whose hash is recorded in OPEN_TEST_B_LABELS.json and decrypts only the 963
registered GAIA cases after the open record is refreshed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from cryptography.fernet import Fernet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_external_v1 as scorer
import prepare_rcaeval_phase1 as phase1

OUT = ROOT / "runs/external-eval-v1"
FREEZE_SHA = "83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5"
PREREG_SHA = "77b01ba46bd141c4b3c2b88e0bc5c8d82f162938b161dd8167b6220ed1f46bce"
INDEX_SHA = "180983419e8a20d8a51e6d470e7b57e492216b09cce37e57d499e56a5d5e5617"
CONVERSION_SHA = "53b38b4c7ddb95146bad4065f8a915a2177fc562204476378d5be6a6ee757a49"
FEATURE_ROOT = ROOT / "runs/external-eval-v1/continuous-conversion-20261216-final-trace"
GAIA_INDEX = Path(r"C:\Users\12050\k8s-work\unified_v2\testb_gaia_otel_utc8_overlap_run1\TESTB_CASE_INDEX.csv")
SOURCE_LABEL_DIR = Path(r"C:\Users\12050\k8s-work\external\gaia-micross\testb_seal_utc8_run2")
SCORER_KEY = Path(r"C:\Users\12050\k8s-work\unified_v2\testb_gaia_otel_utc8_overlap_run1\temporal_snapshots\scorer-key")
FERNET_KEY = Path(r"C:\Users\12050\k8s-work\keys\gaia_testb_utc8_run2_fernet.key")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def local_time() -> str:
    return datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(timespec="seconds")


def preflight():
    freeze = ROOT / "experiments/logrca-product-freeze-20261209/FREEZE.json"
    prereg = ROOT / "experiments/external-eval/PREREG_EVAL_V1_EXTERNAL.md"
    index = ROOT / "data/unified_v2/TEST_B_INDEX.csv"
    pred_path = OUT / "PREDICTIONS_TEST_B.jsonl"
    open_path = OUT / "OPEN_TEST_B_LABELS.json"
    sentinel = OUT / "STARTED_TEST_B.json"
    manifest = FEATURE_ROOT / "CONVERSION_MANIFEST.json"
    for path, expected, label in ((freeze, FREEZE_SHA, "FREEZE"),
                                  (prereg, PREREG_SHA, "prereg"),
                                  (index, INDEX_SHA, "TEST-B index"),
                                  (manifest, CONVERSION_SHA, "conversion manifest"),
                                  (ROOT / "scripts/evaluate_external_v1.py",
                                   "7083e94da45a3aebee7fdfed602daafd71ac4b5fe4ca4ecddf56d0c425ed7a26",
                                   "prediction scorer")):
        if sha(path) != expected:
            raise RuntimeError(f"{label} hash mismatch")
    if not sentinel.is_file() or not open_path.is_file() or not pred_path.is_file():
        raise RuntimeError("The started TEST-B prediction pass artifacts are incomplete")
    if (OUT / "RESULTS_TEST_B.json").exists():
        raise RuntimeError("TEST-B result already exists; refusing a second finalization")
    open_record = json.loads(open_path.read_text(encoding="utf-8"))
    if open_record.get("dataset") != "TEST-B" or open_record.get("freeze_sha256") != FREEZE_SHA:
        raise RuntimeError("Existing label-open record does not match TEST-B/FREEZE")
    pred_sha = sha(pred_path)
    if open_record.get("predictions_sha256") != pred_sha:
        raise RuntimeError("Saved predictions differ from the pre-open hash")

    with index.open("r", encoding="utf-8-sig", newline="") as f:
        index_rows = list(csv.DictReader(f))
    gaia_rows = [r for r in index_rows if r.get("system", "").casefold() == "micross"
                 and r.get("source", "").casefold() == "gaia"]
    ids = {r["case_id"] for r in gaia_rows}
    if len(ids) != 963:
        raise RuntimeError("Locked GAIA subset is not exactly 963 records")
    pred_ids = set()
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            pred_ids.add(json.loads(line)["case_id"])
    if pred_ids != ids:
        raise RuntimeError("Saved predictions do not match exactly the registered GAIA subset")

    scorer_key = SCORER_KEY.read_bytes()
    # File stems are opaque input tokens. The already-registered phase1 token
    # function joins them to public snapshot_case_token metadata without labels.
    label_paths = {phase1.opaque(scorer_key, p.stem): p for p in SOURCE_LABEL_DIR.glob("*.bin")}
    if len(label_paths) != 991 or not ids.issubset(label_paths):
        raise RuntimeError("Could not map the 963 registered output tokens to sealed GAIA inputs")
    fernet = Fernet(FERNET_KEY.read_bytes())  # validate key encoding; no label payload opened
    del fernet
    # Confirm feature preflight remains valid; this reads snapshots only.
    _, conversions = scorer.verify_preflight("test-b", FEATURE_ROOT)
    if len(conversions) != 963:
        raise RuntimeError("GAIA conversion preflight is not exactly 963 records")
    return index_rows, gaia_rows, label_paths, pred_path, open_path, open_record


def finalize():
    index_rows, gaia_rows, label_paths, pred_path, open_path, open_record = preflight()
    pred_sha = sha(pred_path)
    opened_at = local_time()
    open_record["previous_failed_cipher_attempt"] = {
        "at": open_record.get("opened_at"),
        "outcome": "InvalidToken using an unrelated key; no plaintext label was recovered",
    }
    open_record["opened_at"] = opened_at
    open_record["predictions_sha256"] = pred_sha
    open_record["recovery_note"] = "Continued from the existing prediction file; no inference rerun. Correct GAIA key selected by the frozen finalization code."
    tmp = open_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(open_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(open_path)

    cipher = Fernet(FERNET_KEY.read_bytes())
    gold_by_id = {}
    for row in gaia_rows:
        case_id = row["case_id"]
        sealed_path = label_paths[case_id]
        payload = json.loads(cipher.decrypt(sealed_path.read_bytes()))
        if payload.get("snapshot_case_token") != case_id:
            raise RuntimeError("Decrypted GAIA label token does not match the registered case")
        # The source seal stores the instance-level root field as root_service.
        gold_by_id[case_id] = payload.get("root_service")
        if not gold_by_id[case_id]:
            raise RuntimeError("A registered GAIA root annotation is empty")

    preds = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()]
    index_by_id = {r["case_id"]: r for r in gaia_rows}
    records = []
    for pred in preds:
        case_id = pred["case_id"]
        system = index_by_id[case_id].get("system", "MicroSS")
        gold = scorer.canonical_service(gold_by_id[case_id], system)
        ranking = [scorer.canonical_service(x["service"], system)
                   for x in pred.get("root_candidates_top5", [])]
        maxz = [scorer.canonical_service(x, system) for x in pred.get("max_z_top5", [])]
        answered = pred.get("root_status") == "ok" and not pred.get("root_abstain", True)
        record = {**pred, "gold_root": gold, "p1": ranking, "answered": answered,
                  "has_max_z": bool(maxz), "max_z": maxz}
        record["gold_root_service"] = scorer.collapse_instance(gold, system)
        record["p1_service"] = scorer.stable_unique([scorer.collapse_instance(x, system) for x in ranking])
        record["max_z_service"] = scorer.stable_unique([scorer.collapse_instance(x, system) for x in maxz])
        record["n_service_candidates"] = len({scorer.collapse_instance(x, system)
                                               for x in pred.get("candidate_names", [])})
        records.append(record)

    groups = {"all": records}
    for key in ("system", "resolution_group", "has_trace"):
        for value in sorted({str(r.get(key, "unspecified")) for r in records}):
            groups[f"{key}={value}"] = [r for r in records if str(r.get(key, "unspecified")) == value]
    report = {"timestamp": local_time(), "dataset": "TEST-B", "primary_system": "GAIA MicroSS",
              "n": len(records), "predictions_sha256": pred_sha,
              "labels_opened_at": opened_at, "freeze_sha256": FREEZE_SHA, "index_sha256": INDEX_SHA,
              "bootstrap": {"repeats": 10_000, "seed": 1305, "unit": "case"}, "groups": {}}
    for group, group_rows in groups.items():
        out = {}
        for method in ("p1", "max_z"):
            out[method] = {"metrics": scorer.metric_bundle(group_rows, method),
                           "ci95": scorer.bootstrap_ci(group_rows, method)}
        out["random_by_candidate_count"] = scorer.random_baseline(group_rows)
        service_rows = [{**r, "gold_root": r["gold_root_service"], "p1": r["p1_service"],
                         "max_z": r["max_z_service"], "n_candidates": r["n_service_candidates"]}
                        for r in group_rows]
        out["gaia_service_level_secondary"] = {
            method: {"metrics": scorer.metric_bundle(service_rows, method),
                     "ci95": scorer.bootstrap_ci(service_rows, method)}
            for method in ("p1", "max_z")}
        out["gaia_service_level_secondary"]["random_by_candidate_count"] = scorer.random_baseline(service_rows)
        report["groups"][group] = out
    scorer.dump_json(OUT / "RESULTS_TEST_B.json", report)

    pred_csv = OUT / "per_case_predictions.csv"
    fields = ["case_id", "dataset", "system", "resolution_group", "has_trace", "n_candidates",
              "root_status", "root_abstain", "root_confidence", "root_candidates_top5", "max_z_top5", "input_status"]
    with pred_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for pred in preds:
            writer.writerow({**pred,
                             "root_candidates_top5": json.dumps(pred.get("root_candidates_top5", []), ensure_ascii=False),
                             "max_z_top5": json.dumps(pred.get("max_z_top5", []), ensure_ascii=False)})
    print("TEST-B labels joined once to the already-saved predictions; aggregate report written.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.preflight_only == args.finalize:
        parser.error("Choose exactly one: --preflight-only or --finalize")
    if args.preflight_only:
        values = preflight()
        print("Preflight verified: 963 registered IDs, saved prediction hash, token map, key format, conversion inputs; no label payload read.")
    else:
        finalize()
