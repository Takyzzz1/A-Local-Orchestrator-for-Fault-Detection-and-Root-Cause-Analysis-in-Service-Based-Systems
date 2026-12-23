"""One-shot scorer for the frozen LogRCA v1 external evaluation.

The default mode is a label-free DEV smoke run. TEST scoring requires an explicit
dataset flag, --user-approved, matching locked hashes, complete feature snapshots,
and an unused one-shot sentinel. Predictions are persisted before label files open.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "experiments/logrca-product-freeze-20261209/FREEZE.json"
FREEZE_SHA = "83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5"
PREREG = ROOT / "experiments/external-eval/PREREG_EVAL_V1_EXTERNAL.md"
INDEXES = {
    "test-a": (ROOT / "data/unified_v2/TEST_A_INDEX.csv",
               "5a170d2e120500e030a28ccd2b05f1534b25ed6393de39ef5e9c20d24f5ace5e", 93),
     "test-b": (ROOT / "data/unified_v2/TEST_B_INDEX.csv",
               "180983419e8a20d8a51e6d470e7b57e492216b09cce37e57d499e56a5d5e5617", 979),
}
LOWRES = ROOT / "data/unified_v2/AMENDMENT_LOWRES.md"
LOWRES_SHA = "218918aad4f781e6cff7f783624f1e1f7b2ec03dbe073316266033deffb2d0d5"
GAIA_TZ = ROOT / "data/unified_v2/AMENDMENT_GAIA_TZ.md"
GAIA_TZ_SHA = "c3087c41bee0234a175933b16bba904807f37e984936a05096989d4d5217c667"
DEV_FIXTURES = ROOT / "web/logrca-v3/prompt-d-fixtures"
GAIA_CASE_INDEX = Path(r"C:\Users\12050\k8s-work\unified_v2\testb_gaia_otel_utc8_overlap_run1\TESTB_CASE_INDEX.csv")
GAIA_CONVERSION_SHA = "53b38b4c7ddb95146bad4065f8a915a2177fc562204476378d5be6a6ee757a49"
OUT = ROOT / "runs/external-eval-v1"
FIXTURE_CASES = [
    "00b947602d1aac9fa82b4715.json",
    "00d5d68b9a48807ee4e8c4bf.json",
    "223aedca59a40f525a41e85f.json",
    "4e7ea4a062efabdb4c50a37e.json",
    "g3-explore.json",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def now_local() -> str:
    return datetime.now(ZoneInfo("Asia/Saigon")).isoformat(timespec="seconds")


def dump_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_predictor():
    sys.path.insert(0, str(ROOT / "src"))
    from logrca import prompt_d
    return prompt_d


def predict_doc(prompt_d, doc: dict, dataset: str, strata: dict | None = None) -> dict:
    result = prompt_d.analyze(doc, method="p1")
    root = result.get("stages", {}).get("root", {})
    candidates = []
    if root.get("status") != "degraded" and not result.get("stages", {}).get("root", {}).get("reason"):
        # prompt_d currently exposes only three display candidates. Recompute the
        # same frozen P1 logits through its inference adapter to preserve a full
        # top-5 ranking for evaluation; this is prediction-only, label-free.
        freeze = prompt_d.config()
        c, _ = prompt_d.engine()
        bundle = prompt_d.checkpoint(freeze, "GNN-root.joblib")
        n = len(doc["names"])
        z = prompt_d.view(doc, "max_z", (n,))
        static = prompt_d.view(doc, "old_root", (n, bundle["checkpoint"]["rf"].n_features_in_))
        width = (bundle["checkpoint"]["feature_width"] - 32 - 3 -
                 bundle["checkpoint"]["projection"].n_components)
        x = prompt_d.view(doc, "root", (n, width))
        raw = c.frozen_sources("root", bundle["checkpoint"],
                               [(doc["case"], x, doc["edges"], z, -1)],
                               [doc["case"]], [static])
        logits = c.frozen_logits("root", bundle["config"], raw, [doc["case"]])[0]
        from scipy.special import softmax
        probability = softmax(np.asarray(logits) / bundle["config"]["temperature"])
        order = np.argsort(-probability)[:5]
        candidates = [{"service": doc["names"][int(i)], "confidence": float(probability[i])}
                      for i in order]
        displayed = [doc["names"][int(item["node"])] for item in root.get("candidates", [])[:3]
                     if 0 <= int(item["node"]) < len(doc["names"])]
        if displayed and displayed != [item["service"] for item in candidates[:3]]:
            raise RuntimeError(f"Full ranking does not match frozen displayed top-3 for {doc['case']}")
    maxz = np.asarray(doc["max_z"], dtype=float)
    if maxz.shape != (len(doc["names"]),) or not np.isfinite(maxz).all():
        raise ValueError(f"Invalid max_z vector for case {doc.get('case')}")
    maxz_order = sorted(range(len(doc["names"])), key=lambda i: (-maxz[i], doc["names"][i]))
    return {
        "case_id": str(doc["case"]), "dataset": dataset,
        "system": (strata or {}).get("system", doc.get("system", "unknown")),
        "resolution_group": ("full_frame" if (doc.get("resolution_group") or (strata or {}).get("resolution_group")) == "sufficient_15_30s"
                             else doc.get("resolution_group", (strata or {}).get("resolution_group", "unspecified"))),
        "has_trace": doc.get("has_trace", (strata or {}).get("has_trace", "unspecified")),
        "n_candidates": len(doc["names"]),
        "candidate_scope": doc.get("candidate_scope") or ("application_services_v1" if dataset.startswith("TEST-") else "unverified-dev-fixture"),
        "candidate_names": list(doc["names"]),
        "root_status": root.get("status", "ok" if root else "degraded"),
        "root_abstain": bool(root.get("abstain", True)),
        "root_confidence": root.get("confidence"),
        "root_candidates_top5": candidates[:5],
        "max_z_top5": [doc["names"][i] for i in maxz_order[:5]],
        # Preserve other frozen task outputs as predictions; no gold labels enter here.
        "stages": result.get("stages", {}),
        "input_status": "ok" if all(s.get("status") != "degraded" for s in result.get("stages", {}).values()) else "degraded",
    }


def dry_run(limit: int) -> None:
    if limit != 5:
        raise ValueError("The preregistered dry-run is exactly 5 DEV cases")
    prompt_d = load_predictor()
    rows = []
    for name in FIXTURE_CASES:
        path = DEV_FIXTURES / name
        doc = json.loads(path.read_text(encoding="utf-8"))
        required = {"case", "names", "edges", "fault", "root", "old_root", "max_z"}
        if not required.issubset(doc):
            raise ValueError(f"DEV fixture schema invalid: {name}")
        pred = predict_doc(prompt_d, doc, "DEV-dry-run")
        rows.append({"case_id": pred["case_id"], "file": name,
                     "nodes": pred["n_candidates"], "edges": len(doc["edges"]),
                     "input_status": pred["input_status"],
                     "task_status": {k: v.get("status", "ok") for k, v in pred["stages"].items()},
                     "root_abstain": pred["root_abstain"],
                     "top5_count": len(pred["root_candidates_top5"])})
    if len({r["case_id"] for r in rows}) != 5:
        raise ValueError("DEV dry-run fixtures must be five unique cases")
    report = {"timestamp": now_local(), "mode": "DEV dry-run; no label join",
              "external_data_accessed": False, "cases": rows}
    dump_json(ROOT / "experiments/external-eval/DRY_RUN_DEV.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def verify_preflight(dataset: str, feature_root: Path) -> list[dict]:
    if sha256(FREEZE) != FREEZE_SHA:
        raise RuntimeError("FREEZE v1 SHA-256 mismatch")
    if sha256(LOWRES) != LOWRES_SHA:
        raise RuntimeError("AMENDMENT_LOWRES SHA-256 mismatch")
    if sha256(GAIA_TZ) != GAIA_TZ_SHA:
        raise RuntimeError("AMENDMENT_GAIA_TZ SHA-256 mismatch")
    prereg_sha_file = PREREG.with_suffix(".md.sha256")
    if not prereg_sha_file.is_file():
        raise RuntimeError("Missing prereg SHA-256 sidecar")
    expected_prereg = prereg_sha_file.read_text(encoding="ascii").split()[0]
    if sha256(PREREG) != expected_prereg:
        raise RuntimeError("Prereg SHA-256 mismatch")
    index_path, expected_index, expected_count = INDEXES[dataset]
    if sha256(index_path) != expected_index:
        raise RuntimeError(f"{dataset} index SHA-256 mismatch")
    with index_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))  # metadata only; labels are not in the index schema
    if len(rows) != expected_count:
        raise RuntimeError(f"{dataset} index count mismatch: {len(rows)} != {expected_count}")
    ids = [r.get("case_id", "") for r in rows]
    if not all(ids) or len(set(ids)) != expected_count:
        raise RuntimeError(f"{dataset} index contains missing or duplicate IDs")
    manifest_path = feature_root / "CONVERSION_MANIFEST.json"
    sidecar = feature_root / "CONVERSION_MANIFEST.json.sha256"
    if not manifest_path.is_file() or not sidecar.is_file():
        raise RuntimeError("Missing label-free snapshot conversion manifest/hash")
    manifest_sha = sidecar.read_text(encoding="ascii").split()[0]
    if sha256(manifest_path) != manifest_sha:
        raise RuntimeError("Snapshot conversion manifest SHA-256 mismatch")
    conversion = json.loads(manifest_path.read_text(encoding="utf-8"))
    if conversion.get("freeze_sha256") != FREEZE_SHA:
        raise RuntimeError("Snapshot manifest FREEZE hash mismatch")
    if dataset == "test-a":
        if conversion.get("dataset") != dataset or conversion.get("index_sha256") != expected_index:
            raise RuntimeError("TEST-A snapshot manifest does not match locked index/dataset")
        conversion_rows = {r["case_id"]: r for r in conversion.get("cases", [])}
        selected_rows = rows
        if set(conversion_rows) != set(ids):
            raise RuntimeError("TEST-A snapshot manifest IDs differ from locked index")
    else:
        # TEST-B's locked index also contains the 16 prior-exposed otel-demo
        # records. They are excluded before predictions and label access.
        selected_rows = [r for r in rows
                         if r.get("system", "").casefold() == "micross"
                         and r.get("source", "").casefold() == "gaia"]
        if len(selected_rows) != 963:
            raise RuntimeError(f"TEST-B GAIA subset count mismatch: {len(selected_rows)} != 963")
        if conversion.get("index_b_sha256") != expected_index:
            raise RuntimeError("GAIA conversion manifest does not match locked TEST-B index")
        # The label-free adapter keys snapshots by the first 20 hex chars of
        # SHA256(case_id); its case records deliberately contain only tokens.
        conversion_rows = {r["case_token"]: r for r in conversion.get("cases", [])}
        selected_ids = {hashlib.sha256(r["case_id"].encode()).hexdigest()[:20] for r in selected_rows}
        if not selected_ids.issubset(conversion_rows):
            raise RuntimeError("GAIA token set differs from locked TEST-B subset")
        conversion_rows = {r["case_id"]: conversion_rows[hashlib.sha256(r["case_id"].encode()).hexdigest()[:20]]
                           for r in selected_rows}
        if sha256(manifest_path) != GAIA_CONVERSION_SHA:
            raise RuntimeError("GAIA final conversion manifest SHA-256 mismatch")
        # These strata are metadata from the locked source index, not labels.
        with GAIA_CASE_INDEX.open("r", encoding="utf-8-sig", newline="") as f:
            gaia_meta = list(csv.DictReader(f))
        required_meta = {"snapshot_case_token", "system", "source", "resolution_group", "trace_present"}
        if not gaia_meta or not required_meta.issubset(gaia_meta[0]):
            raise RuntimeError("GAIA case metadata schema mismatch")
        meta_by_id = {r["snapshot_case_token"]: r for r in gaia_meta}
        if set(meta_by_id) != {r["case_id"] for r in selected_rows}:
            raise RuntimeError("GAIA strata metadata does not match the locked 963-case subset")
        for row in selected_rows:
            meta = meta_by_id[row["case_id"]]
            row["resolution_group"] = meta["resolution_group"]
            row["has_trace"] = bool(conversion_rows[row["case_id"]].get("has_trace", False))
    if conversion.get("labels_opened_for_scoring", conversion.get("label_files_opened")) is not False:
        raise RuntimeError("Conversion manifest does not certify label-free preprocessing")
    if conversion.get("raw_source_telemetry_opened", False) is not False:
        raise RuntimeError("Conversion manifest does not certify label-free preprocessing")
    # Validate successful snapshots now, still without opening labels.
    prompt_d = load_predictor()
    freeze = prompt_d.config()
    fault_bundle = prompt_d.checkpoint(freeze, "GNN-fault.joblib")
    root_bundle = prompt_d.checkpoint(freeze, "GNN-root.joblib")
    ids = [r["case_id"] for r in selected_rows]
    rows_by_id = {r["case_id"]: r for r in selected_rows}
    for case in ids:
        converted = conversion_rows[case]
        if converted.get("status") == "missing_telemetry":
            continue
        if converted.get("status") != "ok" or not converted.get("snapshot"):
            raise RuntimeError(f"Unsupported conversion status for {case}")
        snapshot_path = (feature_root / converted["snapshot"]).resolve()
        if not snapshot_path.is_file():
            snapshot_path = (feature_root / "snapshots" / converted["snapshot"]).resolve()
        try:
            snapshot_path.relative_to(feature_root.resolve())
        except ValueError as exc:
            raise RuntimeError(f"Snapshot path escapes conversion directory for {case}") from exc
        if sha256(snapshot_path) != converted.get("snapshot_sha256"):
            raise RuntimeError(f"Snapshot SHA-256 mismatch for {case}")
        doc = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if str(doc.get("case")) != case:
            raise RuntimeError(f"Snapshot case ID mismatch: {case}")
        prompt_d.validate(doc)
        n = len(doc["names"])
        fw = fault_bundle["checkpoint"]["rf"].n_features_in_ // 2
        rw = (root_bundle["checkpoint"]["feature_width"] - 32 - 3 -
              root_bundle["checkpoint"]["projection"].n_components)
        prompt_d.view(doc, "fault", (2, n, fw))
        prompt_d.view(doc, "root", (n, rw))
        prompt_d.view(doc, "old_root", (n, root_bundle["checkpoint"]["rf"].n_features_in_))
        prompt_d.view(doc, "max_z", (n,))
        if not isinstance(doc.get("names"), list) or not doc["names"] or len(set(doc["names"])) != len(doc["names"]):
            raise RuntimeError(f"Invalid candidate catalog in snapshot for {case}")
        if dataset == "test-b":
            if rows_by_id[case].get("resolution_group") not in {"sufficient_15_30s", "low_resolution"}:
                raise RuntimeError(f"Missing registered GAIA resolution stratum for {case}")
            if bool(doc.get("edges")) != bool(rows_by_id[case].get("has_trace")):
                raise RuntimeError(f"GAIA trace metadata differs from final snapshot for {case}")
    return selected_rows, conversion_rows


def rank_metrics(ranking: list[str], gold: str, answered: bool) -> tuple[float, float, float, float]:
    hit1 = float(bool(ranking) and ranking[0] == gold)
    rank = ranking.index(gold) + 1 if gold in ranking else None
    hit3 = float(rank is not None and rank <= 3)
    avg5 = sum(float(rank is not None and rank <= k) for k in range(1, 6)) / 5
    mrr5 = 1.0 / rank if rank is not None and rank <= 5 else 0.0
    return hit1, hit3, avg5, mrr5


def metric_bundle(records: list[dict], model_key: str) -> dict:
    n = len(records)
    if not n:
        return {"n": 0}
    hits, h3, avg5, mrr5, answered = [], [], [], [], []
    for r in records:
        ranking = r[model_key]
        if model_key == "p1" and not r["answered"]:
            ranking = []  # a rejected answer is incorrect for unconditional ranking scores
        h1, hit3, avg5_case, mrr5_case = rank_metrics(ranking, r["gold_root"], True)
        hits.append(h1); h3.append(hit3); avg5.append(avg5_case); mrr5.append(mrr5_case)
        answered.append(float(r["answered"]) if model_key == "p1" else float(r.get("has_max_z", True)))
    coverage = float(np.mean(answered))
    acc_answered = (float(np.sum(np.asarray(hits) * np.asarray(answered)) / np.sum(answered))
                    if sum(answered) else None)
    return {"n": n, "hit1_all": float(np.mean(hits)), "accuracy_answered": acc_answered,
            "coverage": coverage, "hit3": float(np.mean(h3)), "avg5": float(np.mean(avg5)),
            "mrr5": float(np.mean(mrr5))}


def v1_system_code(system: str) -> str:
    value = system.strip().casefold().replace("_", "-")
    if value in {"ob", "online boutique", "online-boutique"} or "online boutique" in value:
        return "OB"
    if value in {"tt", "train ticket", "train-ticket"} or "train ticket" in value:
        return "TT"
    return system.strip()


def canonical_service(value: str, system: str = "") -> str:
    from prepare_rcaeval_phase1 import canonical
    return canonical(v1_system_code(system), value)


def collapse_instance(value: str, system: str = "") -> str:
    from prepare_rcaeval_phase1 import canonical
    return re.sub(r"\d+$", "", canonical(v1_system_code(system), value))


def stable_unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def bootstrap_ci(records: list[dict], model_key: str, repeats: int = 10_000, seed: int = 1305) -> dict:
    if not records:
        return {"valid_replicates": 0}
    rng = np.random.default_rng(seed)
    n = len(records)
    values = {k: [] for k in ("hit1_all", "accuracy_answered", "coverage", "hit3", "avg5", "mrr5")}
    for _ in range(repeats):
        sample = [records[i] for i in rng.integers(0, n, size=n)]
        result = metric_bundle(sample, model_key)
        for k in values:
            if result.get(k) is not None and math.isfinite(result[k]):
                values[k].append(result[k])
    return {k: {"low": float(np.quantile(v, .025)), "high": float(np.quantile(v, .975)),
                "valid_replicates": len(v)} if v else None for k, v in values.items()}


def random_baseline(records: list[dict], draws: int = 10_000, repeats: int = 10_000,
                    seed: int = 1305) -> dict:
    if not records:
        return {"n": 0}
    per_case = []
    for r in records:
        case_seed = int(hashlib.sha256((r["case_id"] + "|1305").encode()).hexdigest()[:8], 16)
        n = int(r["n_candidates"])
        if n:
            rng_case = np.random.default_rng(case_seed)
            ranks = rng_case.integers(1, n + 1, size=draws)
            avg5 = np.mean(np.column_stack([ranks <= k for k in range(1, 6)]), axis=1)
            per_case.append([float(np.mean(ranks == 1)), float(np.mean(ranks <= 3)),
                             float(np.mean(avg5)), float(np.mean(np.where(ranks <= 5, 1.0 / ranks, 0.0))), 1.0])
        else:
            per_case.append([0., 0., 0., 0., 0.])
    matrix = np.asarray(per_case, dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.empty((repeats, matrix.shape[1]), dtype=float)
    for i in range(repeats):
        boot[i] = matrix[rng.integers(0, len(matrix), size=len(matrix))].mean(axis=0)
    names = ("hit1", "hit3", "avg5", "mrr5", "coverage")
    return {"n": len(records), "eligible_n": int(sum(r["n_candidates"] > 0 for r in records)),
            "monte_carlo_mean": dict(zip(names, matrix.mean(axis=0).tolist())),
            "ci95": {k: {"low": float(np.quantile(boot[:, i], .025)),
                         "high": float(np.quantile(boot[:, i], .975)),
                         "valid_replicates": repeats}
                     for i, k in enumerate(names)}}


def score_once(dataset: str, feature_root: Path, label_file: Path | None) -> None:
    if not args.user_approved:
        raise RuntimeError("External scoring is gated; obtain approval, then pass --user-approved")
    if os.environ.get("LOGRCA_EXTERNAL_EVAL_APPROVED") != "YES":
        raise RuntimeError("Set LOGRCA_EXTERNAL_EVAL_APPROVED=YES only after the prereg is approved")
    index_rows, conversion_rows = verify_preflight(dataset, feature_root)
    if dataset == "test-b" and (label_file is None or not label_file.is_dir()):
        raise RuntimeError("TEST-B requires the sealed GAIA per-case label directory")
    if dataset == "test-b":
        expected_label_ids = {r["case_id"] for r in index_rows
                              if r.get("system", "").casefold() == "micross"
                              and r.get("source", "").casefold() == "gaia"}
        actual_label_ids = {p.stem for p in label_file.glob("*.bin")}
        if actual_label_ids != expected_label_ids:
            raise RuntimeError("Sealed GAIA label filenames do not exactly match the registered 963 cases")
    OUT.mkdir(parents=True, exist_ok=True)
    sentinel = OUT / f"STARTED_{dataset.upper().replace('-', '_')}.json"
    # Exclusive creation makes the one-shot rule survive process restarts.
    fd = os.open(sentinel, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"started_at": now_local(), "dataset": dataset,
                   "freeze_sha256": sha256(FREEZE), "index_sha256": sha256(INDEXES[dataset][0])}, f)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    prompt_d = load_predictor()
    preds_path = OUT / f"PREDICTIONS_{dataset.upper().replace('-', '_')}.jsonl"
    if dataset == "test-b":
        index_rows = [r for r in index_rows
                      if r.get("system", "").casefold() == "micross"
                      and r.get("source", "").casefold() == "gaia"]
    strata_by_id = {r["case_id"]: r for r in index_rows}
    with preds_path.open("x", encoding="utf-8", newline="\n") as f:
        for row in index_rows:
            case = row["case_id"]
            converted = conversion_rows[case]
            if converted.get("status") == "missing_telemetry":
                pred = {"case_id": case, "dataset": dataset.upper(), "system": row.get("system", "unknown"),
                        "resolution_group": converted.get("resolution_group") or row.get("resolution_group", "unspecified"),
                        "has_trace": converted.get("has_trace") if converted.get("has_trace") is not None else row.get("has_trace", "unspecified"), "n_candidates": 0,
                        "candidate_scope": "unavailable", "candidate_names": [],
                        "root_status": "missing_telemetry", "root_abstain": True,
                        "root_confidence": None, "root_candidates_top5": [], "max_z_top5": [],
                        "stages": {k: {"status": "missing_telemetry", "abstain": True}
                                   for k in ("role", "fault", "root", "impact")},
                        "input_status": "missing_telemetry"}
            else:
                snapshot_path = feature_root / converted["snapshot"]
                if not snapshot_path.is_file():
                    snapshot_path = feature_root / "snapshots" / converted["snapshot"]
                doc = json.loads(snapshot_path.read_text(encoding="utf-8"))
                pred = predict_doc(prompt_d, doc, dataset.upper(), row)
            f.write(json.dumps(pred, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush(); os.fsync(f.fileno())
    predictions_sha = sha256(preds_path)
    opened_at = now_local()
    if dataset == "test-b":
        dump_json(OUT / "OPEN_TEST_B_LABELS.json", {
            "opened_at": opened_at, "timezone": "Asia/Saigon", "dataset": "TEST-B",
            "freeze_sha256": FREEZE_SHA, "index_sha256": INDEXES[dataset][1],
            "predictions_sha256": predictions_sha,
            "note": "Labels opened by scorer only, after prediction file was flushed."})
    # If every TEST-A input is unavailable, report input coverage only: no
    # model accuracy is estimable and there is no reason to open labels.
    if dataset == "test-a" and all(r.get("status") == "missing_telemetry" for r in conversion_rows.values()):
        preds = [json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines()]
        prediction_csv = OUT / "per_case_predictions.csv"
        fields = ["case_id", "dataset", "system", "resolution_group", "has_trace", "n_candidates",
                  "root_status", "root_abstain", "root_confidence", "root_candidates_top5", "max_z_top5", "input_status"]
        exists = prediction_csv.exists()
        with prediction_csv.open("a" if exists else "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            for pred in preds:
                writer.writerow({**pred,
                                 "root_candidates_top5": json.dumps(pred.get("root_candidates_top5", []), ensure_ascii=False),
                                 "max_z_top5": json.dumps(pred.get("max_z_top5", []), ensure_ascii=False)})
        report = {"timestamp": now_local(), "dataset": "TEST-A", "n": len(index_rows),
                  "snapshot_success": 0, "missing_telemetry": len(index_rows), "coverage": 0.0,
                  "accuracy": None,
                  "note": "Không đánh giá được với FREEZE v1 do khung metric 30 giây rỗng; đây không phải độ chính xác của mô hình.",
                  "predictions_sha256": predictions_sha, "freeze_sha256": FREEZE_SHA,
                  "index_sha256": INDEXES[dataset][1], "labels_opened": False}
        dump_json(OUT / "RESULTS_TEST_A.json", report)
        print("TEST-A inputs all missing; wrote coverage-only report without opening labels.")
        return

    if dataset == "test-b":
        from cryptography.fernet import Fernet
        key_path = Path(r"C:\Users\12050\k8s-work\unified_v2\keys\test-labels.key")
        if not key_path.is_file():
            raise RuntimeError("Sealed label decryption key unavailable")
        cipher = Fernet(key_path.read_bytes())
        label_rows = {}
        for case_id in strata_by_id:
            sealed = label_file / f"{case_id}.bin"
            if not sealed.is_file():
                raise RuntimeError(f"Missing sealed GAIA label for indexed case {case_id}")
            payload = json.loads(cipher.decrypt(sealed.read_bytes()))
            label_rows[case_id] = {"root_instance": payload.get("root_instance"),
                                   "root_service": payload.get("root_service")}
    else:
        raise RuntimeError("TEST-A labels are intentionally not opened when inputs are all missing")
    if set(label_rows) != set(strata_by_id):
        raise RuntimeError("Gold label IDs differ from the locked GAIA index subset")
    preds = [json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines()]
    records = []
    for p in preds:
        gold_row = label_rows[p["case_id"]]
        index_row = strata_by_id[p["case_id"]]
        is_gaia = "gaia" in index_row.get("source", "").casefold() or "micross" in index_row.get("system", "").casefold()
        # GAIA's encrypted converter stores the instance-level annotation in
        # `root_service`; retain that exact identifier for the primary score.
        gold_field = ("root_instance" if gold_row.get("root_instance") else "root_service") if is_gaia else "root_service"
        if not gold_row.get(gold_field):
            raise RuntimeError(f"Required gold field {gold_field} is absent for {p['case_id']}")
        system = index_row.get("system", "")
        gold = canonical_service(gold_row[gold_field], system)
        ranking = [canonical_service(x["service"], system) for x in p["root_candidates_top5"]]
        maxz_ranking = [canonical_service(x, system) for x in p["max_z_top5"]]
        answered = p["root_status"] == "ok" and not p["root_abstain"]
        record = {**p, "gold_root": gold, "p1": ranking, "answered": answered,
                  "has_max_z": bool(maxz_ranking), "max_z": maxz_ranking}
        if is_gaia:
            service_gold = canonical_service(gold_row.get("root_service") or gold_row["root_instance"], system)
            record["gold_root_service"] = collapse_instance(service_gold, system)
            record["p1_service"] = stable_unique([collapse_instance(x, system) for x in ranking])
            record["max_z_service"] = stable_unique([collapse_instance(x, system) for x in maxz_ranking])
            record["n_service_candidates"] = len({collapse_instance(x, system) for x in p["candidate_names"]})
        records.append(record)
    groups = {"all": records}
    for key in ("system", "resolution_group", "has_trace"):
        values = sorted({str(r.get(key, "unspecified")) for r in records})
        for value in values:
            groups[f"{key}={value}"] = [r for r in records if str(r.get(key, "unspecified")) == value]
    report = {"timestamp": now_local(), "dataset": dataset.upper(),
              "predictions_sha256": predictions_sha,
              "labels_opened_at": opened_at if dataset == "test-b" else None,
              "freeze_sha256": FREEZE_SHA, "index_sha256": INDEXES[dataset][1],
              "bootstrap": {"repeats": 10_000, "seed": 1305, "unit": "case"}, "groups": {}}
    for group, group_rows in groups.items():
        out = {}
        for method in ("p1", "max_z"):
            out[method] = {"metrics": metric_bundle(group_rows, method),
                           "ci95": bootstrap_ci(group_rows, method)}
        out["random_by_candidate_count"] = random_baseline(group_rows)
        gaia_rows = [r for r in group_rows if "gold_root_service" in r]
        if gaia_rows:
            service_rows = [{**r, "gold_root": r["gold_root_service"], "p1": r["p1_service"],
                             "max_z": r["max_z_service"], "n_candidates": r["n_service_candidates"]}
                            for r in gaia_rows]
            out["gaia_service_level_secondary"] = {
                method: {"metrics": metric_bundle(service_rows, method),
                         "ci95": bootstrap_ci(service_rows, method)}
                for method in ("p1", "max_z")}
            out["gaia_service_level_secondary"]["random_by_candidate_count"] = random_baseline(service_rows)
        report["groups"][group] = out
    dump_json(OUT / f"RESULTS_{dataset.upper().replace('-', '_')}.json", report)
    prediction_csv = OUT / "per_case_predictions.csv"
    fields = ["case_id", "dataset", "system", "resolution_group", "has_trace", "n_candidates",
              "root_status", "root_abstain", "root_confidence", "root_candidates_top5", "max_z_top5", "input_status"]
    exists = prediction_csv.exists()
    with prediction_csv.open("a" if exists else "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        for pred in preds:
            writer.writerow({**pred,
                             "root_candidates_top5": json.dumps(pred.get("root_candidates_top5", []), ensure_ascii=False),
                             "max_z_top5": json.dumps(pred.get("max_z_top5", []), ensure_ascii=False)})
    print(f"Scored {dataset.upper()} once; prediction file SHA-256={predictions_sha}; report written.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run-dev-limit", type=int, help="Run label-free inference on exactly 5 DEV fixtures")
    parser.add_argument("--score-test-a", action="store_true")
    parser.add_argument("--score-test-b", action="store_true")
    parser.add_argument("--features-root", type=Path)
    parser.add_argument("--labels-file", type=Path, help="For TEST-B, directory of sealed GAIA per-case .bin labels")
    parser.add_argument("--user-approved", action="store_true", help="Required after prereg review")
    args = parser.parse_args()
    if args.dry_run_dev_limit is not None:
        if args.score_test_a or args.score_test_b:
            parser.error("DEV dry-run cannot be combined with TEST scoring")
        dry_run(args.dry_run_dev_limit)
    elif args.score_test_a ^ args.score_test_b:
        if not args.features_root:
            parser.error("TEST scoring requires --features-root")
        if args.score_test_b and not args.labels_file:
            parser.error("TEST-B scoring requires --labels-file pointing to sealed GAIA labels")
        score_once("test-a" if args.score_test_a else "test-b", args.features_root, args.labels_file)
    else:
        parser.error("Choose exactly one mode: --dry-run-dev-limit 5, --score-test-a, or --score-test-b")
