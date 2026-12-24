"""Check adapter parity against A4 inference and T3's saved cohort metrics."""
from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_a4
from logrca.a4_inference import _inference_bundle, predict_a4_incident
from logrca.app_wiring import A4_DIR, a4_checkpoint_manifest

ATOL = 1e-5
METRIC_ATOL = 1e-12


def _row_prediction(result: dict) -> dict:
    return {
        "fault": [result["fault_by_phase"][phase] for phase in ("baseline", "symptoms")],
        "root": {entry["uid"]: entry["score"] for entry in result["root_ranking"]},
        "impact": {entry["uid"]: entry["logit"] for entry in result["impact_per_node"]},
    }


def _assert_adapter_parity(rows: list[dict], bundle) -> float:
    expected = train_a4.predict(rows, "graph", bundle)["cascade"]
    maximum = 0.0
    for index, row in enumerate(rows):
        actual = predict_a4_incident(row)
        if actual.get("status") not in {"ok", "degraded"}:
            raise AssertionError(f"{row['incident_id']}: adapter status {actual.get('status')}: {actual.get('reason')}")
        values = _row_prediction(actual)
        differences = [
            np.max(np.abs(np.asarray(values["fault"]) - expected["fault"][index])),
            np.max(np.abs([values["root"][uid] - score for uid, score in zip(row["candidates"], expected["root"][index])])),
            np.max(np.abs([values["impact"][uid] - score for uid, score in zip(row["downstream"], expected["impact"][index])])),
        ]
        maximum = max(maximum, *(float(value) for value in differences))
    if maximum > ATOL:
        raise AssertionError(f"Adapter/direct A4 prediction difference {maximum} exceeds {ATOL}")
    return maximum


def _assert_saved_metrics(cohort: str, rows: list[dict], bundle) -> tuple[float, dict]:
    direct = train_a4.predict(rows, "graph", bundle)["cascade"]
    _, labels = train_a4.frame(rows, "graph")
    saved = json.loads((A4_DIR / f"holdout-{cohort}.json").read_text(encoding="utf-8"))
    reference = saved["strata"][cohort]["tasks"]
    deltas = {}
    for task in train_a4.TASKS:
        measured = train_a4.prior.metrics(task, labels[task].numpy(), direct[task])
        expected = reference[task]["point"]["cascade.graph"]
        for metric, value in measured.items():
            if metric not in expected or not isinstance(value, (float, int)):
                continue
            delta = abs(float(value) - float(expected[metric]))
            deltas[f"{task}.{metric}"] = delta
            if delta > METRIC_ATOL:
                raise AssertionError(
                    f"{cohort} saved {task}.{metric} differs by {delta}, tolerance {METRIC_ATOL}"
                )
    return max(deltas.values(), default=0.0), deltas


def verify() -> dict:
    manifest = a4_checkpoint_manifest()
    if not manifest["verified"]:
        raise AssertionError("A4 checkpoint SHA-256 verification failed")
    policy, policy_sha = train_a4.policy()
    if policy_sha != manifest["a4_sha256"]:
        raise AssertionError("A4 feature policy SHA differs from the refit manifest")
    bundle, checkpoint_sha, _ = _inference_bundle()

    development = train_a4.development(policy)
    dev_delta = _assert_adapter_parity(development, bundle)

    t3_path = ROOT / "runs/rebuild/phase4x/T3_A4_ARTIFACTS.json"
    t3 = json.loads(t3_path.read_text(encoding="utf-8"))
    scheduler = [json.loads(line) for line in
                 (ROOT / "runs/rebuild/phase4x/scheduler-a4-t3.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    if not t3.get("recorded_at") or not scheduler or scheduler[-1].get("event") != "t3_sequence_finished":
        raise AssertionError("T3 completion provenance is missing")
    for artifact in ("A4/FREEZE.json", "A4/OPENED-v4.json", "A4/holdout-v4.json",
                     "A4/OPENED-v5.json", "A4/holdout-v5.json"):
        expected = t3.get("sha256", {}).get(artifact)
        actual = hashlib.sha256((ROOT / "runs/rebuild/phase4x" / artifact).read_bytes()).hexdigest()
        if not expected or actual != expected:
            raise AssertionError(f"T3 completion artifact hash mismatch: {artifact}")
    holdout_results = {}
    for cohort, expected_rows in (("v4", 108), ("v5", 30)):
        rows = train_a4.records(cohort, "sealed")
        if len(rows) != expected_rows:
            raise AssertionError(f"T3-evaluated {cohort} row count differs: {len(rows)}")
        parity_delta = _assert_adapter_parity(rows, bundle)
        metric_delta, metrics = _assert_saved_metrics(cohort, rows, bundle)
        holdout_results[cohort] = {
            "rows": len(rows), "scope": "out-of-sample",
            "prediction_max_abs_difference": parity_delta,
            "saved_metric_max_abs_difference": metric_delta,
            "saved_metric_differences": metrics,
            "t3_completed_at": json.loads((A4_DIR / f"holdout-{cohort}.json").read_text(encoding="utf-8"))["completed_at"],
        }
    return {
        "status": "REPRODUCED", "checkpoint_sha256": checkpoint_sha,
        "a4_policy_sha256": policy_sha, "tolerance_logits": ATOL,
        "tolerance_saved_metrics": METRIC_ATOL,
        "development": {"rows": len(development), "scope": "in-sample",
                        "prediction_max_abs_difference": dev_delta,
                        "comparison": "adapter versus train_a4.predict using the same frozen refit"},
        "t3_holdouts": holdout_results,
        "holdout_read_permission_basis": "T3_A4_ARTIFACTS.json records the completed T3 sequence",
        "t3_artifacts_sha256": t3.get("sha256"),
    }


if __name__ == "__main__":
    result = verify()
    output = ROOT / "docs" / "a4-inference" / "verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))
