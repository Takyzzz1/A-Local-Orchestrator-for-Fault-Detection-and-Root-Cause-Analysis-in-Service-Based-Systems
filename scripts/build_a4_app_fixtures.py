"""Build sanitized incident inputs for the local A4 replay app."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import train_a4
from logrca.a4_inference import predict_a4_incident
from logrca.app_wiring import A4_DIR, a4_checkpoint_manifest

OUT = ROOT / "data/app-fixtures/a4_incidents.jsonl"
MANIFEST = ROOT / "data/app-fixtures/manifest.json"
T3_ROOT = ROOT / "runs/rebuild/phase4x"


def verify_t3_finished() -> dict:
    t3 = json.loads((T3_ROOT / "T3_A4_ARTIFACTS.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (T3_ROOT / "scheduler-a4-t3.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    if not t3.get("recorded_at") or not events or events[-1].get("event") != "t3_sequence_finished":
        raise RuntimeError("T3 is not recorded as complete; holdout fixtures are forbidden")
    required = ("A4/FREEZE.json", "A4/OPENED-v4.json", "A4/holdout-v4.json",
                "A4/OPENED-v5.json", "A4/holdout-v5.json")
    for relative in required:
        wanted = t3.get("sha256", {}).get(relative)
        actual = hashlib.sha256((T3_ROOT / relative).read_bytes()).hexdigest()
        if not wanted or actual != wanted:
            raise RuntimeError(f"T3 completion provenance mismatch: {relative}")
    return t3


def inference_input(row: dict) -> dict:
    common = {
        "cohort": row["cohort"], "incident_id": row["incident_id"], "family": row["family"],
        "candidates": row["candidates"], "downstream": row["downstream"],
        "dependency_edges": row["dependency_edges"],
        "edges_available_at": row["edges_available_at"], "prediction_cutoff": row["prediction_cutoff"],
    }
    if row["cohort"] == "v4":
        # Retain only the exact baseline[-1] and symptoms[0] windows consumed by A4.
        common["baseline"] = [row["baseline"][-1]]
        common["symptoms"] = [row["symptoms"][0]]
    else:
        common["observed_baseline"] = row["observed_baseline"]
        common["observed_symptoms"] = row["observed_symptoms"]
    return common


def build() -> tuple[list[dict], dict]:
    if not a4_checkpoint_manifest().get("verified"):
        raise RuntimeError("A4 checkpoint hashes are not verified")
    policy, policy_sha = train_a4.policy()
    development = train_a4.development(policy)
    # Verify T3's final marker and hash manifest before opening any sealed bundle.
    t3 = verify_t3_finished()
    holdout_v4 = train_a4.records("v4", "sealed")
    holdout_v5 = train_a4.records("v5", "sealed")
    expected = {("dev", "v4"): 108, ("dev", "v5"): 60,
                ("sealed", "v4"): 108, ("sealed", "v5"): 30}
    grouped = {
        ("dev", "v4"): [row for row in development if row["cohort"] == "v4"],
        ("dev", "v5"): [row for row in development if row["cohort"] == "v5"],
        ("sealed", "v4"): holdout_v4, ("sealed", "v5"): holdout_v5,
    }
    records = []
    for (split, cohort), rows in grouped.items():
        if len(rows) != expected[(split, cohort)]:
            raise ValueError(f"Unexpected {split}/{cohort} fixture count: {len(rows)}")
        for row in rows:
            incident = inference_input(row)
            prediction = predict_a4_incident(incident)
            if prediction["status"] not in {"ok", "degraded"}:
                raise ValueError(f"{row['incident_id']} adapter status {prediction['status']}: {prediction.get('reason')}")
            records.append({
                "incident_id": row["incident_id"], "family": row["family"],
                "data_tier": "v4 simpler" if cohort == "v4" else "v5 harder",
                "cohort": cohort,
                "prediction_scope": "in-sample" if split == "dev" else "out-of-sample",
                "incident": incident,
                "prediction": prediction,
                "input_contains_ground_truth_labels": False,
            })
    records.sort(key=lambda row: (row["cohort"], row["prediction_scope"], row["incident_id"]))
    if len({row["incident_id"] for row in records}) != len(records):
        raise ValueError("Duplicate incident IDs across fixture splits")
    body = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records)
    manifest = {
        "status": "verified",
        "fixture_file": OUT.relative_to(ROOT).as_posix(),
        "fixture_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "a4_policy_sha256": policy_sha,
        "checkpoint_sha256": a4_checkpoint_manifest()["checkpoints"]["all-dev-graph.pt"]["sha256"],
        "counts": {
            "in_sample": sum(row["prediction_scope"] == "in-sample" for row in records),
            "out_of_sample_t3_evaluated": sum(row["prediction_scope"] == "out-of-sample" for row in records),
            "v4": sum(row["cohort"] == "v4" for row in records),
            "v5": sum(row["cohort"] == "v5" for row in records),
        },
        "t3_completed_at": t3["recorded_at"],
        "t3_holdout_metrics_sha256": {
            "v4": t3["sha256"]["A4/holdout-v4.json"],
            "v5": t3["sha256"]["A4/holdout-v5.json"],
        },
        "unopened_holdout_included": False,
        "ground_truth_labels_in_fixture_inputs": False,
    }
    return records, manifest


if __name__ == "__main__":
    records, manifest = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records), encoding="utf-8")
    # Account for Windows newline translation by hashing the persisted bytes.
    manifest["fixture_sha256"] = hashlib.sha256(OUT.read_bytes()).hexdigest()
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": manifest}, ensure_ascii=True, indent=2))
