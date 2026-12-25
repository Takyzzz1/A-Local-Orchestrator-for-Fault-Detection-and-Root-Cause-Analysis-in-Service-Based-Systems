"""Create all FREEZE-v1 predictions first, then decrypt each sealed label once."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_converter(path: Path):
    spec = importlib.util.spec_from_file_location("pilot_freeze_v1_converter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the registered FREEZE-v1 converter")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def first_metric_time(path: Path) -> float:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream), None)
    if not row:
        raise ValueError(f"no telemetry rows in {path}")
    return float(row["time"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--secret-key", type=Path, required=True)
    parser.add_argument("--age-exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    release = args.release_root.resolve()
    pilot_root = Path(__file__).resolve().parents[3]
    os.environ["LOGRCA_ROOT"] = str(release)
    sys.path.insert(0, str(release / "src"))
    sys.path.insert(0, str(pilot_root))
    from logrca import prompt_d
    from collection.kit.label_seal import scorer_decrypt

    converter_path = Path(__file__).resolve().parents[3] / "references/freeze-v1-hotel/convert_hotel_snapshot.py"
    converter = load_converter(converter_path)
    freeze_path = release / "experiments/logrca-product-freeze-20261209/FREEZE.json"
    freeze_sha = digest(freeze_path)
    # config() checks FREEZE against the release's adjacent FREEZE.sha256.
    prompt_d.config()

    slot_order = ["pilot-05", "reserve-04", "pilot-07", "pilot-08", "pilot-02",
                  "reserve-03", "reserve-02", "pilot-06", "pilot-03", "pilot-04",
                  "pilot-01", "reserve-01"]
    plan_by_id = {path.stem: json.loads(path.read_text(encoding="utf-8"))
                  for path in args.plans.glob("*.json")}
    if set(plan_by_id) != set(slot_order):
        raise ValueError("plan set does not match the preregistered 12 slots")
    plans = [plan_by_id[case_id] for case_id in slot_order]
    out = args.output.resolve()
    if (out / "PREDICTIONS_MANIFEST.json").exists():
        raise SystemExit("refusing a second scoring pass: prediction manifest already exists")
    prediction_dir = out / "predictions"
    snapshot_dir = out / "snapshots"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    predictions: list[dict[str, Any]] = []
    case_start: dict[str, float] = {}

    # This entire pass is label-blind. No labels/ path is read or listed.
    for plan in plans:
        case_id = plan["case_id"]
        source = args.campaign / "cases" / case_id / "continuous"
        start = first_metric_time(source / "metrics.csv")
        tc = start + float(plan["onset_seconds"])
        case_start[case_id] = start
        doc = converter.convert(source, case_id, tc)
        analysis = prompt_d.analyze(doc, method="p1")
        root_stage = analysis.get("stages", {}).get("root", {})
        ranking = []
        entity_ids = doc["entity_ids"]
        for i, item in enumerate(root_stage.get("ranking", []), 1):
            node = int(item["node"])
            ranking.append({"rank": i, "service": entity_ids[node],
                            "score": float(item["confidence"])})
        windows = analysis.get("stages", {}).get("fault", {}).get("windows", [])
        if root_stage.get("status") == "degraded":
            prediction_status = "degraded"
        elif root_stage.get("abstain"):
            prediction_status = "abstain"
        else:
            prediction_status = "ok"
        prediction = {
            "case_id": case_id,
            "model": "FREEZE v1 via logrca.prompt_d.analyze(method='p1')",
            "method": "p1",
            "status": prediction_status,
            "ranking": ranking,
            "alert": any(bool(x) for x in windows),
            "tc_rule": "first metrics.csv timestamp + preregistered onset offset",
            "tc_unix_seconds": tc,
            "freeze_sha256": freeze_sha,
            "snapshot_sha256": None,
        }
        snapshot_path = snapshot_dir / f"{case_id}.json"
        snapshot_path.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":")) + "\n", encoding="utf-8")
        prediction["snapshot_sha256"] = digest(snapshot_path)
        prediction_path = prediction_dir / f"{case_id}.json"
        prediction_path.write_text(json.dumps(prediction, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
        predictions.append({"case_id": case_id,
                            "prediction_path": prediction_path.name,
                            "prediction_sha256": digest(prediction_path),
                            "snapshot_sha256": prediction["snapshot_sha256"],
                            "tc_unix_seconds": tc,
                            "status": prediction["status"]})

    pred_manifest = {"phase": "all predictions frozen before any label decryption",
                     "freeze_sha256": freeze_sha, "method": "p1",
                     "predictions": predictions}
    pred_manifest_path = out / "PREDICTIONS_MANIFEST.json"
    pred_manifest_path.write_text(json.dumps(pred_manifest, indent=2, sort_keys=True) + "\n",
                                  encoding="utf-8")
    manifest_frozen_sha = digest(pred_manifest_path)

    # One hash-gated decryption per case with a ciphertext in its case manifest.
    scores = []
    audit_path = out / "label_decrypt_audit.jsonl"
    for plan in plans:
        case_id = plan["case_id"]
        case_dir = args.campaign / "cases" / case_id
        case_manifest = json.loads((case_dir / "case_manifest.json").read_text(encoding="utf-8"))
        label_rel = next((name for name in case_manifest["files"]
                          if name.startswith("labels/") and name.endswith(".json.age")), None)
        if label_rel is None:
            scores.append({"case_id": case_id, "scored": False,
                           "reason": "no encrypted label (fail-stop slot)"})
            continue
        label_path = case_dir / label_rel
        expected_sha = case_manifest["files"][label_rel]["sha256"]
        prediction_path = prediction_dir / f"{case_id}.json"
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
        # scorer_decrypt verifies the exact ciphertext hash before its single decrypt.
        label = scorer_decrypt(label_path, expected_sha, args.secret_key, audit_path,
                               age_exe=str(args.age_exe))
        ids = [str(item["service"]) for item in prediction["ranking"]]
        target = str(label["service"])
        windows = prediction["alert"]
        record = {
            "case_id": case_id,
            "scored": True,
            "gate_valid": bool(case_manifest.get("valid", False)),
            "fault": label["fault"],
            "target_service_rank": ids.index(target) + 1 if target in ids else None,
            "ranked_services": ids,
            "sham_alert": bool(windows) if label.get("fault") == "SHAM" else None,
            "onset_offset_seconds_from_first_metric": float(label["onset_unix_seconds"]) - case_start[case_id],
            "trace_affected_services": label.get("trace_affected_services", []),
            "prediction_sha256": digest(prediction_path),
            "ciphertext_sha256": expected_sha,
        }
        scores.append(record)

    result = {"freeze_sha256": freeze_sha,
              "prediction_manifest_sha256": manifest_frozen_sha,
              "prediction_count": len(predictions),
              "label_decrypt_count": len([row for row in scores if row.get("scored")]),
              "scores": scores}
    (out / "PILOT_SCORE.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                                          encoding="utf-8")
    print(json.dumps({"freeze_sha256": freeze_sha,
                      "prediction_manifest_sha256": manifest_frozen_sha,
                      "prediction_count": len(predictions),
                      "label_decrypt_count": result["label_decrypt_count"],
                      "score_count": len(scores)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
