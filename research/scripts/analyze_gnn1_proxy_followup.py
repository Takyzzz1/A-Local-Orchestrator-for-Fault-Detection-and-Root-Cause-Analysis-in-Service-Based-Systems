"""Audit missing source observations and compare frozen proxy models by incident."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from diagnose_gnn1_sandbox_proxy import write_csv


KEY = ("split", "group_id", "target_entity_id", "prediction_time")
MODELS = ("gru_only", "gatv2_gru")
BUDGET = 0.10


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def index(rows):
    keyed = {tuple(row[key] for key in KEY): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError("Duplicate prediction identity")
    return keyed


def measures(labels, scores):
    false_alarm, recall, _ = roc_curve(labels, scores, drop_intermediate=False)
    precision, pr_recall, _ = precision_recall_curve(labels, scores)
    return np.array([max(recall[false_alarm <= BUDGET]), auc(pr_recall, precision)])


def paired_intervals(labels, scores, groups, draws=2000):
    partitions = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    rng = np.random.default_rng(1305)
    estimates = []
    for _ in range(draws):
        selected = np.concatenate([partitions[i] for i in rng.integers(len(partitions), size=len(partitions))])
        if len(np.unique(labels[selected])) < 2:
            continue
        estimates.append([measures(labels[selected], score[selected]) for score in scores])
    estimates = np.array(estimates)
    point = np.array([measures(labels, score) for score in scores])
    return {
        "method": "paired group bootstrap; Validation threshold reselected under common FAR cap per draw",
        "draws": len(estimates), "validation_groups": len(partitions), "false_alarm_cap": BUDGET,
        "metrics_in_order": ["recall_at_false_alarm_cap", "pr_auc_trapezoid"],
        "model_order": MODELS, "point_estimates": point.tolist(),
        "model_interval_95": np.quantile(estimates, [.025, .975], axis=0).tolist(),
        "gru_minus_gat": (point[0] - point[1]).tolist(),
        "gru_minus_gat_interval_95": np.quantile(estimates[:, 0] - estimates[:, 1], [.025, .975], axis=0).tolist(),
    }


def inventory(row, root):
    bundle = (root / row["source_bundle"]).resolve()
    path = (bundle / row["source_file"]).resolve()
    if bundle.parent != root.resolve() or path.parent != bundle:
        raise ValueError("Raw evidence path escapes its bundle")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
        raise ValueError("Source evidence changed")
    trace = json.loads(raw)
    if (trace["split"], trace["group_id"]) != (row["split"], row["group_id"]):
        raise ValueError("Source group changed")
    phase = trace.get("phases", {}).get("fault", {})
    windows = phase.get("frames", []) or trace.get("fault", {}).get("runtime_metrics", [])
    uid, cutoff = row["target_entity_id"], float(row["prediction_time"])
    on_time = [window for window in windows if window["observed_at"] <= window["available_at"] < cutoff]
    exact = [
        window for window in on_time
        if uid in window.get("telemetry_by_entity", {})
        or any(obj["uid"] == uid for obj in window.get("objects", []))
        or uid in (value for key, value in window.items() if key.endswith(("_id", "_uid")))
        or (row["target_entity_class"] == "Certificate" and window.get("peer_sha256")
            and uid == f"{row['group_id']}/certificate/{window['peer_sha256']}")
    ]
    scope = ("exact_uid_topology_or_timing_only" if exact else "context_or_shared_path_without_exact_uid")
    result = {
        **row, "raw_path": path.relative_to(root.parent).as_posix(),
        "source_windows": len(windows), "windows_available_before_cutoff": len(on_time),
        "exact_uid_context_windows": len(exact), "source_status": scope,
        "terminal_witness_input_eligible": False, "independent_label_status": "pending",
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--errors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "results"
    baseline = index([r for r in read_rows(args.baseline / "validation-predictions.csv") if r["model"] == "gru_only"])
    current = read_rows(args.current / "validation-predictions.csv")
    models = [index([r for r in current if r["model"] == model]) for model in MODELS]
    keys = list(baseline)
    if any(set(model) != set(keys) for model in models) or any(key[0] != "validation" for key in keys):
        raise ValueError("Validation prediction identities differ")
    labels = np.array([int(baseline[key]["reference_label"]) for key in keys])
    if any(int(model[key]["reference_label"]) != label
           for model in models for key, label in zip(keys, labels, strict=True)):
        raise ValueError("Checkpoint predictions disagree on reference labels")
    scores = [np.array([float(model[key]["score"]) for key in keys]) for model in models]
    comparison = paired_intervals(labels, scores, np.array([key[1] for key in keys]))
    report = json.loads((args.current / "report.json").read_bytes())
    thresholds = [report["models"][name]["validation_false_alarm_budgets"]["0.1"]["threshold"] for name in MODELS]
    baseline_scores = np.array([float(baseline[key]["score"]) for key in keys])
    misses = [r for r in read_rows(args.errors / "error-evidence.csv") if r["error"] == "FN"]
    missing, early = [], []
    for row in misses:
        key = tuple(row[field] for field in KEY)
        if row["telemetry_status"] != "earlier_failed_observation":
            missing.append(inventory(row, root))
            continue
        score = float(baseline[key]["score"])
        result = {**row, "baseline_rank_desc": int(np.sum(baseline_scores > score) + 1)}
        for name, model, all_scores, threshold in zip(MODELS, models, scores, thresholds, strict=True):
            value = float(model[key]["score"])
            result.update({f"{name}_score": value, f"{name}_rank_desc": int(np.sum(all_scores > value) + 1),
                           f"{name}_threshold": threshold, f"{name}_detected": value >= threshold})
        early.append(result)
    if (len(missing), len(early)) != (91, 20):
        raise ValueError("Expected the fixed 91/20 false-negative cohorts")
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "missing-observation-source-audit.csv", missing)
    write_csv(args.output / "early-signal-score-ranks.csv", early)
    (args.output / "report.json").write_text(json.dumps({
        "label_status": "sandbox proxy pending independent review", "test_materialized": False,
        "missing_observation_source_status": dict(Counter(r["source_status"] for r in missing)),
        "missing_observation_classes": dict(Counter(r["target_entity_class"] for r in missing)),
        "early_signal_detected": {model: sum(r[f"{model}_detected"] for r in early) for model in MODELS},
        "comparison": comparison,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
