"""Choose a fault threshold on group-OOF Train scores and evaluate it once on Validation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from gnn1_precutoff_telemetry import joint_probe_at
from train_gnn1_dynamic_reviewed import KEY, LABELS, load_approved, materialize, rows_key


def metrics(rows, threshold):
    tn = fp = fn = tp = 0
    by_group = defaultdict(list)
    for row in rows:
        actual = int(row["label"])
        predicted = float(row["score"]) >= threshold
        if actual and predicted:
            tp += 1
        elif actual:
            fn += 1
        elif predicted:
            fp += 1
        else:
            tn += 1
        by_group[row["group_id"]].append(actual == int(predicted))
    return {
        "rows": len(rows), "groups": len(by_group), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tn + tp) / max(len(rows), 1),
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "fault_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "false_alarm_rate": fp / max(fp + tn, 1),
        "group_mean_accuracy": sum(sum(value) / len(value) for value in by_group.values()) / max(len(by_group), 1),
    }


def group_bootstrap(rows, threshold, draws=4000):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group_id"]].append(row)
    names = sorted(by_group)
    rng = random.Random(1305)
    estimates = []
    for _ in range(draws):
        sample = [row for _ in names for name in [rng.choice(names)] for row in by_group[name]]
        result = metrics(sample, threshold)
        estimates.append([result[key] for key in ("accuracy", "precision", "recall", "fault_f1", "false_alarm_rate")])
    columns = list(zip(*estimates, strict=True))
    intervals = {}
    for index, name in enumerate(("accuracy", "precision", "recall", "fault_f1", "false_alarm_rate")):
        ordered = sorted(columns[index])
        intervals[name] = [ordered[int(.025 * (draws - 1))], ordered[int(.975 * (draws - 1))]]
    return {"method": "group bootstrap by independent incident group", "draws": draws,
            "validation_groups": len(names), "confidence_interval_95": intervals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--false-alarm-cap", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 < args.false_alarm_cap <= 1:
        raise SystemExit("False-alarm cap must be in (0, 1]")

    report = json.loads((args.run / "report.json").read_bytes())
    if (report.get("status") != "trained_supervised_development" or report.get("test_materialized") is not False
            or not report.get("scores_for_gnn2")):
        raise SystemExit("Expected a reviewed development run with group-OOF scores and Test closed")
    if hashlib.sha256(args.review.read_bytes()).hexdigest() != report["review_sha256"]:
        raise SystemExit("Review checksum differs from the training run")
    scores_path = args.run / "gnn1-scores-for-gnn2.jsonl"
    score_blob = scores_path.read_bytes()
    if hashlib.sha256(score_blob).hexdigest() != report["scores_for_gnn2"]["sha256"]:
        raise SystemExit("OOF score checksum mismatch")

    approved, source = load_approved(args.dataset, args.review, set(report["classes"]),
                                     report["independent_group_floors"])
    if source["history_sha256"] != report["history_sha256"]:
        raise SystemExit("Feature-history checksum differs from the training run")
    data = materialize(
        approved, source,
        precutoff_telemetry=report.get("precutoff_telemetry", False),
        access_telemetry=report.get("access_telemetry"),
        consumer_telemetry=report.get("consumer_telemetry"),
        route_controller_telemetry=report.get("route_controller_telemetry"),
        rbac_telemetry=report.get("rbac_telemetry"),
        dependency_telemetry=report.get("dependency_telemetry"),
        joint_probe_telemetry=report.get("joint_probe_telemetry"),
        require_joint_probe=report.get("require_joint_probe", False),
    )
    labels = {rows_key(item): int(LABELS[approval["proposed_label"]]) for item, approval in approved}
    probe_complete = {}
    if report.get("joint_probe_telemetry") == "observed":
        source_cache = {}
        results_root = (Path(__file__).resolve().parents[1] / "results").resolve()
        for item, _ in approved:
            key = rows_key(item)
            bundle = (results_root / item["source_bundle"]).resolve()
            if bundle.parent != results_root:
                raise SystemExit("Source bundle escapes results/")
            path = (bundle / item["source_file"]).resolve()
            if path.parent != bundle:
                raise SystemExit("Source evidence path escapes bundle")
            cache_key = (item["source_bundle"], item["source_file"])
            if cache_key not in source_cache:
                source_cache[cache_key] = json.loads(path.read_bytes())
            trace = source_cache[cache_key]
            states = [joint_probe_at(trace, item, float(window["cutoff"])) for window in item["windows"]]
            probe_complete[key] = bool(states) and all(state is not None for state in states)
    scores = [json.loads(line) for line in score_blob.splitlines()]
    by_key = {tuple(str(row[field]) for field in KEY): row for row in scores}
    if len(by_key) != len(scores) or set(by_key) != set(labels):
        raise SystemExit("OOF score identities do not exactly cover the reviewed labels")
    train = [{"group_id": row["group_id"], "label": labels[key], "score": float(row["anomaly_probability"]),
              "probe_complete": probe_complete.get(key, True)}
             for key, row in by_key.items() if row["split"] == "train"]
    validation = [{"key": key, **{field: row[field] for field in KEY}, "group_id": row["group_id"],
                   "label": labels[key], "score": float(row["anomaly_probability"]),
                   "probe_complete": probe_complete.get(key, True)}
                  for key, row in by_key.items() if row["split"] == "validation"]
    if not train or not validation or {row["label"] for row in train} != {0, 1}:
        raise SystemExit("Both labels and both development splits are required")

    candidates = sorted({row["score"] for row in train} | {max(row["score"] for row in train) + 1e-7})
    feasible = [(threshold, metrics(train, threshold)) for threshold in candidates]
    feasible = [(threshold, result) for threshold, result in feasible
                if result["false_alarm_rate"] <= args.false_alarm_cap]
    if not feasible:
        raise SystemExit("No Train-OOF threshold meets the false-alarm cap")
    threshold, train_result = max(
        feasible,
        key=lambda item: (item[1]["recall"], item[1]["precision"],
                          -item[1]["false_alarm_rate"], item[0]),
    )
    probe_train = [row for row in train if row["probe_complete"]]
    probe_threshold, probe_train_result = threshold, train_result
    if probe_train:
        probe_candidates = sorted({row["score"] for row in probe_train}
                                  | {max(row["score"] for row in probe_train) + 1e-7})
        probe_feasible = [(value, metrics(probe_train, value)) for value in probe_candidates]
        probe_feasible = [(value, result) for value, result in probe_feasible
                          if result["false_alarm_rate"] <= args.false_alarm_cap]
        if probe_feasible:
            probe_threshold, probe_train_result = max(
                probe_feasible,
                key=lambda item: (item[1]["recall"], item[1]["precision"],
                                  -item[1]["false_alarm_rate"], item[0]),
            )
    validation_default = metrics(validation, 0.5)
    validation_selected = metrics(validation, threshold)
    validation_probe_complete = [row for row in validation if row["probe_complete"]]
    validation_probe_complete_selected = metrics(validation_probe_complete, probe_threshold)
    validation_by_class = {}
    for cls in sorted({row["target_entity_class"] for row in validation}):
        subset = [row for row in validation if row["target_entity_class"] == cls]
        validation_by_class[cls] = {
            "default_0_5": metrics(subset, 0.5),
            "train_oof_threshold": metrics(subset, threshold),
        }
    report_out = {
        "status": "evaluated_group_oof_threshold_on_validation",
        "test_materialized": False,
        "model": report["scores_for_gnn2"]["model"],
        "folds": report["scores_for_gnn2"]["folds"],
        "selection": "max Train group-OOF recall, then precision, subject to the declared false-alarm cap",
        "false_alarm_cap": args.false_alarm_cap,
        "threshold": threshold,
        "train_oof_metrics_at_selected_threshold": train_result,
        "probe_complete_threshold_selected_from_train_oof": probe_threshold,
        "probe_complete_train_oof_metrics": probe_train_result,
        "validation_metrics_at_default_0_5": validation_default,
        "validation_metrics_at_train_oof_threshold": validation_selected,
        "validation_probe_complete_rows": len(validation_probe_complete),
        "validation_probe_complete_metrics_at_probe_complete_train_oof_threshold": validation_probe_complete_selected,
        "validation_metrics_by_class": validation_by_class,
        "validation_group_bootstrap": group_bootstrap(validation, threshold),
        "validation_probe_complete_group_bootstrap": group_bootstrap(validation_probe_complete, probe_threshold),
        "source_history_sha256": report["history_sha256"],
        "review_sha256": report["review_sha256"],
        "oof_scores_sha256": hashlib.sha256(score_blob).hexdigest(),
        "validation_misses": [
            {**{field: row[field] for field in KEY}, "score": row["score"], "label": row["label"]}
            for row in validation if row["label"] == 1 and row["score"] < threshold
        ],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(json.dumps(report_out, indent=2) + "\n", encoding="utf-8")
    with (args.output / "validation-predictions.csv").open("x", newline="", encoding="utf-8") as stream:
        fields = [*KEY, "group_id", "reference_label", "anomaly_probability", "threshold",
                  "predicted_label", "probe_complete"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in validation:
            writer.writerow({**{field: row[field] for field in KEY}, "group_id": row["group_id"],
                             "reference_label": row["label"], "anomaly_probability": row["score"],
                             "threshold": threshold, "predicted_label": int(row["score"] >= threshold),
                             "probe_complete": row["probe_complete"]})


if __name__ == "__main__":
    main()
