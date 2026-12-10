"""Score reserved access groups using frozen proxy checkpoints and thresholds."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from analyze_gnn1_proxy_followup import MODELS, read_rows
from compare_gnn1_access_ablation import captures
from diagnose_gnn1_sandbox_proxy import metrics, write_csv
from gnn1_precutoff_telemetry import ACCESS_FEATURES, CONSUMER_FEATURES, CONSUMER_STATES, FEATURES
from train_gnn1_dynamic_reviewed import (
    DynamicEntityAnomalyModel, LABELS, load_approved, materialize,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("fitted-dataset", "reserved-dataset", "bundle", "masked", "observed", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--kind", choices=("access", "consumer"), default="access")
    args = parser.parse_args()
    channel = f"{args.kind}_telemetry"
    states = ("missing", "allowed", "denied") if args.kind == "access" else CONSUMER_STATES
    direct_state = "denied" if args.kind == "access" else "config_startup_error"
    state_key = f"{args.kind}_state"
    torch.set_num_threads(1)
    fitted_report = json.loads((args.fitted_dataset / "report.json").read_bytes())
    fitted_path = args.fitted_dataset / "label-review.csv"
    reserved_path = args.reserved_dataset / "label-review.csv"
    old = read_rows(fitted_path)
    new = read_rows(reserved_path)
    for key in ("group_id", "target_entity_id", "source_bundle"):
        if {row[key] for row in old} & {row[key] for row in new}:
            raise ValueError(f"Reserved data overlaps fitted data in {key}")
    groups, probes = captures(args.bundle, kind=args.kind)
    if {row["group_id"]: row["split"] for row in new} != groups:
        raise ValueError("Reserved dataset does not match the capture manifest")
    all_predictions, per_group = [], []
    arms = {}
    for mode in ("masked", "observed"):
        path = getattr(args, mode)
        run = json.loads((path / "report.json").read_bytes())
        diagnostic = json.loads((path / "validation" / "report.json").read_bytes())
        if (run["status"] != "trained_sandbox_proxy_pilot" or run[channel] != mode
                or run["test_materialized"] is not False or diagnostic["test_materialized"] is not False
                or run["history_sha256"] != fitted_report["history_sha256"]
                or run["review_sha256"] != hashlib.sha256(fitted_path.read_bytes()).hexdigest()):
            raise ValueError("Frozen arm provenance differs from the fitted dataset")
        eligible, report = load_approved(args.reserved_dataset, reserved_path,
                                         {row["target_entity_class"] for row in new},
                                         {"train": 1, "validation": 1}, sandbox_proxy=True)
        data = materialize(eligible, report, precutoff_telemetry=run["precutoff_telemetry"],
                           access_telemetry=run.get("access_telemetry"),
                           consumer_telemetry=run.get("consumer_telemetry"))
        grouped_records = [
            (meta, review, history)
            for split in ("train", "validation")
            for (meta, review), (history, _, _) in zip(
                (row for row in eligible if row[0]["split"] == split), data[split], strict=True
            )
        ]
        if len(grouped_records) != len(new):
            raise ValueError("Reserved rows were dropped during preprocessing")
        summaries = {}
        for name in MODELS:
            checkpoint_path = path / f"{name}.pt"
            digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            saved = diagnostic["models"][name]
            if digest != run["runs"][name]["checkpoint_sha256"] or digest != saved["checkpoint_sha256"]:
                raise ValueError("Checkpoint and frozen threshold diagnostics disagree")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            columns = tuple(fitted_report["model_feature_columns"])
            if run["precutoff_telemetry"]:
                columns += FEATURES
            if run.get("access_telemetry"):
                columns += ACCESS_FEATURES
            if run.get("consumer_telemetry"):
                columns += CONSUMER_FEATURES
            if (checkpoint["epoch"] != saved["epoch"]
                    or tuple(checkpoint["feature_columns"]) != columns):
                raise ValueError("Checkpoint epoch or feature schema differs from the frozen run")
            threshold = saved["validation_false_alarm_budgets"]["0.1"]["threshold"]
            model = DynamicEntityAnomalyModel(len(checkpoint["feature_columns"]),
                                              use_graph=checkpoint["use_graph"])
            model.load_state_dict(checkpoint["state"])
            model.eval()
            rows = []
            with torch.no_grad():
                for meta, review, history in grouped_records:
                    last = history[-1]
                    state = states[int(last.node_features[last.target_rows[0], -len(states):].argmax())]
                    score = float(torch.sigmoid(model(history))[0])
                    rows.append({"arm": mode, "model": name, "collection_split": meta["split"],
                                 "group_id": meta["group_id"], "entity_id": meta["target_entity_id"],
                                 "entity_class": meta["target_entity_class"], "cutoff": meta["prediction_time"],
                                 state_key: state, "label": int(LABELS[review["proposed_label"]]),
                                 "score": score, "threshold": threshold})
            scopes = {"all": rows}
            scopes.update({cls: [r for r in rows if r["entity_class"] == cls]
                           for cls in sorted({r["entity_class"] for r in rows})})
            summaries[name] = {
                "checkpoint_sha256": digest, "checkpoint_epoch": checkpoint["epoch"], "threshold": threshold,
                "scopes": {scope: {"coverage": dict(Counter(row[state_key] for row in subset)),
                                   **metrics([row["label"] for row in subset],
                                             [row["score"] for row in subset], threshold)}
                           for scope, subset in scopes.items()},
            }
            for group, split in groups.items():
                for scope, subset in scopes.items():
                    selected = [row for row in subset if row["group_id"] == group]
                    if not selected:
                        continue
                    coverage = Counter(row[state_key] for row in selected)
                    per_group.append({"arm": mode, "model": name, "group_id": group,
                                      "collection_split": split, "scope": scope,
                                      **{state: coverage[state] for state in states},
                                      **metrics([row["label"] for row in selected],
                                                [row["score"] for row in selected], threshold)})
            all_predictions.extend(rows)
        arms[mode] = summaries
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "predictions.csv", all_predictions)
    write_csv(args.output / "by-group.csv", per_group)
    direct_rows = [row for row in all_predictions if row["arm"] == "observed" and row["model"] == MODELS[0]
                   and row[state_key] != "missing"]
    direct_baseline = metrics([row["label"] for row in direct_rows],
                              [float(row[state_key] == direct_state) for row in direct_rows], 0.5)
    (args.output / "report.json").write_text(json.dumps({
        "label_status": "sandbox proxy pending independent review",
        "main_test_materialized": False, "confirmation_used_for_fitting_or_tuning": False,
        "groups_by_original_collection_split": dict(Counter(groups.values())),
        "measured_probes_by_collection_split": dict(probes),
        "confirmation_records": len(new), "arms": arms,
        ("direct_denied_rule_on_measured_serviceaccounts" if args.kind == "access"
         else "direct_config_startup_error_rule_on_measured_consumers"): direct_baseline,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
