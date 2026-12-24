"""Score reserved HPA and Certificate groups with a frozen GRU and dependency rule."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from diagnose_gnn1_sandbox_proxy import metrics, write_csv
from gnn1_precutoff_telemetry import dependency_check_at
from train_gnn1_dynamic_reviewed import DynamicEntityAnomalyModel, LABELS, ROOT, load_approved, materialize
from analyze_gnn1_proxy_followup import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fitted", "reserved", "run", "audit", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    fitted_csv = args.fitted / "label-review.csv"
    reserved_csv = args.reserved / "label-review.csv"
    fitted, reserved = map(read_rows, (fitted_csv, reserved_csv))
    for identity in ("group_id", "target_entity_id", "source_bundle"):
        if {row[identity] for row in fitted} & {row[identity] for row in reserved}:
            raise ValueError(f"Reserved data overlaps the fitted dataset in {identity}")
    run = json.loads((args.run / "report.json").read_bytes())
    frozen = json.loads((args.audit / "report.json").read_bytes())
    diagnostics = json.loads((args.run / "validation/report.json").read_bytes())
    if (run["test_materialized"] is not False or frozen["test_materialized"] is not False
            or diagnostics["test_materialized"] is not False
            or run["review_sha256"] != hashlib.sha256(fitted_csv.read_bytes()).hexdigest()
            or run["history_sha256"] != json.loads((args.fitted / "report.json").read_bytes())["history_sha256"]):
        raise ValueError("Frozen training lineage differs")
    checkpoint = args.run / "gru_only.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    entry = diagnostics["models"]["gru_only"]
    threshold = frozen["frozen_thresholds"]["v12"]
    if (digest != run["runs"]["gru_only"]["checkpoint_sha256"] or digest != entry["checkpoint_sha256"]
            or threshold != entry["validation_false_alarm_budgets"]["0.1"]["threshold"]):
        raise ValueError("Checkpoint or threshold differs")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = DynamicEntityAnomalyModel(len(state["feature_columns"]), use_graph=False)
    model.load_state_dict(state["state"])
    model.eval()
    records, source = load_approved(args.reserved, reserved_csv, {"HorizontalPodAutoscaler", "Certificate"},
                                    {"train": 1, "validation": 1}, sandbox_proxy=True)
    data = materialize(records, source, precutoff_telemetry=run["precutoff_telemetry"],
                       access_telemetry=run.get("access_telemetry"), consumer_telemetry=run.get("consumer_telemetry"),
                       route_controller_telemetry=run.get("route_controller_telemetry"),
                       rbac_telemetry=run.get("rbac_telemetry"))
    rows = []
    with torch.inference_mode():
        for split, inputs in data.items():
            for (item, review), (history, _, _) in zip(
                (entry for entry in records if entry[0]["split"] == split), inputs, strict=True
            ):
                blob = (ROOT / "results" / item["source_bundle"] / item["source_file"]).read_bytes()
                if hashlib.sha256(blob).hexdigest() != item["source_sha256"]:
                    raise ValueError("Reserved source checksum changed")
                decision = dependency_check_at(json.loads(blob), item, item["windows"][-1])
                score = float(torch.sigmoid(model(history))[0])
                base = score >= threshold
                rule = decision is False
                rows.append({
                    "collection_split": split, "group_id": item["group_id"], "entity_class": item["target_entity_class"],
                    "entity_id": item["target_entity_id"], "cutoff": item["prediction_time"],
                    "label": int(LABELS[review["proposed_label"]]), "score": score,
                    "dependency_state": "missing" if decision is None else "ok" if decision else "failed",
                    "base": int(base), "rule": int(rule), "hybrid": int(base or rule),
                })
    scopes = {"all": rows}
    scopes.update({cls: [row for row in rows if row["entity_class"] == cls]
                   for cls in sorted({row["entity_class"] for row in rows})})
    summary = {}
    for cls, subset in scopes.items():
        summary[cls] = {
            "groups": len({row["group_id"] for row in subset}),
            "coverage": dict(Counter(row["dependency_state"] for row in subset)),
            **{name: metrics([row["label"] for row in subset], [row[name] for row in subset], 0.5)
               for name in ("base", "rule", "hybrid")},
        }
    per_group = []
    for group in sorted({row["group_id"] for row in rows}):
        subset = [row for row in rows if row["group_id"] == group]
        for name in ("base", "rule", "hybrid"):
            per_group.append({"group_id": group, "method": name, "entity_class": subset[0]["entity_class"],
                              **metrics([row["label"] for row in subset], [row[name] for row in subset], 0.5)})
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "predictions.csv", rows)
    write_csv(args.output / "by-group.csv", per_group)
    (args.output / "report.json").write_text(json.dumps({
        "label_status": "sandbox proxy pending independent review", "test_materialized": False,
        "reserved_used_for_fitting_or_tuning": False, "checkpoint_sha256": digest,
        "threshold": threshold, "scopes": summary,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
