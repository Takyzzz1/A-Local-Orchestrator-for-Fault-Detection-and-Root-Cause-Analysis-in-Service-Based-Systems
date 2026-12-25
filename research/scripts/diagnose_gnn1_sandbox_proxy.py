"""Evaluate frozen GNN1 proxy checkpoints on cutoff-scoped Validation histories."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import average_precision_score, auc, precision_recall_curve

from train_gnn1_dynamic_reviewed import (
    DynamicEntityAnomalyModel, LABELS, load_approved, materialize,
)


def metrics(labels, scores, threshold):
    tn = fp = fn = tp = 0
    for label, score in zip(labels, scores, strict=True):
        positive = score >= threshold
        if label:
            tp += positive
            fn += not positive
        else:
            fp += positive
            tn += not positive
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "fault_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "false_alarm_rate": fp / max(tn + fp, 1),
    }


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = json.loads((args.run / "report.json").read_bytes())
    proposals = args.dataset / "label-review.csv"
    if run["status"] != "trained_sandbox_proxy_pilot" or run["test_materialized"] is not False:
        raise ValueError("Expected a proxy development run with Test closed")
    if hashlib.sha256(proposals.read_bytes()).hexdigest() != run["review_sha256"]:
        raise ValueError("Proposal CSV changed since training")
    records, source = load_approved(args.dataset, proposals, set(run["classes"]),
                                    run["candidate_group_floors"], sandbox_proxy=True)
    if source["history_sha256"] != run["history_sha256"]:
        raise ValueError("History changed since training")
    validation = [(row, review) for row, review in records if row["split"] == "validation"]
    data = materialize(validation, source, precutoff_telemetry=run.get("precutoff_telemetry", False),
                       access_telemetry=run.get("access_telemetry"),
                       consumer_telemetry=run.get("consumer_telemetry"),
                       route_controller_telemetry=run.get("route_controller_telemetry"),
                       rbac_telemetry=run.get("rbac_telemetry"),
                       dependency_telemetry=run.get("dependency_telemetry"),
                       joint_probe_telemetry=run.get("joint_probe_telemetry"))["validation"]
    labels = [int(LABELS[review["proposed_label"]]) for _, review in validation]
    groups = {split: {row["group_id"] for row, _ in records if row["split"] == split}
              for split in ("train", "validation")}
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"label_mapping": LABELS, "label_unit": "entity at cutoff",
              "label_status": "sandbox proxy", "test_materialized": False,
              "train_validation_group_overlap": sorted(groups["train"] & groups["validation"]),
              "models": {}}
    all_rows, by_class, examples = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, result in run["runs"].items():
        path = args.run / f"{name}.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != result["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = DynamicEntityAnomalyModel(len(checkpoint["feature_columns"]),
                                          use_graph=checkpoint["use_graph"])
        model.load_state_dict(checkpoint["state"])
        model.eval()
        with torch.no_grad():
            scores = [float(torch.sigmoid(model(history))[0]) for history, _, _ in data]
        default = metrics(labels, scores, 0.5)
        saved = result["history"][checkpoint["epoch"] - 1]["confusion_matrix"]
        if saved != [[default["tn"], default["fp"]], [default["fn"], default["tp"]]]:
            raise ValueError("Replayed Validation confusion matrix differs")
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        points = [(float(t), metrics(labels, scores, float(t))) for t in thresholds]
        points.append((1.0, metrics(labels, scores, 1.0)))
        operating_points = {}
        for budget in (0.05, 0.10, 0.20):
            threshold, point = max(
                (entry for entry in points if entry[1]["false_alarm_rate"] <= budget),
                key=lambda entry: (entry[1]["recall"], entry[1]["precision"], entry[0]),
            )
            operating_points[str(budget)] = {"threshold": threshold, **point}
        ap = float(average_precision_score(labels, scores))
        report["models"][name] = {"epoch": checkpoint["epoch"], "checkpoint_sha256": result["checkpoint_sha256"],
                                  "average_precision": ap, "pr_auc_trapezoid": float(auc(recall, precision)),
                                  "default": default, "validation_false_alarm_budgets": operating_points}
        axes[0].step(recall, precision, where="post", label=f"{name} (AP {ap:.3f})")
        for label, style in ((0, "--"), (1, "-")):
            subset = sorted(score for truth, score in zip(labels, scores, strict=True) if truth == label)
            axes[1].plot(subset, [i / len(subset) for i in range(1, len(subset) + 1)],
                         style, label=f"{name} {'fault' if label else 'normal'}")
        for cls in run["classes"]:
            indices = [i for i, (row, _) in enumerate(validation) if row["target_entity_class"] == cls]
            class_labels = [labels[i] for i in indices]
            class_scores = [scores[i] for i in indices]
            class_auc = None
            if len(set(class_labels)) == 2:
                class_precision, class_recall, _ = precision_recall_curve(class_labels, class_scores)
                class_auc = float(auc(class_recall, class_precision))
            for policy, threshold in (("default", 0.5), ("global_far_cap_10pct", operating_points["0.1"]["threshold"])):
                by_class.append({"model": name, "entity_class": cls, "policy": policy, "threshold": threshold,
                                 "pr_auc_trapezoid": class_auc, **metrics(class_labels, class_scores, threshold)})
        for (row, review), truth, score in zip(validation, labels, scores, strict=True):
            item = {"model": name, **review, "score": score, "reference_label": truth}
            all_rows.append(item)
            if truth and score < 0.5:
                examples.append(item)
    axes[0].axhline(sum(labels) / len(labels), color="gray", linestyle=":", label="Fault prevalence")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Validation precision–recall")
    axes[1].set(xlabel="Anomaly score", ylabel="Cumulative fraction", title="Validation score distributions")
    for axis in axes:
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output / "validation-diagnostics.png", dpi=180)
    write_csv(args.output / "validation-predictions.csv", all_rows)
    write_csv(args.output / "validation-by-entity-class.csv", by_class)
    if examples:
        write_csv(args.output / "false-negatives-review.csv", sorted(examples, key=lambda x: x["score"]))
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
