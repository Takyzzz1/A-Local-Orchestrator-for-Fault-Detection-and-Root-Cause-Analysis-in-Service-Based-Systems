"""Evaluate the existing common-run GNN1 checkpoints on all proxy label cutoffs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (auc, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from train_gnn1_dynamic_reviewed import DynamicEntityAnomalyModel
from train_gnn2_dkg_26_proxy import build_gnn1_data, load_gnn0_class_scores

DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
CASCADE = DATASET / "runs/gnn1-gnn2-gnn0-context-v1"
DEFAULT_OUTPUT = DATASET / "runs/gnn1-direct-evaluation-v2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(np.int64)
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    pr_precision, pr_recall, _ = precision_recall_curve(y, p)
    return {"threshold": float(threshold), "rows": int(len(y)), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": float((pred == y).mean()),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "fault_f1": float(f1_score(y, pred, zero_division=0)),
            "false_alarm_rate": float(fp / max(fp + tn, 1)),
            "average_precision": float(average_precision_score(y, p)),
            "pr_auc_trapezoid": float(auc(pr_recall, pr_precision)),
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None}


def best_f1_threshold(y, p):
    thresholds = np.unique(np.r_[0.0, p, 1.0])
    scores = [(f1_score(y, p >= t, zero_division=0), float(t)) for t in thresholds]
    return max(scores, key=lambda x: (x[0], x[1]))[1]


def group_bootstrap_f1(y, p, groups, threshold, *, replicates=5000, seed=1305):
    group_to_idx = defaultdict(list)
    for i, group in enumerate(groups):
        group_to_idx[group].append(i)
    unique = sorted(group_to_idx)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.asarray(group_to_idx[g], dtype=np.int64) for g in sampled])
        values.append(f1_score(y[idx], p[idx] >= threshold, zero_division=0))
    return {"groups": len(unique), "replicates": replicates, "seed": seed,
            "fault_f1_percentile_95_ci": np.quantile(values, [0.025, 0.975]).tolist(),
            "method": "Resample groups with replacement; calculate row-weighted fault F1.",
            "limitation": "Development-proxy labels and a previously inspected Validation cohort; interval is exploratory."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Immutable output exists: {args.output}")
    torch.set_num_threads(1)
    dkg_report = json.loads((DATASET / "report.json").read_bytes())
    cascade_report = json.loads((CASCADE / "report.json").read_bytes())
    classes = sorted(set(dkg_report["classes"]) - {"Host"})
    gnn0_run = ROOT / cascade_report["gnn0_source"]["run"]
    gnn0_scores = gnn0_run / "gnn0-dkg-class-scores.csv"
    if sha(gnn0_scores) != cascade_report["gnn0_source"]["score_file_sha256"]:
        raise ValueError("GNN0 score file checksum differs from the GNN1/GNN2 cascade lineage")
    class_scores, _, _ = load_gnn0_class_scores(gnn0_scores, classes, dkg_report["history_sha256"])
    data, _, approved, source_report, _ = build_gnn1_data(DATASET, classes, class_scores=class_scores)
    if source_report["history_sha256"] != dkg_report["history_sha256"]:
        raise ValueError("GNN1 histories do not match the frozen common DKG cohort")
    gnn1_info = cascade_report["gnn1_source"]
    if gnn1_info["fit_policy"] != "new Train-only proxy fit with fixed epochs":
        raise ValueError("Unexpected GNN1 fit policy")
    fold_models, group_to_fold = {}, {}
    for fold in range(3):
        path = CASCADE / f"gnn1-gatv2-gru-oof-fold{fold}.pt"
        expected = gnn1_info["oof_checkpoint_sha256"][fold]
        if sha(path) != expected:
            raise ValueError(f"GNN1 OOF checkpoint checksum mismatch: {path.name}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = DynamicEntityAnomalyModel(int(checkpoint["feature_width"]), use_graph=True)
        model.load_state_dict(checkpoint["state"])
        model.eval()
        fold_models[fold] = model
        for group in checkpoint["held_out_groups"]:
            if group in group_to_fold:
                raise ValueError("Train group is assigned to multiple GNN1 OOF folds")
            group_to_fold[group] = fold
    validation_path = CASCADE / "gnn1-gatv2-gru-train-only-validation.pt"
    if sha(validation_path) != gnn1_info["validation_checkpoint_sha256"]:
        raise ValueError("GNN1 Validation checkpoint checksum mismatch")
    checkpoint = torch.load(validation_path, map_location="cpu", weights_only=True)
    validation_model = DynamicEntityAnomalyModel(int(checkpoint["feature_width"]), use_graph=True)
    validation_model.load_state_dict(checkpoint["state"])
    validation_model.eval()

    prediction_rows = []
    for split in ("train", "validation"):
        split_approved = [(item, approval) for item, approval in approved if item["split"] == split]
        if len(split_approved) != len(data[split]):
            raise ValueError("GNN1 direct-evaluation rows do not align with exact proxy metadata")
        for (history, label, group), (item, approval) in zip(data[split], split_approved, strict=True):
            if item["group_id"] != group:
                raise ValueError("GNN1 direct-evaluation group metadata mismatch")
            model = fold_models[group_to_fold[group]] if split == "train" else validation_model
            with torch.no_grad():
                probability = float(torch.sigmoid(model(history)).reshape(-1)[0])
            prediction_rows.append({"split": split, "group_id": group, "label": int(label),
                                   "target_entity_id": item["target_entity_id"],
                                   "target_entity_class": item["target_entity_class"],
                                   "prediction_time": float(item["prediction_time"]),
                                   "probability": probability,
                                   "score_policy": "group_oof" if split == "train" else "train_only_fit_validation"})
    label_counts = {split: dict(Counter("fault" if r["label"] else "normal" for r in prediction_rows if r["split"] == split))
                    for split in ("train", "validation")}
    split_metrics = {}
    train_rows = [r for r in prediction_rows if r["split"] == "train"]
    y_train = np.asarray([r["label"] for r in train_rows], dtype=np.int64)
    p_train = np.asarray([r["probability"] for r in train_rows], dtype=np.float64)
    selected_threshold = best_f1_threshold(y_train, p_train)
    for split in ("train", "validation"):
        subset = [r for r in prediction_rows if r["split"] == split]
        y = np.asarray([r["label"] for r in subset], dtype=np.int64)
        p = np.asarray([r["probability"] for r in subset], dtype=np.float64)
        split_metrics[split] = {"threshold_0_5": metrics(y, p, 0.5),
                                "threshold_selected_on_train_group_oof": metrics(y, p, selected_threshold)}
        by_class = {}
        for cls in sorted({r["target_entity_class"] for r in subset}):
            cls_rows = [r for r in subset if r["target_entity_class"] == cls]
            cls_y = np.asarray([r["label"] for r in cls_rows], dtype=np.int64)
            cls_p = np.asarray([r["probability"] for r in cls_rows], dtype=np.float64)
            by_class[cls] = {"rows": len(cls_rows), "normal": int(np.sum(cls_y == 0)),
                             "fault": int(np.sum(cls_y == 1)),
                             "threshold_0_5": metrics(cls_y, cls_p, 0.5),
                             "threshold_selected_on_train_group_oof": metrics(cls_y, cls_p, selected_threshold)}
        split_metrics[split]["by_entity_class"] = by_class
        if split == "validation":
            split_metrics[split]["group_bootstrap_f1_at_train_oof_threshold"] = group_bootstrap_f1(
                y, p, [r["group_id"] for r in subset], selected_threshold)
    args.output.mkdir(parents=True)
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    result = {
        "artifact": "GNN1 direct binary metrics on the shared 26-class DKG run",
        "status": "development_proxy_only",
        "history_sha256": source_report["history_sha256"],
        "gnn0_score_sha256": sha(gnn0_scores),
        "gnn1_checkpoint_hashes_verified": True,
        "model": "GATv2+GRU; direct entity-at-cutoff normal/fault prediction",
        "fit_policy": "Train group-OOF using saved fold checkpoints; Validation uses saved Train-only checkpoint",
        "rows": {"train": len(data["train"]), "validation": len(data["validation"]),
                 "approved_records_used_as_proxy": len(approved)},
        "label_counts": label_counts,
        "independent_review": "pending for all source proposal labels; no claim of independently verified accuracy",
        "threshold_selected_on_train_group_oof": selected_threshold,
        "metrics": split_metrics,
        "threshold_policy": "0.5 is reported as a diagnostic; selected threshold maximizes Train group-OOF fault F1 and is then applied unchanged to Validation.",
        "limitations": ["Validation labels are sandbox proposals and Validation has been inspected in prior work.",
                        "This is a direct evaluation of the saved cascade GNN1 checkpoints, not a newly approved production model.",
                        "Threshold selection optimizes fault F1 only; operating threshold must consider review capacity and false alarms."],
        "test_materialized": False,
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "label_counts": label_counts,
                      "selected_train_oof_threshold": selected_threshold,
                      "validation": split_metrics["validation"]}, indent=2))


if __name__ == "__main__":
    main()
