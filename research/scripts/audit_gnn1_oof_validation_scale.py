"""Compare GNN1 fold-OOF and Validation score scales using saved checkpoints."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from evaluate_gnn1_common_direct_metrics import metrics, best_f1_threshold
from train_gnn1_dynamic_reviewed import DynamicEntityAnomalyModel
from train_gnn2_dkg_26_proxy import build_gnn1_data, load_gnn0_class_scores

DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
CASCADE = DATASET / "runs/gnn1-gnn2-gnn0-context-v1"
OUT = DATASET / "runs/gnn1-scale-audit-v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(y, p):
    result = {"rows": int(len(p)), "positive_rate": float(y.mean())}
    for label, mask in (("normal", y == 0), ("fault", y == 1), ("all", np.ones(len(y), dtype=bool))):
        values = p[mask]
        result[label + "_score_quantiles"] = {str(q): float(np.quantile(values, q))
                                                for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    return result


def score_model(model, items):
    scores = []
    with torch.no_grad():
        for history, _label, _group in items:
            scores.append(float(torch.sigmoid(model(history)).reshape(-1)[0]))
    return np.asarray(scores, dtype=np.float64)


def evaluate_at(y, p, threshold):
    m = metrics(y, p, threshold)
    return {k: m[k] for k in ("threshold", "accuracy", "precision", "recall", "fault_f1", "false_alarm_rate", "tn", "fp", "fn", "tp")}


def main():
    if OUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUT}")
    torch.set_num_threads(1)
    dkg_report = json.loads((DATASET / "report.json").read_bytes())
    cascade_report = json.loads((CASCADE / "report.json").read_bytes())
    classes = sorted(set(dkg_report["classes"]) - {"Host"})
    source = cascade_report["gnn0_source"]
    gnn0_run = (ROOT / source["run"]).resolve()
    score_path = gnn0_run / "gnn0-dkg-class-scores.csv"
    if sha(score_path) != source["score_file_sha256"]:
        raise ValueError("GNN0 score file checksum mismatch")
    class_scores, _, score_meta = load_gnn0_class_scores(score_path, classes, dkg_report["history_sha256"])
    data, _labels, _approved, source_report, _ = build_gnn1_data(DATASET, classes, class_scores=class_scores)
    if source_report["history_sha256"] != dkg_report["history_sha256"]:
        raise ValueError("History checksum mismatch")
    info = cascade_report["gnn1_source"]
    fold_models = []
    group_to_fold = {}
    for fold in range(3):
        path = CASCADE / f"gnn1-gatv2-gru-oof-fold{fold}.pt"
        if sha(path) != info["oof_checkpoint_sha256"][fold]:
            raise ValueError(f"Fold checkpoint hash mismatch: {path.name}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = DynamicEntityAnomalyModel(int(ckpt["feature_width"]), use_graph=True)
        model.load_state_dict(ckpt["state"])
        model.eval()
        fold_models.append(model)
        for group in ckpt["held_out_groups"]:
            if group in group_to_fold:
                raise ValueError("Group assigned to multiple OOF folds")
            group_to_fold[group] = fold
    val_path = CASCADE / "gnn1-gatv2-gru-train-only-validation.pt"
    if sha(val_path) != info["validation_checkpoint_sha256"]:
        raise ValueError("Train-only checkpoint hash mismatch")
    ckpt = torch.load(val_path, map_location="cpu", weights_only=True)
    full_model = DynamicEntityAnomalyModel(int(ckpt["feature_width"]), use_graph=True)
    full_model.load_state_dict(ckpt["state"])
    full_model.eval()
    y_train = np.asarray([label for _history, label, _group in data["train"]], dtype=np.int64)
    y_val = np.asarray([label for _history, label, _group in data["validation"]], dtype=np.int64)
    train_oof = score_model_by_fold(data["train"], fold_models, group_to_fold)
    threshold = best_f1_threshold(y_train, train_oof)
    val_by_fold = {str(f): score_model(model, data["validation"]) for f, model in enumerate(fold_models)}
    val_by_full = score_model(full_model, data["validation"])
    val_ensemble = np.mean(np.stack(list(val_by_fold.values())), axis=0)
    systems = {}
    for name, p in {"train_group_oof": train_oof, **{f"validation_fold_{f}": s for f, s in val_by_fold.items()},
                    "validation_full_train_fit": val_by_full, "validation_fold_ensemble_mean": val_ensemble}.items():
        y = y_train if name == "train_group_oof" else y_val
        thresholds = {"0.5": 0.5, "train_oof_best_f1": threshold}
        systems[name] = {"scores": distribution(y, p),
                         "metrics": {key: evaluate_at(y, p, t) for key, t in thresholds.items()},
                         "average_precision": float(__import__("sklearn.metrics", fromlist=["average_precision_score"]).average_precision_score(y, p)),
                         "roc_auc": float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y, p))}
    # Analyze the score band that separates the two reported thresholds.
    band = (val_by_full >= threshold) & (val_by_full < 0.5)
    band_y = y_val[band]
    systems["validation_full_train_fit"]["band_train_threshold_to_0_5"] = {
        "rows": int(band.sum()), "normal": int(np.sum(band_y == 0)), "fault": int(np.sum(band_y == 1)),
        "fault_rate": float(band_y.mean()) if len(band_y) else None,
    }
    OUT.mkdir(parents=True)
    report = {"artifact": "GNN1 OOF versus Validation score-scale audit",
              "status": "development_proxy_only", "history_sha256": source_report["history_sha256"],
              "gnn0_score_sha256": source["score_file_sha256"],
              "gnn0_score_policy": source["train_policy"],
              "gnn1_checkpoint_hashes_verified": True,
              "training_protocol": {"oof_folds": info["folds"], "full_validation_fit_epochs": info["fixed_epochs"]},
              "train_oof_selected_threshold": float(threshold),
              "score_and_metrics": systems,
              "interpretation_limit": "Scores and metrics use pending sandbox labels. Validation was previously inspected. This diagnostic tests score-scale shift but does not prove its cause or establish an operating threshold.",
              "test_materialized": False}
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT / "report.json"), "threshold": threshold,
                      "summary": {k: {"median": v["scores"]["all_score_quantiles"]["0.5"],
                                      "metrics_0_5": v["metrics"]["0.5"],
                                      "metrics_train_oof_threshold": v["metrics"]["train_oof_best_f1"]}
                                  for k, v in systems.items() if "metrics" in v}}, indent=2))


def score_model_by_fold(items, models, group_to_fold):
    scores = []
    with torch.no_grad():
        for history, _label, group in items:
            model = models[group_to_fold[group]]
            scores.append(float(torch.sigmoid(model(history)).reshape(-1)[0]))
    return np.asarray(scores, dtype=np.float64)


if __name__ == "__main__":
    main()
