"""Audit GNN1 cutoff feature coverage, error slices and fold-score agreement."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from gnn1_precutoff_telemetry import (  # noqa: E402
    ACCESS_FEATURES, CONSUMER_FEATURES, DEPENDENCY_FEATURES, FEATURES as PRE_FEATURES,
    HEALTH_FEATURES, JOINT_PROBE_FEATURES, RBAC_FEATURES,
)
from train_gnn1_dynamic_reviewed import DynamicEntityAnomalyModel  # noqa: E402
from train_gnn2_dkg_26_proxy import build_gnn1_data, load_gnn0_class_scores  # noqa: E402
from evaluate_gnn1_common_direct_metrics import metrics, best_f1_threshold  # noqa: E402

DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
RUNS = DATASET / "runs"
CASCADE = RUNS / "gnn1-gnn2-gnn0-context-v1"
OUT = RUNS / "gnn1-missingness-audit-v2"
SCORE_CSV = RUNS / "gnn1-direct-evaluation-v2/predictions.csv"
GROUP_PATTERN = re.compile(r"-(train|validation)-")
CONTEXT_GROUPS = {
    "authorization": ACCESS_FEATURES, "config_consumer": CONSUMER_FEATURES,
    "route_controller_health": HEALTH_FEATURES, "rbac_structure": RBAC_FEATURES,
    "dependency_check": DEPENDENCY_FEATURES, "joint_probe": JOINT_PROBE_FEATURES,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_group(group):
    return GROUP_PATTERN.sub("-", group, count=1)


def read_scores():
    with SCORE_CSV.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {(r["split"], r["group_id"], r["target_entity_id"], float(r["prediction_time"])): r for r in rows}


def feature_coverage(history, base_width):
    expected_width = base_width + len(PRE_FEATURES) + sum(len(v) for v in CONTEXT_GROUPS.values()) + 26
    base_mask_indices = [i for i, name in enumerate(json.loads((DATASET / "report.json").read_bytes())["model_feature_columns"])
                         if name.endswith("_observed")]
    pre_mask_indices = [base_width + PRE_FEATURES.index(name) for name in PRE_FEATURES if name.endswith("_observed")]
    group_starts = {}
    offset = base_width + len(PRE_FEATURES)
    for name, columns in CONTEXT_GROUPS.items():
        group_starts[name] = offset
        offset += len(columns)
    windows = []
    for frame in history:
        if frame.target_rows.numel() != 1:
            raise ValueError("Expected exactly one target node for direct GNN1 history")
        x = frame.node_features[int(frame.target_rows[0])].detach().cpu().numpy()
        if len(x) != expected_width:
            raise ValueError(f"GNN1 feature width changed: {len(x)} != {expected_width}")
        base_observed = int(np.sum(x[base_mask_indices] >= 0.5))
        pre_observed = int(np.sum(x[pre_mask_indices] >= 0.5))
        group_observed = {name: bool(x[start] < 0.5) for name, start in group_starts.items()}
        windows.append({"base_channels_observed": base_observed,
                        "precutoff_channels_observed": pre_observed,
                        "precutoff_any": pre_observed > 0,
                        "context_sources_observed": group_observed})
    observed_windows = sum(w["precutoff_any"] for w in windows)
    observed_context_sources = {name: any(w["context_sources_observed"][name] for w in windows)
                               for name in CONTEXT_GROUPS}
    return {"precutoff_observed_windows": observed_windows,
            "precutoff_observed_channel_window_count": sum(w["precutoff_channels_observed"] for w in windows),
            "base_observed_channel_window_count": sum(w["base_channels_observed"] for w in windows),
            "observed_context_sources_count": sum(observed_context_sources.values()),
            "observed_context_sources": observed_context_sources,
            "per_window": windows}


def get_probs(model, items):
    values = []
    model.eval()
    with torch.no_grad():
        for history, _label, _group in items:
            values.append(float(torch.sigmoid(model(history)).reshape(-1)[0]))
    return np.asarray(values, dtype=np.float64)


def metric_summary(y, p, threshold):
    result = metrics(y, p, threshold)
    return {k: result[k] for k in ("rows", "tn", "fp", "fn", "tp", "accuracy", "precision", "recall", "fault_f1", "false_alarm_rate")}


def grouped_metrics(records, y, p, threshold, field):
    buckets = defaultdict(list)
    for i, row in enumerate(records):
        buckets[row[field]].append(i)
    result = {}
    for name, ids in sorted(buckets.items(), key=lambda item: str(item[0])):
        idx = np.asarray(ids, dtype=np.int64)
        result[str(name)] = {"rows": len(idx), "fault_prevalence": float(np.mean(y[idx])),
                             "metrics_at_0_5": metric_summary(y[idx], p[idx], 0.5),
                             "metrics_at_train_oof_threshold": metric_summary(y[idx], p[idx], threshold)}
    return result


def main():
    if OUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUT}")
    torch.set_num_threads(1)
    dataset_report = json.loads((DATASET / "report.json").read_bytes())
    cascade_report = json.loads((CASCADE / "report.json").read_bytes())
    classes = sorted(set(dataset_report["classes"]) - {"Host"})
    gnn0_source = cascade_report["gnn0_source"]
    gnn0_path = (ROOT / gnn0_source["run"]).resolve() / "gnn0-dkg-class-scores.csv"
    if sha(gnn0_path) != gnn0_source["score_file_sha256"]:
        raise ValueError("GNN0 score checksum mismatch")
    gnn0_scores, _, _ = load_gnn0_class_scores(gnn0_path, classes, dataset_report["history_sha256"])
    data, _histories, approved, source_report, _ = build_gnn1_data(DATASET, classes, class_scores=gnn0_scores)
    if source_report["history_sha256"] != dataset_report["history_sha256"]:
        raise ValueError("History checksum mismatch")
    score_by_key = read_scores()
    meta_by_split = {split: [] for split in ("train", "validation")}
    coverage_by_key = {}
    for item, approval in approved:
        key = (item["split"], item["group_id"], item["target_entity_id"], float(item["prediction_time"]))
        if key not in score_by_key:
            raise ValueError("Direct GNN1 prediction row is missing")
        coverage_by_key[key] = None
        meta_by_split[item["split"]].append(item)
    for split in ("train", "validation"):
        data_by_key = {}
        # Approved order and materialized histories share the exact source order.
        items = [item for item, _approval in approved if item["split"] == split]
        for item, triple in zip(items, data[split], strict=True):
            history, label, group = triple
            if group != item["group_id"]:
                raise ValueError("GNN1 history/group order mismatch")
            key = (split, item["group_id"], item["target_entity_id"], float(item["prediction_time"]))
            coverage_by_key[key] = feature_coverage(history, len(dataset_report["model_feature_columns"]))
            data_by_key[key] = (int(label), group, item)
        meta_by_split[split] = [dict(item, **coverage_by_key[(split, item["group_id"], item["target_entity_id"], float(item["prediction_time"]))])
                                for item in items]

    with SCORE_CSV.open(newline="", encoding="utf-8-sig") as f:
        pred_rows = list(csv.DictReader(f))
    pred_by_split = {split: [r for r in pred_rows if r["split"] == split] for split in ("train", "validation")}
    threshold = float(json.loads((RUNS / "gnn1-direct-evaluation-v2/report.json").read_bytes())["threshold_selected_on_train_group_oof"])
    validation_groups = [normalized_group(r["group_id"]) for r in pred_by_split["validation"]]
    train_normalized = {normalized_group(r["group_id"]) for r in pred_by_split["train"]}
    shared_keys = train_normalized & set(validation_groups)

    split_summaries = {}
    validation_records = []
    for split in ("train", "validation"):
        pred = pred_by_split[split]
        coverage_lookup = {(item["group_id"], item["target_entity_id"], float(item["prediction_time"])): item
                           for item in meta_by_split[split]}
        records = []
        for p in pred:
            item = coverage_lookup[(p["group_id"], p["target_entity_id"], float(p["prediction_time"]))]
            records.append({**p, **{k: item[k] for k in ("precutoff_observed_windows", "precutoff_observed_channel_window_count",
                                                          "base_observed_channel_window_count", "observed_context_sources_count",
                                                          "observed_context_sources")},
                            "normalized_key_matches_train": normalized_group(p["group_id"]) in shared_keys})
        y = np.asarray([int(r["label"]) for r in records], dtype=np.int64)
        p = np.asarray([float(r["probability"]) for r in records], dtype=np.float64)
        split_summaries[split] = {
            "label_counts": dict(Counter("fault" if v else "normal" for v in y)),
            "precutoff_observed_windows": grouped_metrics(records, y, p, threshold, "precutoff_observed_windows"),
            "observed_context_sources_count": grouped_metrics(records, y, p, threshold, "observed_context_sources_count"),
            "normalized_group_key_match": grouped_metrics(records, y, p, threshold, "normalized_key_matches_train"),
            "entity_class": grouped_metrics(records, y, p, threshold, "target_entity_class"),
            "source_observed": {},
            "exact_source_availability_pattern": {},
            "metrics_at_threshold_0_5": metric_summary(y, p, 0.5),
            "metrics_at_train_oof_f1_threshold": metric_summary(y, p, threshold),
        }
        for source_name in CONTEXT_GROUPS:
            observed_col = f"source_{source_name}_observed"
            for row in records:
                row[observed_col] = bool(row["observed_context_sources"][source_name])
            split_summaries[split]["source_observed"][source_name] = grouped_metrics(
                records, y, p, threshold, observed_col)
        for row in records:
            row["coverage_pattern"] = "|".join(name for name in CONTEXT_GROUPS
                                                if row["observed_context_sources"][name]) or "none"
        split_summaries[split]["exact_source_availability_pattern"] = grouped_metrics(
            records, y, p, threshold, "coverage_pattern")
        if split == "validation":
            validation_records = records

    # Re-evaluate the same Validation histories with all saved OOF fold models.
    info = cascade_report["gnn1_source"]
    fold_models, group_to_fold = [], {}
    for fold in range(3):
        ckpt_path = CASCADE / f"gnn1-gatv2-gru-oof-fold{fold}.pt"
        if sha(ckpt_path) != info["oof_checkpoint_sha256"][fold]:
            raise ValueError("GNN1 fold checkpoint hash mismatch")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = DynamicEntityAnomalyModel(int(ckpt["feature_width"]), use_graph=True)
        model.load_state_dict(ckpt["state"])
        model.eval()
        fold_models.append(model)
        for group in ckpt["held_out_groups"]:
            group_to_fold[group] = fold
    val_ckpt_path = CASCADE / "gnn1-gatv2-gru-train-only-validation.pt"
    if sha(val_ckpt_path) != info["validation_checkpoint_sha256"]:
        raise ValueError("GNN1 Validation checkpoint hash mismatch")
    val_ckpt = torch.load(val_ckpt_path, map_location="cpu", weights_only=True)
    full_model = DynamicEntityAnomalyModel(int(val_ckpt["feature_width"]), use_graph=True)
    full_model.load_state_dict(val_ckpt["state"])
    val_items = data["validation"]
    y_val = np.asarray([label for _history, label, _group in val_items], dtype=np.int64)
    fold_scores = {str(f): get_probs(model, val_items) for f, model in enumerate(fold_models)}
    full_scores = get_probs(full_model, val_items)
    names = list(fold_scores) + ["full_train_model"]
    score_arrays = [fold_scores[str(f)] for f in range(3)] + [full_scores]
    rank_consistency = {"spearman_pairwise": {}, "top_20_percent_jaccard_pairwise": {}}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            rho = float(spearmanr(score_arrays[i], score_arrays[j]).statistic)
            k = int(np.ceil(0.2 * len(y_val)))
            top_i, top_j = set(np.argsort(score_arrays[i])[-k:]), set(np.argsort(score_arrays[j])[-k:])
            pair = f"{names[i]}__{names[j]}"
            rank_consistency["spearman_pairwise"][pair] = rho
            rank_consistency["top_20_percent_jaccard_pairwise"][pair] = len(top_i & top_j) / max(len(top_i | top_j), 1)
    rank_consistency["fold_pairwise_mean_spearman"] = float(np.mean([
        v for k, v in rank_consistency["spearman_pairwise"].items() if "full_train_model" not in k]))

    # Error lists for independent label review; source labels remain proposals.
    hard_errors = {"false_negatives_at_0_5": [], "false_positives_at_train_oof_threshold": []}
    for row in validation_records:
        y = int(row["label"]); score = float(row["probability"])
        cov = {k: row[k] for k in ("precutoff_observed_windows", "precutoff_observed_channel_window_count",
                                   "base_observed_channel_window_count", "observed_context_sources_count",
                                   "observed_context_sources")}
        detail = {"group_id": row["group_id"], "normalized_key_matches_train": row["normalized_key_matches_train"],
                  "target_entity_id": row["target_entity_id"], "target_entity_class": row["target_entity_class"],
                  "proposed_label": "fault" if y else "normal", "fault_probability": score, **cov}
        if y == 1 and score < 0.5:
            hard_errors["false_negatives_at_0_5"].append(detail)
        if y == 0 and score >= threshold:
            hard_errors["false_positives_at_train_oof_threshold"].append(detail)

    for i, record in enumerate(validation_records):
        record["fold_model_scores"] = {f"fold_{f}": float(fold_scores[str(f)][i]) for f in range(3)}
        record["fold_ensemble_mean_score"] = float(np.mean([fold_scores[str(f)][i] for f in range(3)]))
        record["fold_score_sd"] = float(np.std([fold_scores[str(f)][i] for f in range(3)], ddof=1))
    report = {"artifact": "GNN1 missingness, fold agreement and error-slice audit",
              "status": "development_proxy_only", "history_sha256": dataset_report["history_sha256"],
              "gnn0_score_sha256": gnn0_source["score_file_sha256"],
              "checkpoint_hashes_verified": True,
              "feature_coverage_definition": {
                  "base_channels": "Seven own-entity channels encoded as value/mask pairs over each of the three windows.",
                  "precutoff_channels": "Nine observed indicators (three signals × three horizons) per window.",
                  "context_sources": "Six cutoff telemetry sources: authorization, config consumer, route/controller health, RBAC structure, dependency check and joint probe. A source counts observed if its target missing flag is false in any window.",
              },
              "train_oof_selected_threshold": threshold,
              "split_summaries": split_summaries,
              "validation_fold_score_rank_agreement": rank_consistency,
              "validation_full_fit_score_quantiles": {"all": {str(q): float(np.quantile(full_scores, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                                                       "fault": {str(q): float(np.quantile(full_scores[y_val == 1], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                                                       "normal": {str(q): float(np.quantile(full_scores[y_val == 0], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}},
              "validation_ap": float(average_precision_score(y_val, full_scores)),
              "validation_roc_auc": float(roc_auc_score(y_val, full_scores)),
              "validation_fold_score_sd_quantiles": {str(q): float(np.quantile(np.std(np.stack([fold_scores[str(f)] for f in range(3)]), axis=0, ddof=1), q))
                                                      for q in (0.5, 0.9, 0.95, 0.99)},
              "label_review_error_lists": hard_errors,
              "limitations": ["All target labels are pending sandbox proposals; false positive/negative names do not mean the model's prediction is wrong in a real incident until reviewed.",
                              "Validation was previously inspected and shares normalized group keys with Train; the slices are diagnostic, not independent confirmation.",
                              "Mask groups reflect this pilot's feature construction and do not represent every JSON file missing required identity/topology fields."],
              "test_materialized": False}
    OUT.mkdir(parents=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (OUT / "validation-row-audit.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["group_id", "normalized_key_matches_train", "target_entity_id", "target_entity_class", "label",
                      "probability", "precutoff_observed_windows", "precutoff_observed_channel_window_count",
                      "base_observed_channel_window_count", "observed_context_sources_count", "coverage_pattern",
                      "fold_0_score", "fold_1_score", "fold_2_score", "fold_ensemble_mean_score", "fold_score_sd"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in validation_records:
            coverage_pattern = "|".join(name for name in CONTEXT_GROUPS if row["observed_context_sources"][name]) or "none"
            writer.writerow({"group_id": row["group_id"], "normalized_key_matches_train": row["normalized_key_matches_train"],
                             "target_entity_id": row["target_entity_id"], "target_entity_class": row["target_entity_class"],
                             "label": row["label"], "probability": row["probability"],
                             "precutoff_observed_windows": row["precutoff_observed_windows"],
                             "precutoff_observed_channel_window_count": row["precutoff_observed_channel_window_count"],
                             "base_observed_channel_window_count": row["base_observed_channel_window_count"],
                             "observed_context_sources_count": row["observed_context_sources_count"],
                             "coverage_pattern": coverage_pattern,
                             **{f"fold_{f}_score": row["fold_model_scores"][f"fold_{f}"] for f in range(3)},
                             "fold_ensemble_mean_score": row["fold_ensemble_mean_score"],
                             "fold_score_sd": row["fold_score_sd"]})
    print(json.dumps({"output": str(OUT / "report.json"),
                      "validation_masks": {"precutoff_windows": split_summaries["validation"]["precutoff_observed_windows"],
                                           "context_sources": split_summaries["validation"]["observed_context_sources_count"]},
                      "rank_agreement": rank_consistency["fold_pairwise_mean_spearman"],
                      "error_counts": {k: len(v) for k, v in hard_errors.items()}}, indent=2))


if __name__ == "__main__":
    main()
