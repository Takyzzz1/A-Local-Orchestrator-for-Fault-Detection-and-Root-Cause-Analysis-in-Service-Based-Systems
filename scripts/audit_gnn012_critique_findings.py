"""Reconcile Claude's review comments against the current DKG artifacts."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
RUNS = DATASET / "runs"
OUT = RUNS / "critique-followup-v4"


def read(path):
    return json.loads(path.read_bytes())


def main():
    if OUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUT}")
    manifest = read(DATASET / "shared-dataset-manifest.json")
    rows = [json.loads(line) for line in (DATASET / "entity-histories.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    baseline = read(RUNS / "gnn0-tabular-baselines-v1/ranking.json")
    spec = read(RUNS / "gnn0-spec-value-features-v1/report.json")
    neighbor = read(RUNS / "gnn0-neighbor-context-v1/report.json")
    neighbor_audit = read(RUNS / "gnn0-neighbor-context-audit-v1/report.json")
    neighbor_ablation = read(RUNS / "gnn0-neighbor-feature-ablation-v1/report.json")
    key_cv = read(RUNS / "gnn0-normalized-key-cv-v1/report.json")
    gnn1_missing = read(RUNS / "gnn1-missingness-audit-v2/report.json")
    loss_class = read(RUNS / "gnn0-loss-per-class-audit-v1/report.json")
    loss = read(RUNS / "gnn0-loss-ablation-v1/report.json")
    gnn1 = read(RUNS / "gnn1-direct-evaluation-v2/report.json")
    gnn1_scale = read(RUNS / "gnn1-scale-audit-v1/report.json")
    frontier = read(RUNS / "gnn1-operating-frontier-v1/report.json")
    gnn2_run = read(RUNS / "gnn1-gnn2-gnn0-context-v1/report.json")
    gnn2_diag = read(RUNS / "p0-diagnostics-v1/report.json")
    gnn2_predictions_path = RUNS / "gnn1-gnn2-gnn0-context-v1/validation-predictions.csv"

    def normalized_group(group):
        return re.sub(r"-(train|validation)-", "-", group, count=1)

    groups = {split: {normalized_group(r["group_id"]) for r in rows if r["split"] == split}
              for split in ("train", "validation")}
    overlap = groups["train"] & groups["validation"]
    row_overlap = {split: sum(normalized_group(r["group_id"]) in overlap
                              for r in rows if r["split"] == split)
                   for split in ("train", "validation")}
    grouped = {}
    for row in rows:
        grouped.setdefault(normalized_group(row["group_id"]), {"train": [], "validation": []})[row["split"]].append(row)
    shared_groups = {k: v for k, v in grouped.items() if v["train"] and v["validation"]}
    same_class_support = sum(set(r["target_entity_class"] for r in pair["train"])
                             == set(r["target_entity_class"] for r in pair["validation"])
                             for pair in shared_groups.values())
    same_bundle_support = sum(set(r["source_bundle"] for r in pair["train"])
                              == set(r["source_bundle"] for r in pair["validation"])
                              for pair in shared_groups.values())
    uid_overlap = sum(len(set(r["target_entity_id"] for r in pair["train"])
                          & set(r["target_entity_id"] for r in pair["validation"]))
                      for pair in shared_groups.values())
    labels_by_key = {}
    with (DATASET / "label-review.csv").open(newline="", encoding="utf-8-sig") as f:
        for label in csv.DictReader(f):
            labels_by_key.setdefault(normalized_group(label["group_id"]), {"train": [], "validation": []})[label["split"]].append(label)
    fault_majority_correct = fault_total = class_majority_correct = class_total = 0
    groups_with_same_label_support = groups_with_same_class_support = 0
    for key, pair in shared_groups.items():
        tr_classes = Counter(r["target_entity_class"] for r in pair["train"])
        va_classes = Counter(r["target_entity_class"] for r in pair["validation"])
        if tr_classes:
            class_majority_correct += va_classes[tr_classes.most_common(1)[0][0]]
            class_total += sum(va_classes.values())
        groups_with_same_class_support += set(tr_classes) == set(va_classes)
        labels = labels_by_key[key]
        tr_labels = Counter(r["proposed_label"] for r in labels["train"])
        va_labels = Counter(r["proposed_label"] for r in labels["validation"])
        if tr_labels:
            fault_majority_correct += va_labels[tr_labels.most_common(1)[0][0]]
            fault_total += sum(va_labels.values())
        groups_with_same_label_support += set(tr_labels) == set(va_labels)
    neighbor_pred_rows = []
    with (RUNS / "gnn0-neighbor-context-audit-v1/validation-predictions.csv").open(newline="", encoding="utf-8-sig") as f:
        neighbor_pred_rows = list(csv.DictReader(f))
    key_split_metrics = {}
    for model, column in (("base", "base_prediction"), ("enriched", "enriched_prediction")):
        key_split_metrics[model] = {}
        for partition, keep in (("shared_normalized_key", True), ("no_shared_key", False)):
            subset = [r for r in neighbor_pred_rows if (normalized_group(r["group_id"]) in overlap) == keep]
            key_split_metrics[model][partition] = {"rows_including_3_seeds": len(subset),
                "accuracy": sum(r[column] == r["target_entity_class"] for r in subset) / max(len(subset), 1)}
    per_class = {}
    classes = manifest["class_scope"]
    for name in ("base", "enriched"):
        per_class[name] = {}
        for i, cls in enumerate(classes):
            f1s = [seed["validation"][name]["per_class_f1"][i]
                   for seed in neighbor_audit["seed_results"]]
            per_class[name][cls] = sum(f1s) / len(f1s)
    base_val = baseline[0]
    spec_rf = spec["models"][0]
    nbr_base = neighbor["summary"]["base_89_features"]["random_forest_balanced"]
    nbr_aug = neighbor["summary"]["base_plus_neighbor_context"]["random_forest_balanced"]
    gnn1_val = gnn1["metrics"]["validation"]
    scale = gnn1_scale["score_and_metrics"]
    gnn2_boot = gnn2_diag["gnn2_validation_group_bootstrap"]
    with gnn2_predictions_path.open(newline="", encoding="utf-8-sig") as f:
        prediction_rows = list(csv.DictReader(f))
    validation_candidates = {r["group_id"]: int(r["candidate_count"]) for r in prediction_rows
                             if r["model"] == "root-gatv2" and r["split"] == "validation"}
    random_expected = {f"hit_at_{k}": sum(min(k, n) / n for n in validation_candidates.values()) / len(validation_candidates)
                       for k in (1, 3, 5)}
    random_expected["mrr"] = sum(sum(1 / rank for rank in range(1, n + 1)) / n
                                 for n in validation_candidates.values()) / len(validation_candidates)
    gnn2_mean = {key: sum(seed["validation"][key] for seed in gnn2_run["gnn2_validation_by_seed"].values()) / 3
                 for key in ("hit_at_1", "hit_at_3", "hit_at_5", "mrr")}
    report = {
        "artifact": "Claude critique follow-up audit",
        "status": "development_proxy_only",
        "dataset": {"classes": len(classes), "rows": manifest["rows_by_split"],
                    "groups": manifest["groups_by_split"], "test_materialized": False,
                    "independent_review": "pending for 1400/1400 normal/fault proposal labels"},
        "gnn0_protocol_check": {
            "baseline_random_forest_seed_count": len(read(RUNS / "gnn0-tabular-baselines-v1/report.json")["models"]["random_forest_balanced"]),
            "spec_random_forest_seed_count": len(spec_rf["train_group_oof"]),
            "neighbor_random_forest_seed_count": len(neighbor["metrics"]["base_plus_neighbor_context"]["random_forest_balanced"]),
            "neighbor_seed_count_matches_baseline": len(neighbor["metrics"]["base_plus_neighbor_context"]["random_forest_balanced"]) == len(read(RUNS / "gnn0-tabular-baselines-v1/report.json")["models"]["random_forest_balanced"]),
            "spec_seed_count_matches_baseline": len(spec_rf["train_group_oof"]) == len(read(RUNS / "gnn0-tabular-baselines-v1/report.json")["models"]["random_forest_balanced"]),
            "unrounded_deltas_percentage_points": {
                "neighbor_accuracy": 100 * (nbr_aug["mean_validation_accuracy"] - nbr_base["mean_validation_accuracy"]),
                "neighbor_macro_f1": 100 * (nbr_aug["mean_validation_macro_f1"] - nbr_base["mean_validation_macro_f1"]),
            },
            "rounding_note": "5.22 pp accuracy and 6.48 pp macro-F1 are rounded from unrounded means. Subtracting already-rounded display values can differ by 0.01 pp.",
            "spec_accuracy_mean_seed_results": [x["accuracy"] for x in spec_rf["validation_train_only"]],
        },
        "gnn0_neighbor_audit": {
            "neighbor_vocabulary": neighbor_audit["neighbor_vocabulary"],
            "neighbor_kind_source": neighbor_audit["neighbor_value_provenance"],
            "coverage": neighbor_audit["coverage"],
            "validation_subsets": {name: {subset: {k: m[k] for k in ("rows", "accuracy_mean_seed", "macro_f1_all_26_classes_mean_seed")}
                                           for subset, m in subsets.items()}
                                   for name, subsets in neighbor_audit["validation_subset_metrics"].items()},
            "per_class_validation_macro_mean_seed_f1": per_class,
            "paired_group_bootstrap_delta": neighbor_audit["paired_group_bootstrap_delta_enriched_minus_base"],
            "one_two_hop_flag_and_shuffle_ablation": neighbor_ablation["summary"],
            "interpretation": "The augmented RF is correct on all 54 Validation rows with context; these rows cover only Gateway (30), DaemonSet (12), StatefulSet (12). On 482 rows without context, accuracy rises only from 41.29% to 42.67%. Context is useful for these three classes but coverage is sparse and confounded with scenario/template availability; not evidence of general 26-class improvement.",
            "shuffle_interpretation": "Shuffling neighbor vectors among targets within each group does not reduce the overall metric (it slightly increases it). This argues against attributing the gain to correct target-to-neighbor alignment; group/template-level cues or noise are plausible. Combined with split-normalized key overlap, do not claim neighbor-context improvement until a template-held-out run succeeds.",
            "flag_only_model": neighbor_audit["validation_subset_metrics"]["has_neighbor_only"],
        },
        "split_template_overlap_diagnostic": {
            "method": "Normalize each group_id by replacing its first -train- or -validation- token with a common token; compare unique normalized keys.",
            "unique_normalized_train_keys": len(groups["train"]),
            "unique_normalized_validation_keys": len(groups["validation"]),
            "shared_normalized_keys": len(overlap),
            "validation_key_share_with_train_match": len(overlap) / max(len(groups["validation"]), 1),
            "rows_with_shared_normalized_key": row_overlap,
            "same_target_class_support_in_all_shared_pairs": same_class_support,
            "same_source_bundle_in_all_shared_pairs": same_bundle_support,
            "exact_target_uid_overlap": uid_overlap,
            "within_key_majority_probes": {"target_class_accuracy_on_shared_validation_rows": class_majority_correct / max(class_total, 1),
                                            "normal_fault_accuracy_on_shared_validation_rows": fault_majority_correct / max(fault_total, 1),
                                            "shared_pairs_with_same_class_support": groups_with_same_class_support,
                                            "shared_pairs_with_same_label_support": groups_with_same_label_support},
            "gnn0_accuracy_by_key_partition": key_split_metrics,
            "interpretation": "All 92 shared normalized keys have identical target-class support and source_bundle between Train/Validation; no exact target UID is shared. This strongly indicates paired/shared scenario templates or case families, though not necessarily the same runtime system. Validation is not proven template-held-out until group_id semantics are confirmed and an appropriate holdout is evaluated.",
        },
        "gnn0_normalized_key_holdout_cv": {"folds": len(key_cv["folds"]),
            "normalized_keys": key_cv["normalized_keys"], "mean_over_fold_seed_scores": key_cv["mean_over_fold_seed_scores"],
            "interpretation": key_cv["warning"]},
        "gnn0_loss_per_class_audit": {"zero_f1_classes_all_seeds": {
            mode: [c for c, metrics in perclass.items() if all(run["per_class"][c]["f1"] == 0 for run in loss_class["per_seed"][mode])]
            for mode, perclass in loss_class["mean_and_seed_sd_by_class"].items()},
            "full_classwise_report": "runs/gnn0-loss-per-class-audit-v1/report.json"},
        "gnn1_missingness_and_fold_agreement": {
            "validation_pre_cutoff_windows": gnn1_missing["split_summaries"]["validation"]["precutoff_observed_windows"],
            "validation_context_source_count": gnn1_missing["split_summaries"]["validation"]["observed_context_sources_count"],
            "validation_source_patterns": gnn1_missing["split_summaries"]["validation"]["exact_source_availability_pattern"],
            "validation_metrics_by_class": gnn1_missing["split_summaries"]["validation"]["entity_class"],
            "fold_score_rank_agreement": gnn1_missing["validation_fold_score_rank_agreement"],
            "fn_fp_review_lists": {key: len(value) for key, value in gnn1_missing["label_review_error_lists"].items()},
            "interpretation": "High rank correlation does not remove threshold errors. All rows with any single observed context source were classified correctly at both thresholds in this previously inspected Validation, a strong sandbox-pattern signal that needs independent label review and template-held-out replication."},
        "gnn0_loss_protocol_audit": {
            "seed_count": len(loss["models"]["uniform_ce"]["validation"]),
            "class_count_metric": "macro-F1 is computed over all 26 class labels; all are present in Validation.",
            "loss_implementation": "uniform CE uses unit weights; inverse-sqrt and effective-number pass per-class weights to cross_entropy; focal multiplies per-example focal loss by inverse-sqrt class weights.",
            "effective_number_beta": loss["effective_number_beta"],
            "per_seed_validation": {mode: values["validation"] for mode, values in loss["models"].items()},
            "interpretation": "The similar macro-F1 values are real in the saved run and not due to omitting absent classes. Accuracy for effective-number CE is unstable across seeds. This three-seed screen is inconclusive for selecting a loss; inspect classwise confusion and repeat with a predeclared group-CV protocol before concluding that losses do not help.",
        },
        "gnn1_threshold_and_scale": {
            "train_oof_selected_threshold": gnn1["threshold_selected_on_train_group_oof"],
            "validation_full_model_at_threshold": gnn1_val["threshold_selected_on_train_group_oof"],
            "validation_always_normal_accuracy": 348 / 536,
            "validation_always_fault_f1": 2 * 188 / (2 * 188 + 348),
            "score_band_between_thresholds": scale["validation_full_train_fit"]["band_train_threshold_to_0_5"],
            "validation_fold_model_metrics": {k: {"median_score": v["scores"]["all_score_quantiles"]["0.5"],
                                                  "at_0_5": v["metrics"]["0.5"],
                                                  "at_oof_selected_threshold": v["metrics"]["train_oof_best_f1"]}
                                              for k, v in scale.items() if k.startswith("validation_fold_")},
            "validation_full_fit_median_score": scale["validation_full_train_fit"]["scores"]["all_score_quantiles"]["0.5"],
            "train_oof_median_score": scale["train_group_oof"]["scores"]["all_score_quantiles"]["0.5"],
            "interpretation": "Fold models on Validation show the same low-threshold false-alarm problem, so score-scale shift from full-Train fit is only a partial explanation. At threshold 0.21155, full-fit Validation puts 182 normal and 111 fault rows in the band below 0.5; fault prevalence in that band is near the overall Validation prevalence. Do not select a threshold until the operation's false-alarm constraint is fixed and the score/label issues are reviewed.",
            "threshold_frontier": frontier["caps"],
        },
        "gnn2_pipeline_and_baselines": {
            "gnn0_score_policy": gnn2_run["gnn0_source"],
            "gnn1_score_policy": gnn2_run["gnn1_source"],
            "validation_controls": {"random": gnn2_run["random_validation_hit_at_1"],
                                    "class_prior": gnn2_run["class_prior_validation"],
                                    "degree_only": gnn2_run["degree_only_validation"],
                                    "gnn1_anomaly_only": gnn2_run["gnn1_anomaly_only_validation"]},
            "candidate_count_distribution": dict(Counter(validation_candidates.values())),
            "uniform_random_expected_metrics_from_candidate_counts": random_expected,
            "gnn2_mean_seed_validation_metrics": gnn2_mean,
            "group_bootstrap": gnn2_boot,
            "interpretation": "Train GNN0 scores are group-OOF and Validation GNN0 scores are Train-only; GNN1 scores similarly switch from group-OOF to a full-Train model. GNN2 Hit@5 (98.37%) exceeds uniform-random expectation (79.27%) but is below class-prior Hit@5 (100%); Hit@3 is also below class-prior (94.72% vs 95.12%). Hit@1 is above both uniform random and class prior. The bootstrap does not include seed or model-selection uncertainty.",
        },
        "claim_status": {
            "confirmed": ["No >80% claim is supported.", "GNN1 accuracy alone hides the fault-recall/false-alarm tradeoff.", "GNN2 Hit@1 CI includes 80% and is too broad to claim pass/fail."],
            "corrected_from_prior_summary": ["The GNN0 baseline/spec/neighbor comparisons each use 3 seeds; the apparent 42.54%-versus-43.22% denominator clue was coincidental.", "Exact unrounded GNN0 score differences round to +5.22 pp accuracy and +6.48 pp macro-F1."],
            "open": ["Meaning of normalized group_id overlap and whether it represents shared template/system/case.", "Template/system-held-out performance.", "Independent label review and locked Test."]
        },
        "source_artifacts": [
            "runs/gnn0-neighbor-context-audit-v1/report.json",
            "runs/gnn0-neighbor-feature-ablation-v1/report.json",
            "runs/gnn0-normalized-key-cv-v1/report.json",
            "runs/gnn0-loss-per-class-audit-v1/report.json",
            "runs/gnn1-missingness-audit-v2/report.json",
            "runs/gnn1-scale-audit-v1/report.json",
            "runs/gnn1-operating-frontier-v1/report.json",
            "runs/gnn0-loss-ablation-v1/report.json",
            "runs/p0-diagnostics-v1/report.json",
        ],
    }
    OUT.mkdir(parents=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT / "report.json"),
                      "shared_normalized_group_ids": len(overlap),
                      "validation_rows_with_train_key_match": row_overlap["validation"],
                      "neighbor_subset": report["gnn0_neighbor_audit"]["validation_subsets"],
                      "gnn1_band": report["gnn1_threshold_and_scale"]["score_band_between_thresholds"]}, indent=2))


if __name__ == "__main__":
    main()
