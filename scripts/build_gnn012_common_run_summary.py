"""Summarize sequential GNN development runs bound to the shared 26-class DKG dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
RUNS = DATASET / "runs"


def read(path: Path):
    return json.loads(path.read_bytes())


def mean(items, key):
    return sum(item[key] for item in items) / len(items)


FOLLOWUP_RUNS = {
    "gnn1_signal_vs_artifact": "gnn1-signal-vs-artifact-v1/report.json",
    "gnn0_bundle_family_cv": "gnn0-bundle-family-cv-v1/report.json",
    "independent_review_sample": "independent-review-sample-v1/sample-summary.json",
}


def followup_links():
    links = {
        name: (RUNS / path).relative_to(DATASET).as_posix()
        for name, path in FOLLOWUP_RUNS.items()
        if (RUNS / path).is_file()
    }
    return {"status": "development proxy, không phải Test", "runs": links}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--append-followup", action="store_true",
                        help="Add the follow-up links to the existing summary without rebuilding earlier fields.")
    args = parser.parse_args()
    if args.append_followup:
        followup = followup_links()
        if set(followup["runs"]) != set(FOLLOWUP_RUNS):
            parser.error("All three follow-up artifacts are required")
        out = DATASET / "training-summary.json"
        summary = read(out)
        if "followup_2026_12_03" in summary:
            parser.error("The follow-up section already exists")
        summary["followup_2026_12_03"] = followup
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return
    gnn0_telemetry = read(RUNS / "gnn0-dkg-adapter-v1/report.json")
    gnn0_structure = read(RUNS / "gnn0-structural-adapter-v1/report.json")
    gnn0_combined = read(RUNS / "gnn0-structural-telemetry-adapter-v1/report.json")
    gnn0_tabular = read(RUNS / "gnn0-tabular-baselines-v1/ranking.json")
    gnn0_hybrid = read(RUNS / "gnn0-source-kind-fallback-v3/report.json")
    cascade = read(RUNS / "gnn1-gnn2-gnn0-context-v1/report.json")
    cnn = read(RUNS / "gnn1-gnn2-gnn0-context-v1/cnn-late-fusion-v1/report.json")
    gnn1_direct_path = RUNS / "gnn1-direct-evaluation-v2/report.json"
    p0_path = RUNS / "p0-diagnostics-v1/report.json"
    spec_ablation_path = RUNS / "gnn0-spec-value-features-v1/report.json"
    frontier_path = RUNS / "gnn1-operating-frontier-v1/report.json"
    loss_ablation_path = RUNS / "gnn0-loss-ablation-v1/report.json"
    neighbor_ablation_path = RUNS / "gnn0-neighbor-context-v1/report.json"
    critique_followup_path = RUNS / "critique-followup-v4/report.json"
    critique_followup_v5_path = RUNS / "critique-followup-v5/report.json"
    critique_followup_v7_path = RUNS / "critique-followup-v7/report.json"
    gnn1_direct = read(gnn1_direct_path) if gnn1_direct_path.exists() else None
    p0 = read(p0_path) if p0_path.exists() else None
    spec_ablation = read(spec_ablation_path) if spec_ablation_path.exists() else None
    gnn1_frontier = read(frontier_path) if frontier_path.exists() else None
    loss_ablation = read(loss_ablation_path) if loss_ablation_path.exists() else None
    neighbor_ablation = read(neighbor_ablation_path) if neighbor_ablation_path.exists() else None
    critique_followup = read(critique_followup_path) if critique_followup_path.exists() else None
    critique_followup_v5 = read(critique_followup_v5_path) if critique_followup_v5_path.exists() else None
    critique_followup_v7 = read(critique_followup_v7_path) if critique_followup_v7_path.exists() else None
    data = read(DATASET / "shared-dataset-manifest.json")
    prior = read(ROOT / "results/gnn2-dkg-26-proxy-ranker-v1/report.json")
    prior_by_seed = [row["validation"] for row in prior["gnn2_validation_by_seed"].values()]
    gnn2_by_seed = [row["validation"] for row in cascade["gnn2_validation_by_seed"].values()]
    cnn_by_seed = [row["validation"] for row in cnn["comparison"]["validation"]["CNN_late_fusion_with_GNN0_probabilities"].values()]
    summary = {
        "artifact": "Shared GNN0-DKG-GNN1-GNN2 development run summary",
        "schema_version": "gnn012-common-dkg-run-summary-v1",
        "dataset": DATASET.relative_to(ROOT).as_posix(),
        "dataset_manifest": data,
        "split_overlap_audit": (critique_followup["split_template_overlap_diagnostic"]
                                if critique_followup else "not computed"),
        "scope": ["GNN0", "DKG", "GNN1", "GNN2"],
        "test_materialized": False,
        "overall_status": "DEVELOPMENT_PROXY_ONLY; NOT ACCEPTANCE",
        "gnn0": {
            "cohort": {"classes": 26, "train_rows": data["rows_by_split"]["train"],
                       "validation_rows": data["rows_by_split"]["validation"]},
            "telemetry_only": {"accuracy": gnn0_telemetry["comparison"]["full_telemetry"]["mean_validation_accuracy"],
                                "macro_f1": gnn0_telemetry["comparison"]["full_telemetry"]["mean_validation_macro_f1"],
                                "mask_only_accuracy": gnn0_telemetry["comparison"]["mask_only_baseline"]["mean_validation_accuracy"],
                                "mask_only_macro_f1": gnn0_telemetry["comparison"]["mask_only_baseline"]["mean_validation_macro_f1"]},
            "structure_only": {"accuracy": gnn0_structure["mean_validation_accuracy"],
                               "macro_f1": gnn0_structure["mean_validation_macro_f1"],
                               "feature_count": gnn0_structure["records"]["structural_vocabulary_size"] + 4,
                               "histories_with_any_structure": sum(int(k) > 0 and v for k, v in gnn0_structure["coverage"].items())},
            "structure_plus_telemetry": {"accuracy": gnn0_combined["mean_validation_accuracy"],
                                         "macro_f1": gnn0_combined["mean_validation_macro_f1"],
                                         "feature_count": gnn0_combined["records"]["feature_width"]},
            "classical_tabular_baselines": gnn0_tabular,
            "worst_validation_f1_classes": (p0["gnn0_per_class"]["worst_f1_classes"]
                                             if p0 else "not computed"),
            "safe_spec_value_ablation": ({
                "feature_coverage": spec_ablation["feature_coverage"],
                "random_forest_mean_oof_macro_f1": spec_ablation["models"][0]["mean_oof_macro_f1"],
                "random_forest_mean_validation_accuracy": spec_ablation["models"][0]["mean_validation_accuracy"],
                "random_forest_mean_validation_macro_f1": spec_ablation["models"][0]["mean_validation_macro_f1"],
                "comparison_baseline_89_feature_rf": {
                    "mean_oof_macro_f1": gnn0_tabular[0]["mean_oof_macro_f1"],
                    "mean_validation_accuracy": gnn0_tabular[0]["mean_validation_accuracy"],
                    "mean_validation_macro_f1": gnn0_tabular[0]["mean_validation_macro_f1"],
                },
                "decision": "Do not adopt: safe spec numeric/enum features did not improve this RF baseline.",
            } if spec_ablation else "not computed"),
            "loss_function_ablation": ({
                "runs": loss_ablation["summary"],
                "decision": "No loss choice produced a meaningful validation macro-F1 improvement; effective-number weighting improved Train OOF macro-F1 but not Validation. Keep the existing weighted loss pending more data/features.",
            } if loss_ablation else "not computed"),
            "neighbor_groupmean_key_audit": (critique_followup_v5["gnn0_groupmean_neighbor"]
                                             if critique_followup_v5 else "not computed"),
            "neighbor_kind_overlap_audit": (critique_followup_v7["gnn0_neighbor_kind_overlap"]
                                            if critique_followup_v7 else "not computed"),
            "neighbor_graph_context_ablation": ({
                "base_features": neighbor_ablation["summary"]["base_89_features"]["random_forest_balanced"],
                "base_plus_neighbor_context": neighbor_ablation["summary"]["base_plus_neighbor_context"]["random_forest_balanced"],
                "neighbor_vocabulary_size": neighbor_ablation["train_neighbor_vocabulary_size"],
                "histories_with_any_context": neighbor_ablation["histories_with_any_neighbor_context"],
                "decision": "Promising development signal only; this is cutoff-safe tabular neighbor context, not a full graph GNN, and labels remain proxy labels.",
            } if neighbor_ablation else "not computed"),
            "neighbor_context_audit": (critique_followup["gnn0_neighbor_audit"]
                                       if critique_followup else "not computed"),
            "neighbor_isolation_and_shuffle_audit": (critique_followup["gnn0_neighbor_audit"]["one_two_hop_flag_and_shuffle_ablation"]
                                                      if critique_followup else "not computed"),
            "normalized_key_holdout_cv_diagnostic": (critique_followup["gnn0_normalized_key_holdout_cv"]
                                                      if critique_followup else "not computed"),
            "loss_per_class_audit": (critique_followup["gnn0_loss_per_class_audit"]
                                     if critique_followup else "not computed"),
            "source_kind_plus_missing_type_fallback": {
                "source_kind_validation_coverage": gnn0_hybrid["source_kind_route"]["validation_coverage"],
                "source_kind_accuracy": gnn0_hybrid["source_kind_route"]["validation_exact_kind_accuracy"],
                "fallback_accuracy_on_missing_kind": gnn0_hybrid["learned_fallback_on_missing_kind_rows"]["accuracy"],
                "hybrid_validation_accuracy": gnn0_hybrid["hybrid_source_kind_plus_fallback"]["accuracy"],
                "hybrid_validation_macro_f1": gnn0_hybrid["hybrid_source_kind_plus_fallback"]["macro_f1_present_classes"],
                "confidence_0_5_operating_point": gnn0_hybrid["hybrid_abstention_operating_points"]["0.5"],
                "interpretation": "Source kind is deterministic resolution, not learned-model accuracy. Low-confidence missing-kind cases abstain.",
            },
            "interpretation": "Pure learned class prediction remains weak. The defensible system improvement is exact source-type resolution plus a calibrated fallback and abstention; the hybrid Validation score must not be reported as pure GNN0 accuracy.",
        },
        "gnn1": {
            "architecture": "GATv2+GRU",
            "input": "same DKG 26-class histories plus cutoff-matched GNN0 telemetry-adapter probabilities",
            "train_policy": "3-fold group OOF; Validation from Train-only fit",
            "validation_fault_f1_by_epoch": "see cascade report history",
            "score_rows_for_gnn2": cascade["gnn1_source"]["candidate_score_file_sha256"],
            "direct_binary_metrics": ({
                "status": gnn1_direct["status"],
                "labels_independently_reviewed": gnn1_direct["independent_review"],
                "threshold_0_5_validation": gnn1_direct["metrics"]["validation"]["threshold_0_5"],
                "threshold_selected_on_train_group_oof": gnn1_direct["threshold_selected_on_train_group_oof"],
                "validation_at_train_oof_threshold": gnn1_direct["metrics"]["validation"]["threshold_selected_on_train_group_oof"],
                "validation_group_bootstrap": gnn1_direct["metrics"]["validation"].get("group_bootstrap_f1_at_train_oof_threshold"),
                "false_alarm_constrained_frontier": (gnn1_frontier["caps"] if gnn1_frontier else "not computed"),
                "oof_validation_scale_audit": (critique_followup["gnn1_threshold_and_scale"]
                                               if critique_followup else "not computed"),
                "missingness_and_fold_agreement_audit": (critique_followup["gnn1_missingness_and_fold_agreement"]
                                                          if critique_followup else "not computed"),
                "probe_only_baseline_and_score_band_crosstabs": (critique_followup_v5["gnn1_probe_only"]
                                                                  if critique_followup_v5 else "not computed"),
                "content_ablation_and_context_lineage": (critique_followup_v7["gnn1_content_ablation"]
                                                          if critique_followup_v7 else "not computed"),
                "independent_fn_review_queue": ("runs/critique-followup-v7/gnn1-fn-independent-review-queue.csv"
                                                 if critique_followup_v7 else "not computed"),
                "warning": "Train-OOF F1 threshold has a high Validation false-alarm rate; choose operating point using an agreed false-alarm/review-capacity constraint.",
            } if gnn1_direct else "direct metrics not computed"),
        },
        "gnn2": {
            "architecture": "GATv2 candidate ranker",
            "validation_incidents": cascade["records_by_split"]["validation"],
            "candidate_count_mean": cascade["candidate_count_mean_by_split"]["validation"],
            "hit_at_1_mean": mean(gnn2_by_seed, "hit_at_1"),
            "hit_at_3_mean": mean(gnn2_by_seed, "hit_at_3"),
            "hit_at_5_mean": mean(gnn2_by_seed, "hit_at_5"),
            "mrr_mean": mean(gnn2_by_seed, "mrr"),
            "label_status": cascade["label_status"],
            "validation_group_bootstrap": (p0["gnn2_validation_group_bootstrap"]
                                           if p0 else "not computed"),
            "validation_baselines_and_random_expectation": (critique_followup["gnn2_pipeline_and_baselines"]
                                                            if critique_followup else "not computed"),
            "normalized_key_root_prior_audit": (critique_followup_v5["gnn2_normalized_key_root_prior"]
                                                if critique_followup_v5 else "not computed"),
            "group_difficulty_audit": (critique_followup_v7["gnn2_group_difficulty"]
                                       if critique_followup_v7 else "not computed"),
        },
        "mentor_methods": {
            "P0_independent_models": "RUN — development proxies only; metrics are task-specific and not one accuracy.",
            "P1_weighted_logits": "NOT APPLICABLE — entity class, fault detection and root ranking outputs differ in target semantics.",
            "P2_joint_weighted_loss": "BLOCKED — aligned independently reviewed multi-task labels are unavailable.",
            "P3_full_task_head_CNN": "BLOCKED — full multi-task labels/logit alignment are unavailable.",
            "P3_GNN2_ranking_head_CNN_ablation": {
                "hit_at_1_mean": mean(cnn_by_seed, "hit_at_1"),
                "mrr_mean": mean(cnn_by_seed, "mrr"),
                "matched_GNN2_GATv2_hit_at_1_mean": mean(gnn2_by_seed, "hit_at_1"),
                "interpretation": "CNN ranking head does not improve over matched GATv2; not the full P3 method.",
            },
            "sequential_source_confirmed_class_comparator": {
                "hit_at_1_mean": mean(prior_by_seed, "hit_at_1"),
                "mrr_mean": mean(prior_by_seed, "mrr"),
                "interpretation": "Same proxy task/split with authoritative DKG type context; stronger than predicted GNN0 telemetry probabilities.",
            },
        },
        "claim_limits": [
            "GNN1 phase labels are controlled-sandbox proposals; independent review is pending for most of the 26-class cohort.",
            "GNN2 targets are sandbox injection.target_uid proxies and are not verified production root causes.",
            "Validation was used for model selection; do not report it as untouched final performance.",
            "The adapter runs are MLP feature adapters, not the frozen GNN0 V8 checkpoint; the canonical GNN0 weights are not present in this repository snapshot.",
            "P3 CNN is a ranking-head ablation only; no full multi-task P2/P3 claim is supported.",
            "GNN1 direct metrics and GNN2 confidence intervals are exploratory Validation results; the labels are pending independent review and no untouched Test set exists.",
        ],
    }
    out = DATASET / "training-summary.json"
    followup = followup_links()
    if followup["runs"]:
        summary["followup_2026_12_03"] = followup
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "status": summary["overall_status"],
                      "gnn0_combined_accuracy": summary["gnn0"]["structure_plus_telemetry"]["accuracy"],
                      "gnn1_fault_f1": "see detailed run report",
                      "gnn2_hit_at_1": summary["gnn2"]["hit_at_1_mean"],
                      "cnn_hit_at_1": summary["mentor_methods"]["P3_GNN2_ranking_head_CNN_ablation"]["hit_at_1_mean"]}, indent=2))


if __name__ == "__main__":
    main()
