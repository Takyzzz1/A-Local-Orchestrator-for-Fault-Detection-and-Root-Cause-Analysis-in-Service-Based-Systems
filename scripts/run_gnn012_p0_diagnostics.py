"""Create P0 diagnostics for the frozen shared DKG 26-class development run."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
RUNS = DATASET / "runs"
DEFAULT_OUTPUT = RUNS / "p0-diagnostics-v1"


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def class_diagnostics():
    manifest = json.loads((DATASET / "shared-dataset-manifest.json").read_bytes())
    classes = manifest["class_scope"]
    rows = [json.loads(line) for line in (DATASET / "entity-histories.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    support = {split: Counter(r["target_entity_class"] for r in rows if r["split"] == split)
               for split in ("train", "validation")}
    report = json.loads((RUNS / "gnn0-structural-telemetry-adapter-v1/report.json").read_bytes())
    by_class = {}
    for i, name in enumerate(classes):
        rows_by_seed = []
        for run in report["validation_metrics_by_seed"]:
            matrix = np.asarray(run["confusion_matrix"], dtype=np.float64)
            tp = matrix[i, i]
            precision = tp / matrix[:, i].sum() if matrix[:, i].sum() else 0.0
            recall = tp / matrix[i, :].sum() if matrix[i, :].sum() else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            rows_by_seed.append({"seed": run["seed"], "precision": precision, "recall": recall, "f1": f1})
        by_class[name] = {
            "train_support": support["train"][name],
            "validation_support": support["validation"][name],
            "mean_precision": float(np.mean([x["precision"] for x in rows_by_seed])),
            "mean_recall": float(np.mean([x["recall"] for x in rows_by_seed])),
            "mean_f1": float(np.mean([x["f1"] for x in rows_by_seed])),
            "per_seed": rows_by_seed,
        }
    return {"class_order": classes, "by_class": by_class,
            "worst_f1_classes": sorted(classes, key=lambda c: (by_class[c]["mean_f1"], c))[:10],
            "source_run": "gnn0-structural-telemetry-adapter-v1",
            "source_metrics": [{"seed": r["seed"], "accuracy": r["accuracy"],
                                "macro_f1": r["macro_f1_present_classes"]}
                               for r in report["validation_metrics_by_seed"]]}


def gnn1_alignment():
    labels = read_csv(DATASET / "label-review.csv")
    scores = read_csv(RUNS / "gnn1-gnn2-gnn0-context-v1/gnn1-candidate-scores.csv")
    label_index = {(r["split"], r["group_id"], r["target_entity_id"], float(r["prediction_time"])): r
                   for r in labels}
    score_index = {(r["split"], r["group_id"], r["candidate_entity_id"], float(r["prediction_time"])): r
                   for r in scores}
    common = label_index.keys() & score_index.keys()
    matched_labels = Counter(label_index[key]["proposed_label"] for key in common)
    matched_splits = Counter(key[0] for key in common)
    return {
        "label_rows": len(labels), "score_rows": len(scores), "exact_key_matches": len(common),
        "matched_by_split": dict(matched_splits), "matched_label_classes": dict(matched_labels),
        "independent_review_status": dict(Counter(label_index[key]["independent_review"] for key in common)),
        "estimable_binary_classification_metrics": False,
        "reason": "Exact candidate-score join matches fault proposals only; no matched normal rows. The score CSV is a candidate-score export, not a complete GNN1 binary evaluation ledger.",
    }


def gnn2_group_bootstrap(replicates=10000, seed=1305):
    path = RUNS / "gnn1-gnn2-gnn0-context-v1/validation-predictions.csv"
    rows = read_csv(path)
    rows = [r for r in rows if r["model"] == "root-gatv2" and r["split"] == "validation"]
    seeds = sorted({int(r["seed"]) for r in rows})
    group_to_rows = defaultdict(list)
    for row in rows:
        group_to_rows[row["group_id"]].append(row)
    groups = sorted(group_to_rows)
    per_seed = {}
    for s in seeds:
        part = [r for r in rows if int(r["seed"]) == s]
        ranks = np.asarray([int(r["root_rank"]) for r in part], dtype=np.float64)
        per_seed[str(s)] = {"incidents": len(part), "hit_at_1": float(np.mean(ranks <= 1)),
                            "mrr": float(np.mean(1 / ranks))}
    rng = np.random.default_rng(seed)
    samples = np.empty((replicates, 2), dtype=np.float64)
    group_indices = {group: [i for i, r in enumerate(rows) if r["group_id"] == group] for group in groups}
    seed_arr = np.asarray([int(r["seed"]) for r in rows])
    hit_arr = np.asarray([int(r["root_rank"]) == 1 for r in rows], dtype=np.float64)
    mrr_arr = np.asarray([1 / int(r["root_rank"]) for r in rows], dtype=np.float64)
    for b in range(replicates):
        draw = rng.choice(groups, size=len(groups), replace=True)
        mult = Counter(draw.tolist())
        weights = np.zeros(len(rows), dtype=np.float64)
        for group, n in mult.items():
            weights[group_indices[group]] = n
        seed_metrics = []
        for s in seeds:
            w = weights * (seed_arr == s)
            denom = w.sum()
            seed_metrics.append((float((w * hit_arr).sum() / denom), float((w * mrr_arr).sum() / denom)))
        samples[b] = np.mean(np.asarray(seed_metrics), axis=0)
    return {
        "incidents_per_seed": len([r for r in rows if int(r["seed"]) == seeds[0]]),
        "validation_groups": len(groups), "seeds": seeds,
        "point_estimate_mean_seed_hit_at_1": float(np.mean([v["hit_at_1"] for v in per_seed.values()])),
        "point_estimate_mean_seed_mrr": float(np.mean([v["mrr"] for v in per_seed.values()])),
        "per_seed": per_seed,
        "group_bootstrap": {
            "replicates": replicates, "seed": seed,
            "hit_at_1_percentile_95_ci": np.quantile(samples[:, 0], [0.025, 0.975]).tolist(),
            "mrr_percentile_95_ci": np.quantile(samples[:, 1], [0.025, 0.975]).tolist(),
            "method": "Resample validation group_id clusters with replacement; compute incident-weighted metrics per seed, then average seeds.",
        },
        "limitation": "Exploratory interval on a fixed proxy Validation cohort. It does not correct for model selection on Validation, nor replace an untouched independent Test set.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Immutable output exists: {args.output}")
    args.output.mkdir(parents=True)
    result = {
        "artifact": "GNN0-DKG-GNN1-GNN2 P0 diagnostics",
        "status": "development_proxy_only",
        "gnn0_per_class": class_diagnostics(),
        "gnn1_label_score_alignment": gnn1_alignment(),
        "gnn2_validation_group_bootstrap": gnn2_group_bootstrap(args.bootstrap_replicates),
        "review_and_test": {"normal_fault_labels": 1400, "independently_approved": 0,
                             "test_materialized": False},
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output),
                      "gnn1_alignment": result["gnn1_label_score_alignment"],
                      "gnn2_group_bootstrap": result["gnn2_validation_group_bootstrap"]["group_bootstrap"],
                      "gnn0_worst_f1": {c: result["gnn0_per_class"]["by_class"][c]["mean_f1"]
                                        for c in result["gnn0_per_class"]["worst_f1_classes"]}}, indent=2))


if __name__ == "__main__":
    main()
