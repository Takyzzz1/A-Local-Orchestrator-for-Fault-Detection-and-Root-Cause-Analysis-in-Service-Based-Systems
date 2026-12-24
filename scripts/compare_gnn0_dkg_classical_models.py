"""Compare grouped tabular baselines for GNN0 on the frozen DKG 26-class split.

This is a development experiment, not a replacement for the canonical GNN0.
All transforms are fitted inside each grouped training fold. The common dataset,
group split, targets and feature exclusions are checked and preserved.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train_gnn0_dkg_structural_adapter import FOLDS, SEEDS, load_shapes
from train_gnn0_dkg_telemetry_adapter import FEATURES as TELEMETRY_FEATURES, row_features

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
DEFAULT_OUTPUT = DEFAULT_DATASET / "runs/gnn0-tabular-baselines-v1"


def build_features(rows):
    train_rows = [row for row in rows if row["split"] == "train"]
    vocabulary = sorted({path for row in train_rows for path in row["structural_paths"]})
    names = [f"spec_path:{path}" for path in vocabulary] + [
        "structure_observed_fraction", "mean_spec_object_count", "mean_spec_array_count", "mean_spec_scalar_count",
    ]
    names += [name for window in range(3) for feature in TELEMETRY_FEATURES
              for name in (f"log1p_{feature}@window{window}", f"{feature}_observed@window{window}")]
    x = []
    for row in rows:
        paths = set(row["structural_paths"])
        structural = [float(path in paths) for path in vocabulary]
        structural += [row["structural_observed_windows"] / 3.0, *row["structural_counts"]]
        x.append(structural + row_features(row))
    return np.asarray(x, dtype=np.float32), names


def metrics(y_true, y_pred, class_names):
    labels = np.arange(len(class_names))
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = {name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                        "support": int(support[i])}
                 for i, name in enumerate(class_names)}
    return {"rows": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "per_class": per_class}


def model_factories(seed):
    return {
        "logistic_balanced": lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2500, class_weight="balanced", C=1.0, random_state=seed)),
        "svm_rbf_balanced": lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            SVC(C=2.0, kernel="rbf", class_weight="balanced", probability=False, random_state=seed)),
        "extra_trees_balanced": lambda: ExtraTreesClassifier(
            n_estimators=160, min_samples_leaf=2, max_features=0.8,
            class_weight="balanced", random_state=seed, n_jobs=1),
        "random_forest_balanced": lambda: RandomForestClassifier(
            n_estimators=160, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced_subsample", random_state=seed, n_jobs=1),
        "hist_gradient_balanced": lambda: HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0,
            random_state=seed),
    }


def fit_model(model, x, y, fit_idx):
    # HistGradientBoosting has no class_weight argument; supply inverse-frequency weights.
    if isinstance(model, HistGradientBoostingClassifier):
        counts = np.bincount(y[fit_idx], minlength=int(y.max()) + 1)
        weights = np.asarray([1.0 / max(counts[label], 1) for label in y[fit_idx]], dtype=np.float64)
        weights *= len(weights) / weights.sum()
        model.fit(x[fit_idx], y[fit_idx], sample_weight=weights)
    else:
        model.fit(x[fit_idx], y[fit_idx])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Immutable output exists: {args.output}")
    rows, source_report = load_shapes(args.dataset)
    x, feature_names = build_features(rows)
    class_names = sorted(source_report["classes"])
    class_to_id = {name: index for index, name in enumerate(class_names)}
    y = np.asarray([class_to_id[row["target_entity_class"]] for row in rows], dtype=np.int64)
    train_idx = np.asarray([i for i, row in enumerate(rows) if row["split"] == "train"], dtype=np.int64)
    val_idx = np.asarray([i for i, row in enumerate(rows) if row["split"] == "validation"], dtype=np.int64)
    groups = sorted({rows[i]["group_id"] for i in train_idx})
    all_results = {}

    for name in model_factories(0):
        per_seed = []
        for seed in SEEDS:
            shuffled = groups.copy()
            random.Random(seed).shuffle(shuffled)
            fold_by_group = {group: fold for i, group in enumerate(shuffled) for fold in [i % FOLDS]}
            oof_pred = np.full(len(rows), -1, dtype=np.int64)
            for fold in range(FOLDS):
                held_groups = {group for group in groups if fold_by_group[group] == fold}
                held = np.asarray([i for i in train_idx if rows[i]["group_id"] in held_groups], dtype=np.int64)
                fit_idx = np.asarray([i for i in train_idx if rows[i]["group_id"] not in held_groups], dtype=np.int64)
                if set(rows[i]["group_id"] for i in held) & set(rows[i]["group_id"] for i in fit_idx):
                    raise ValueError("Group leakage in OOF fold")
                model = fit_model(model_factories(seed * 10 + fold)[name](), x, y, fit_idx)
                oof_pred[held] = model.predict(x[held])
            if np.any(oof_pred[train_idx] < 0):
                raise ValueError("Incomplete group OOF predictions")
            oof_metrics = metrics(y[train_idx], oof_pred[train_idx], class_names)
            final_model = fit_model(model_factories(seed * 10 + 9)[name](), x, y, train_idx)
            val_pred = final_model.predict(x[val_idx])
            per_seed.append({"seed": seed, "train_group_oof": oof_metrics,
                             "validation_train_only": metrics(y[val_idx], val_pred, class_names)})
        all_results[name] = per_seed

    args.output.mkdir(parents=True)
    report = {
        "artifact": "GNN0 DKG classical tabular baseline comparison",
        "status": "development_proxy_only",
        "dataset": args.dataset.relative_to(ROOT).as_posix() if args.dataset.is_relative_to(ROOT) else str(args.dataset),
        "history_sha256": source_report["history_sha256"],
        "source_split_preserved": True,
        "rows": {"train": int(len(train_idx)), "validation": int(len(val_idx)), "classes": len(class_names),
                 "train_groups": len(groups)},
        "feature_policy": "train-only spec path vocabulary + spec shape counts + cutoff-safe telemetry values and observed masks; excludes kind/source_type, UID, names, labels and outcomes",
        "feature_count": int(x.shape[1]),
        "class_names": class_names,
        "models": all_results,
        "interpretation_policy": "Choose only from grouped Train OOF. Validation is reported for confirmation and remains model-selection data if inspected. This is an adapter comparison, not the canonical GNN0 checkpoint.",
        "test_materialized": False,
        "source_manifest_sha256": source_report["source_manifests_sha256"],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    rankings = []
    for name, rows_by_seed in all_results.items():
        oof = [r["train_group_oof"] for r in rows_by_seed]
        val = [r["validation_train_only"] for r in rows_by_seed]
        rankings.append({"model": name,
                         "mean_oof_accuracy": float(np.mean([r["accuracy"] for r in oof])),
                         "mean_oof_macro_f1": float(np.mean([r["macro_f1"] for r in oof])),
                         "mean_validation_accuracy": float(np.mean([r["accuracy"] for r in val])),
                         "mean_validation_macro_f1": float(np.mean([r["macro_f1"] for r in val])),
                         "mean_validation_balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in val]))})
    rankings.sort(key=lambda r: (r["mean_oof_macro_f1"], r["mean_oof_accuracy"]), reverse=True)
    (args.output / "ranking.json").write_text(json.dumps(rankings, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "feature_count": x.shape[1], "ranking": rankings}, indent=2))


if __name__ == "__main__":
    main()
