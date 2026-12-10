"""Audit GNN0 neighbor-context coverage, shortcuts and paired group uncertainty."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.ensemble import RandomForestClassifier

from compare_gnn0_dkg_classical_models import build_features, fit_model, model_factories
from compare_gnn0_dkg_neighbor_context import extract_context
from train_gnn0_dkg_structural_adapter import FOLDS, SEEDS, load_shapes

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
OUT = DATASET / "runs/gnn0-neighbor-context-audit-v1"
BOOTSTRAPS = 5000


def all_class_metrics(y, pred, class_count):
    labels = np.arange(class_count)
    per = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return {"rows": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
            "macro_f1_all_classes": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "class_support": per[3].astype(int).tolist(),
            "per_class_f1": per[2].astype(float).tolist()}


def paired_group_bootstrap(y, base_preds, augmented_preds, groups, class_count, reps=BOOTSTRAPS, seed=1501):
    group_rows = {}
    for idx, group in enumerate(groups):
        group_rows.setdefault(group, []).append(idx)
    keys = sorted(group_rows)
    rng = np.random.default_rng(seed)
    deltas_acc, deltas_f1 = [], []
    for _ in range(reps):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([np.asarray(group_rows[k], dtype=np.int64) for k in sampled])
        acc_deltas, f1_deltas = [], []
        for bp, ap in zip(base_preds, augmented_preds, strict=True):
            acc_deltas.append(float(accuracy_score(y[idx], ap[idx]) - accuracy_score(y[idx], bp[idx])))
            f1_deltas.append(float(f1_score(y[idx], ap[idx], labels=np.arange(class_count), average="macro", zero_division=0)
                                   - f1_score(y[idx], bp[idx], labels=np.arange(class_count), average="macro", zero_division=0)))
        deltas_acc.append(float(np.mean(acc_deltas)))
        deltas_f1.append(float(np.mean(f1_deltas)))
    return {"validation_groups": len(keys), "replicates": reps, "seed": seed,
            "delta_accuracy_percentile_95_ci": np.quantile(deltas_acc, [0.025, 0.975]).tolist(),
            "delta_macro_f1_percentile_95_ci": np.quantile(deltas_f1, [0.025, 0.975]).tolist(),
            "unit": "paired group bootstrap; each replicate compares base and augmented predictions on the same sampled groups"}


def main():
    if OUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUT}")
    rows, source_report = load_shapes(DATASET)
    base_x, base_names = build_features(rows)
    contexts = extract_context(rows, source_report)
    train_idx = np.asarray([i for i, r in enumerate(rows) if r["split"] == "train"], dtype=np.int64)
    val_idx = np.asarray([i for i, r in enumerate(rows) if r["split"] == "validation"], dtype=np.int64)
    train_vocab = sorted({k for i, r in enumerate(rows) if r["split"] == "train"
                          for window in contexts[i] for k in window})
    neighbors = np.zeros((len(rows), len(train_vocab) * 2), dtype=np.float32)
    for i, windows in enumerate(contexts):
        values = np.asarray([[window.get(k, 0) for k in train_vocab] for window in windows], dtype=np.float32)
        if len(train_vocab):
            neighbors[i, :len(train_vocab)] = values.mean(axis=0)
            neighbors[i, len(train_vocab):] = values.max(axis=0)
    has_neighbor = (neighbors.sum(axis=1) > 0).astype(np.float32).reshape(-1, 1)
    enriched_x = np.concatenate((base_x, neighbors), axis=1)
    class_names = sorted(source_report["classes"])
    class_index = {c: i for i, c in enumerate(class_names)}
    y = np.asarray([class_index[r["target_entity_class"]] for r in rows], dtype=np.int64)
    groups = sorted({rows[i]["group_id"] for i in train_idx})
    validation_coverage = has_neighbor[val_idx, 0].astype(bool)
    predictions = {name: [] for name in ("base", "enriched", "has_neighbor_only")}
    oof = {name: [] for name in predictions}
    per_seed = []
    for seed in SEEDS:
        shuffled = groups.copy()
        random.Random(seed).shuffle(shuffled)
        fold_by_group = {g: i % FOLDS for i, g in enumerate(shuffled)}
        seed_oof = {name: np.full(len(rows), -1, dtype=np.int64) for name in predictions}
        for fold in range(FOLDS):
            held_groups = {g for g in groups if fold_by_group[g] == fold}
            held = np.asarray([i for i in train_idx if rows[i]["group_id"] in held_groups], dtype=np.int64)
            fit_idx = np.asarray([i for i in train_idx if rows[i]["group_id"] not in held_groups], dtype=np.int64)
            for name, x in (("base", base_x), ("enriched", enriched_x)):
                model = fit_model(model_factories(seed * 10 + fold)["random_forest_balanced"](), x, y, fit_idx)
                seed_oof[name][held] = model.predict(x[held])
            flag_model = RandomForestClassifier(n_estimators=160, min_samples_leaf=2, max_features=None,
                                                class_weight="balanced_subsample", random_state=seed * 10 + fold, n_jobs=1)
            flag_model.fit(has_neighbor[fit_idx], y[fit_idx])
            seed_oof["has_neighbor_only"][held] = flag_model.predict(has_neighbor[held])
        for name, x in (("base", base_x), ("enriched", enriched_x)):
            model = fit_model(model_factories(seed * 10 + 9)["random_forest_balanced"](), x, y, train_idx)
            predictions[name].append(model.predict(x[val_idx]))
            oof[name].append(seed_oof[name][train_idx].copy())
        flag_model = RandomForestClassifier(n_estimators=160, min_samples_leaf=2, max_features=None,
                                            class_weight="balanced_subsample", random_state=seed * 10 + 9, n_jobs=1)
        flag_model.fit(has_neighbor[train_idx], y[train_idx])
        predictions["has_neighbor_only"].append(flag_model.predict(has_neighbor[val_idx]))
        oof["has_neighbor_only"].append(seed_oof["has_neighbor_only"][train_idx].copy())
        per_seed.append({"seed": seed,
                         "oof": {name: all_class_metrics(y[train_idx], seed_oof[name][train_idx], len(class_names))
                                 for name in predictions},
                         "validation": {name: all_class_metrics(y[val_idx], predictions[name][-1], len(class_names))
                                        for name in predictions}})
    val_y = y[val_idx]
    subset_metrics = {}
    for name, preds in predictions.items():
        subset_metrics[name] = {}
        for subset, mask in (("all", np.ones(len(val_idx), dtype=bool)),
                             ("has_neighbor", validation_coverage), ("no_neighbor", ~validation_coverage)):
            if mask.any():
                subset_metrics[name][subset] = {
                    "rows": int(mask.sum()), "accuracy_mean_seed": float(np.mean([accuracy_score(val_y[mask], p[mask]) for p in preds])),
                    "macro_f1_all_26_classes_mean_seed": float(np.mean([f1_score(val_y[mask], p[mask], labels=np.arange(len(class_names)), average="macro", zero_division=0) for p in preds])),
                    "class_support": np.bincount(val_y[mask], minlength=len(class_names)).tolist(),
                }
    scenario_counts = Counter()
    for i in val_idx:
        row = rows[i]
        bundle = (ROOT / "results" / row["source_bundle"])
        trace = json.loads((bundle / row["source_file"]).read_bytes())
        scenario = str(trace.get("scenario_id", "unknown"))
        scenario_counts[f"{scenario}|neighbor={bool(has_neighbor[i,0])}"] += 1
    paired = paired_group_bootstrap(val_y, predictions["base"], predictions["enriched"],
                                    [rows[i]["group_id"] for i in val_idx], len(class_names))
    report = {"artifact": "GNN0 neighbor-context leakage and coverage audit",
              "status": "development_proxy_only", "history_sha256": source_report["history_sha256"],
              "base_feature_count": len(base_names), "neighbor_vocabulary": train_vocab,
              "neighbor_feature_count": int(neighbors.shape[1]),
              "neighbor_value_provenance": "Neighbor classes are source JSON object's observed `kind` fields; target object's kind is excluded. This assumes those neighbor kind values are available in the normalized UI input/resolver.",
              "cutoff_policy": "Each edge is read only from the raw snapshot referenced by that history window at its recorded prediction cutoff; no later snapshot is consulted.",
              "coverage": {"train_rows_with_neighbor": int(has_neighbor[train_idx].sum()), "train_total": int(len(train_idx)),
                           "validation_rows_with_neighbor": int(has_neighbor[val_idx].sum()), "validation_total": int(len(val_idx)),
                           "validation_scenario_by_neighbor_status": dict(scenario_counts)},
              "seed_results": per_seed, "validation_subset_metrics": subset_metrics,
              "paired_group_bootstrap_delta_enriched_minus_base": paired,
              "limitations": ["Validation has been repeatedly inspected; all labels are source class proxies and no locked Test exists.",
                              "Group IDs are not yet documented as system/template independent; this audit does not establish system-held-out generalization.",
                              "The neighbor signal remains exploratory until tested with resolver-produced neighbor kinds and on unseen systems/templates."],
              "test_materialized": False}
    OUT.mkdir(parents=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (OUT / "validation-predictions.csv").open("w", newline="", encoding="utf-8") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["group_id", "target_entity_class", "has_neighbor", "seed", "base_prediction", "enriched_prediction"])
        for row_index, i in enumerate(val_idx):
            for seed_index, seed in enumerate(SEEDS):
                writer.writerow([rows[i]["group_id"], rows[i]["target_entity_class"], int(has_neighbor[i, 0]), seed,
                                 class_names[int(predictions["base"][seed_index][row_index])],
                                 class_names[int(predictions["enriched"][seed_index][row_index])]])
    print(json.dumps({"output": str(OUT / "report.json"), "coverage": report["coverage"],
                      "subsets": {name: {subset: {k: v for k, v in vals.items() if k != "class_support"}
                                           for subset, vals in groups.items()}
                                  for name, groups in subset_metrics.items()},
                      "paired_ci": paired}, indent=2))


if __name__ == "__main__":
    main()
