"""Stress-test GNN0 on folds grouped by normalized split-independent group_id."""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold

from compare_gnn0_dkg_neighbor_context import extract_context
from train_gnn0_dkg_structural_adapter import load_shapes
from train_gnn0_dkg_telemetry_adapter import row_features

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
OUT = DATASET / "runs/gnn0-normalized-key-cv-v1"
SEEDS = (1305, 1306, 1307)
FOLDS = 5


def norm_group(group):
    return re.sub(r"-(train|validation)-", "-", group, count=1)


def make_features(rows, contexts, fit_idx, shuffle_seed=None):
    struct_vocab = sorted({p for i in fit_idx for p in rows[i]["structural_paths"]})
    neighbor_vocab = sorted({k for i in fit_idx for w in contexts[i] for k in w})
    neigh = np.zeros((len(rows), 2 * len(neighbor_vocab)), dtype=np.float32)
    for i, windows in enumerate(contexts):
        values = np.asarray([[w.get(k, 0) for k in neighbor_vocab] for w in windows], dtype=np.float32)
        if neighbor_vocab:
            neigh[i, :len(neighbor_vocab)] = values.mean(axis=0)
            neigh[i, len(neighbor_vocab):] = values.max(axis=0)
    if shuffle_seed is not None and neighbor_vocab:
        by_key = defaultdict(list)
        for i, row in enumerate(rows):
            by_key[norm_group(row["group_id"])].append(i)
        for key, ids in sorted(by_key.items()):
            order = ids.copy()
            random.Random(f"{shuffle_seed}:{key}").shuffle(order)
            neigh[ids] = neigh[order]
    base = []
    for row in rows:
        paths = set(row["structural_paths"])
        base.append([float(p in paths) for p in struct_vocab]
                    + [row["structural_observed_windows"] / 3.0, *row["structural_counts"]]
                    + row_features(row))
    base = np.asarray(base, dtype=np.float32)
    return {"base": base, "base_plus_neighbor": np.concatenate((base, neigh), axis=1)}, struct_vocab, neighbor_vocab


def metrics(y, pred, class_count):
    return {"rows": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1_all_classes": float(f1_score(y, pred, labels=np.arange(class_count), average="macro", zero_division=0))}


def main():
    if OUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUT}")
    rows, source_report = load_shapes(DATASET)
    contexts = extract_context(rows, source_report)
    classes = sorted(source_report["classes"])
    cls_index = {c: i for i, c in enumerate(classes)}
    y = np.asarray([cls_index[r["target_entity_class"]] for r in rows], dtype=np.int64)
    groups = np.asarray([norm_group(r["group_id"]) for r in rows])
    cv = GroupKFold(n_splits=FOLDS)
    fold_specs = list(cv.split(np.zeros((len(rows), 1)), y, groups))
    modes = ("base", "base_plus_neighbor", "base_plus_neighbor_shuffled_within_key")
    results = {mode: [] for mode in modes}
    fold_info = []
    for fold, (fit_idx, held_idx) in enumerate(fold_specs):
        group_fit, group_held = set(groups[fit_idx]), set(groups[held_idx])
        if group_fit & group_held:
            raise ValueError("Normalized group key crosses a CV fold")
        base_enriched, struct_vocab, neighbor_vocab = make_features(rows, contexts, fit_idx)
        shuffled_features, _, _ = make_features(rows, contexts, fit_idx, shuffle_seed=9200 + fold)
        fold_info.append({"fold": fold, "train_rows": len(fit_idx), "heldout_rows": len(held_idx),
                          "train_keys": len(group_fit), "heldout_keys": len(group_held),
                          "heldout_classes": sorted({classes[int(i)] for i in np.unique(y[held_idx])}),
                          "classes_absent_from_fit": sorted(set(classes[int(i)] for i in np.unique(y[held_idx]))
                                                             - set(classes[int(i)] for i in np.unique(y[fit_idx]))),
                          "train_only_structural_vocabulary": len(struct_vocab),
                          "train_only_neighbor_vocabulary": neighbor_vocab})
        candidates = {"base": base_enriched["base"],
                      "base_plus_neighbor": base_enriched["base_plus_neighbor"],
                      "base_plus_neighbor_shuffled_within_key": shuffled_features["base_plus_neighbor"]}
        for mode in modes:
            runs = []
            for seed in SEEDS:
                model = RandomForestClassifier(n_estimators=160, min_samples_leaf=2, max_features="sqrt",
                                               class_weight="balanced_subsample", random_state=seed * 10 + fold,
                                               n_jobs=1)
                model.fit(candidates[mode][fit_idx], y[fit_idx])
                pred = model.predict(candidates[mode][held_idx])
                runs.append({"seed": seed, **metrics(y[held_idx], pred, len(classes))})
            results[mode].append({"fold": fold, "seed_metrics": runs})
    summary = {}
    for mode, folds in results.items():
        metrics_list = [seed for fold in folds for seed in fold["seed_metrics"]]
        summary[mode] = {key: float(np.mean([m[key] for m in metrics_list]))
                         for key in ("accuracy", "balanced_accuracy", "macro_f1_all_classes")}
    report = {"artifact": "GNN0 normalized group-key 5-fold CV diagnostic",
              "status": "development_proxy_only_diagnostic_not_locked_test",
              "history_sha256": source_report["history_sha256"], "rows": len(rows),
              "classes": len(classes), "normalized_keys": int(len(set(groups))),
              "split_policy": "Ignore nominal Train/Validation token; group all rows sharing normalized group_id, then five-fold GroupKFold across the pooled 1,400-row cohort.",
              "feature_policy": "Structural and neighbor vocabularies are rebuilt from each fold's fit rows only. Neighbor types come from source snapshot `kind`; target kind excluded.",
              "folds": fold_info, "models": results, "mean_over_fold_seed_scores": summary,
              "warning": "This is an exploratory reanalysis of a previously inspected cohort with proxy labels; it is not an untouched Test and normalized group_id semantics still need owner confirmation.",
              "test_materialized": False}
    OUT.mkdir(parents=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT / "report.json"), "rows": len(rows),
                      "normalized_keys": int(len(set(groups))), "summary": summary,
                      "classes_absent_from_any_fit": [f["classes_absent_from_fit"] for f in fold_info]}, indent=2))


if __name__ == "__main__":
    main()
