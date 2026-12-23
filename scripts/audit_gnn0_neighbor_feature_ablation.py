"""Isolate GNN0 one-hop/two-hop neighbor features and within-group shuffle control."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from compare_gnn0_dkg_classical_models import build_features, fit_model, model_factories
from compare_gnn0_dkg_neighbor_context import extract_context
from train_gnn0_dkg_structural_adapter import FOLDS, SEEDS, load_shapes

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
OUT = DATASET / "runs/gnn0-neighbor-feature-ablation-v1"


def metrics(y, pred, classes):
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1_all_classes": float(f1_score(y, pred, labels=np.arange(classes), average="macro", zero_division=0))}


def main():
    if OUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUT}")
    rows, source_report = load_shapes(DATASET)
    base_x, base_names = build_features(rows)
    contexts = extract_context(rows, source_report)
    train_idx = np.asarray([i for i, r in enumerate(rows) if r["split"] == "train"], dtype=np.int64)
    val_idx = np.asarray([i for i, r in enumerate(rows) if r["split"] == "validation"], dtype=np.int64)
    vocab = sorted({k for i, r in enumerate(rows) if r["split"] == "train"
                    for window in contexts[i] for k in window})
    nbr = np.zeros((len(rows), len(vocab) * 2), dtype=np.float32)
    for i, windows in enumerate(contexts):
        matrix = np.asarray([[w.get(k, 0) for k in vocab] for w in windows], dtype=np.float32)
        nbr[i, :len(vocab)] = matrix.mean(axis=0)
        nbr[i, len(vocab):] = matrix.max(axis=0)
    flag = (nbr.sum(axis=1) > 0).astype(np.float32).reshape(-1, 1)
    first_indices = [j for j, k in enumerate(vocab) if not k.startswith("hop2:")]
    second_indices = [j for j, k in enumerate(vocab) if k.startswith("hop2:")]
    first = np.concatenate((nbr[:, first_indices], nbr[:, [i + len(vocab) for i in first_indices]]), axis=1)
    second = np.concatenate((nbr[:, second_indices], nbr[:, [i + len(vocab) for i in second_indices]]), axis=1)
    enriched = np.concatenate((base_x, nbr), axis=1)
    first_x = np.concatenate((base_x, first), axis=1)
    second_x = np.concatenate((base_x, second), axis=1)
    flag_x = np.concatenate((base_x, flag), axis=1)
    shuffled_x = np.concatenate((base_x, np.zeros_like(nbr)), axis=1)
    for split in ("train", "validation"):
        split_idx = np.asarray([i for i, r in enumerate(rows) if r["split"] == split], dtype=np.int64)
        by_group = defaultdict(list)
        for i in split_idx:
            by_group[rows[i]["group_id"]].append(i)
        for group, idx in sorted(by_group.items()):
            perm = idx.copy()
            random.Random(f"{split}:{group}:9917").shuffle(perm)
            shuffled_x[idx, len(base_names):] = nbr[perm]
    class_names = sorted(source_report["classes"])
    class_index = {c: i for i, c in enumerate(class_names)}
    y = np.asarray([class_index[r["target_entity_class"]] for r in rows], dtype=np.int64)
    groups = sorted({rows[i]["group_id"] for i in train_idx})
    modes = {"base": base_x, "base_plus_1hop_only": first_x, "base_plus_2hop_only": second_x,
             "base_plus_has_neighbor_flag": flag_x, "base_plus_all_neighbor": enriched,
             "base_plus_neighbor_shuffled_within_group": shuffled_x}
    val_covered = nbr[val_idx].sum(axis=1) > 0
    results = {}
    for mode_name, x in modes.items():
        seed_results = []
        for seed in SEEDS:
            shuffled_groups = groups.copy()
            random.Random(seed).shuffle(shuffled_groups)
            fold_by_group = {g: i % FOLDS for i, g in enumerate(shuffled_groups)}
            oof = np.full(len(rows), -1, dtype=np.int64)
            for fold in range(FOLDS):
                hold_groups = {g for g in groups if fold_by_group[g] == fold}
                held = np.asarray([i for i in train_idx if rows[i]["group_id"] in hold_groups], dtype=np.int64)
                fit_idx = np.asarray([i for i in train_idx if rows[i]["group_id"] not in hold_groups], dtype=np.int64)
                model = fit_model(model_factories(seed * 10 + fold)["random_forest_balanced"](), x, y, fit_idx)
                oof[held] = model.predict(x[held])
            model = fit_model(model_factories(seed * 10 + 9)["random_forest_balanced"](), x, y, train_idx)
            val_pred = model.predict(x[val_idx])
            seed_results.append({"seed": seed,
                                 "train_group_oof": metrics(y[train_idx], oof[train_idx], len(class_names)),
                                 "validation_all": metrics(y[val_idx], val_pred, len(class_names)),
                                 "validation_has_neighbor": metrics(y[val_idx][val_covered], val_pred[val_covered], len(class_names)),
                                 "validation_no_neighbor": metrics(y[val_idx][~val_covered], val_pred[~val_covered], len(class_names))})
        results[mode_name] = seed_results
    summary = {name: {metric: float(np.mean([s["validation_all"][metric] for s in runs]))
                      for metric in ("accuracy", "macro_f1_all_classes")}
               | {subset: {metric: float(np.mean([s[subset][metric] for s in runs]))
                           for metric in ("accuracy", "macro_f1_all_classes")}
                  for subset in ("validation_has_neighbor", "validation_no_neighbor")}
               for name, runs in results.items()}
    report = {"artifact": "GNN0 neighbor feature isolation and within-group shuffle audit",
              "status": "development_proxy_only", "history_sha256": source_report["history_sha256"],
              "base_feature_count": len(base_names), "neighbor_vocabulary": vocab,
              "one_hop_vocabulary": [v for v in vocab if not v.startswith("hop2:")],
              "two_hop_vocabulary": [v for v in vocab if v.startswith("hop2:")],
              "validation_rows_with_context": int(val_covered.sum()), "validation_rows_without_context": int((~val_covered).sum()),
              "shuffling": "Within each group and split, shuffle the complete neighbor feature vector among target rows; keep group-level feature distribution and target labels fixed.",
              "models": results, "summary": summary,
              "limitations": ["Proxy class labels, previously inspected Validation, overlapping normalized group keys, and no locked Test.",
                              "Within-group shuffle preserves group context distribution and is a diagnostic, not a causal estimate.",
                              "Feature vocabulary contains only three relation/class features in this cohort."],
              "test_materialized": False}
    OUT.mkdir(parents=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT / "report.json"), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
