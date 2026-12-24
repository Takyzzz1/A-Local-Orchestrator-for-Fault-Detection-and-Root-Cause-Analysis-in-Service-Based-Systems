"""Evaluate safe spec-value features for GNN0 on the frozen DKG split."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from compare_gnn0_dkg_classical_models import build_features
from train_gnn0_dkg_structural_adapter import FOLDS, SEEDS, load_shapes, pointer_get

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
DEFAULT_OUTPUT = DATASET / "runs/gnn0-spec-value-features-v1"
EXCLUDED_KEYS = {"name", "uid", "namespace", "kind", "apiversion", "labels", "annotations",
                 "ownerreferences", "resourceversion", "managedfields", "creationtimestamp",
                 "deletiontimestamp", "generatename", "status"}
TOKEN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,23}$")
HEX_ID = re.compile(r"^[0-9a-fA-F-]{12,}$")


def source_values(rows, report):
    results_root = (ROOT / "results").resolve()
    manifests, traces, outputs = {}, {}, []
    for row in rows:
        bundle_name = row["source_bundle"]
        bundle = (results_root / bundle_name).resolve()
        if bundle.parent != results_root:
            raise ValueError("Source bundle escaped results directory")
        if bundle_name not in manifests:
            raw = (bundle / "manifest.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != report["source_manifests_sha256"][bundle_name]:
                raise ValueError(f"Source manifest hash mismatch: {bundle_name}")
            manifests[bundle_name] = json.loads(raw)
        key = (bundle_name, row["source_file"])
        if key not in traces:
            path = (bundle / row["source_file"]).resolve()
            if path.parent != bundle or manifests[bundle_name]["files"].get(row["source_file"]) != row["source_sha256"]:
                raise ValueError("Source file lineage mismatch")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
                raise ValueError("Source file checksum mismatch")
            traces[key] = json.loads(raw)
        trace = traces[key]
        numeric, booleans, categories = defaultdict(list), defaultdict(list), defaultdict(list)

        def walk(value, path, depth=0):
            if depth > 10:
                return
            if isinstance(value, dict):
                for name, child in value.items():
                    if not isinstance(name, str) or name.lower() in EXCLUDED_KEYS:
                        continue
                    walk(child, f"{path}.{name}" if path else name, depth + 1)
            elif isinstance(value, list):
                for child in value:
                    walk(child, path + "[]", depth + 1)
            elif isinstance(value, bool):
                booleans[path].append(float(value))
            elif isinstance(value, (int, float)) and math.isfinite(float(value)):
                numeric[path].append(float(value))
            elif isinstance(value, str):
                text = value.strip()
                if (TOKEN.fullmatch(text) and not HEX_ID.fullmatch(text)
                        and "/" not in text and "://" not in text):
                    categories[path].append(text.lower())

        observed_windows = 0
        for window in row["windows"]:
            frame = pointer_get(trace, window["source_pointer"])
            objects = frame.get("objects", []) if isinstance(frame, dict) else []
            matches = [obj for obj in objects if isinstance(obj, dict) and obj.get("uid") == row["target_entity_id"]]
            if len(matches) > 1:
                raise ValueError("Duplicate exact target UID in source frame")
            if matches and isinstance(matches[0].get("spec"), dict):
                observed_windows += 1
                walk(matches[0]["spec"], "spec")
        outputs.append({"numeric": {k: v for k, v in numeric.items()},
                        "boolean": {k: v for k, v in booleans.items()},
                        "category": {k: v for k, v in categories.items()},
                        "observed_windows": observed_windows})
    return outputs


def make_feature_matrix(rows, extracted):
    train = [i for i, row in enumerate(rows) if row["split"] == "train"]
    numeric_paths = sorted({p for i in train for p in extracted[i]["numeric"]})
    boolean_paths = sorted({p for i in train for p in extracted[i]["boolean"]})
    category_values = defaultdict(Counter)
    category_unique = defaultdict(set)
    for i in train:
        for path, vals in extracted[i]["category"].items():
            for value in set(vals):
                category_values[path][value] += 1
                category_unique[path].add(value)
    category_vocab = sorted((path, value) for path, values in category_values.items()
                            if len(category_unique[path]) <= 10
                            for value, count in values.items() if count >= 3)
    names = []
    for path in numeric_paths:
        names += [f"spec_num_mean:{path}", f"spec_num_std:{path}", f"spec_num_observed:{path}"]
    for path in boolean_paths:
        names += [f"spec_bool_mean:{path}", f"spec_bool_observed:{path}"]
    names += [f"spec_enum:{path}={value}" for path, value in category_vocab]
    matrix = np.zeros((len(rows), len(names)), dtype=np.float32)
    cursor = 0
    for path in numeric_paths:
        for i, features in enumerate(extracted):
            values = features["numeric"].get(path, [])
            if values:
                transformed = [math.copysign(math.log1p(abs(v)), v) for v in values]
                matrix[i, cursor] = float(np.mean(transformed))
                matrix[i, cursor + 1] = float(np.std(transformed))
                matrix[i, cursor + 2] = 1.0
        cursor += 3
    for path in boolean_paths:
        for i, features in enumerate(extracted):
            values = features["boolean"].get(path, [])
            if values:
                matrix[i, cursor] = float(np.mean(values))
                matrix[i, cursor + 1] = 1.0
        cursor += 2
    for path, value in category_vocab:
        for i, features in enumerate(extracted):
            matrix[i, cursor] = float(value in set(features["category"].get(path, [])))
        cursor += 1
    return matrix, names, numeric_paths, boolean_paths, category_vocab


def score(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred))}


def evaluate_model(name, factory, x, y, rows):
    train_idx = np.asarray([i for i, row in enumerate(rows) if row["split"] == "train"])
    val_idx = np.asarray([i for i, row in enumerate(rows) if row["split"] == "validation"])
    groups = sorted({rows[i]["group_id"] for i in train_idx})
    output = {"train_group_oof": [], "validation_train_only": []}
    for seed in SEEDS:
        shuffled = groups.copy()
        random.Random(seed).shuffle(shuffled)
        fold_map = {g: i % FOLDS for i, g in enumerate(shuffled)}
        oof_pred = np.full(len(y), -1, dtype=np.int64)
        for fold in range(FOLDS):
            held_groups = {g for g in groups if fold_map[g] == fold}
            held = np.asarray([i for i in train_idx if rows[i]["group_id"] in held_groups])
            fit_idx = np.asarray([i for i in train_idx if rows[i]["group_id"] not in held_groups])
            if set(rows[i]["group_id"] for i in held) & set(rows[i]["group_id"] for i in fit_idx):
                raise ValueError("Group leakage in Train OOF")
            model = factory(seed * 10 + fold)
            model.fit(x[fit_idx], y[fit_idx])
            oof_pred[held] = model.predict(x[held])
        if np.any(oof_pred[train_idx] < 0):
            raise ValueError("Incomplete Train group-OOF predictions")
        output["train_group_oof"].append({"seed": seed, **score(y[train_idx], oof_pred[train_idx])})
        model = factory(seed * 10 + 9)
        model.fit(x[train_idx], y[train_idx])
        output["validation_train_only"].append({"seed": seed, **score(y[val_idx], model.predict(x[val_idx]))})
    return {"model": name, **output,
            "mean_oof_macro_f1": float(np.mean([r["macro_f1"] for r in output["train_group_oof"]])),
            "mean_validation_accuracy": float(np.mean([r["accuracy"] for r in output["validation_train_only"]])),
            "mean_validation_macro_f1": float(np.mean([r["macro_f1"] for r in output["validation_train_only"]]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Immutable output exists: {args.output}")
    report = json.loads((DATASET / "report.json").read_bytes())
    history_path = DATASET / "entity-histories.jsonl"
    if hashlib.sha256(history_path.read_bytes()).hexdigest() != report["history_sha256"]:
        raise ValueError("Shared DKG history checksum mismatch")
    rows, report = load_shapes(DATASET)
    base_x, base_names = build_features(rows)
    extracted = source_values(rows, report)
    spec_x, spec_names, numeric_paths, boolean_paths, category_vocab = make_feature_matrix(rows, extracted)
    x_full = np.column_stack((base_x, spec_x)).astype(np.float32)
    classes = sorted(report["classes"])
    class_index = {name: i for i, name in enumerate(classes)}
    y = np.asarray([class_index[row["target_entity_class"]] for row in rows], dtype=np.int64)
    models = [
        evaluate_model("random_forest_balanced", lambda seed: RandomForestClassifier(
            n_estimators=160, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample",
            random_state=seed, n_jobs=1), x_full, y, rows),
        evaluate_model("extra_trees_balanced", lambda seed: ExtraTreesClassifier(
            n_estimators=160, min_samples_leaf=2, max_features=0.8, class_weight="balanced",
            random_state=seed, n_jobs=1), x_full, y, rows),
    ]
    models.sort(key=lambda r: (r["mean_oof_macro_f1"], r["mean_validation_macro_f1"]), reverse=True)
    args.output.mkdir(parents=True)
    result = {
        "artifact": "GNN0 DKG enriched safe spec-value feature ablation",
        "status": "development_proxy_only",
        "history_sha256": report["history_sha256"],
        "rows": {"train": sum(r["split"] == "train" for r in rows),
                 "validation": sum(r["split"] == "validation" for r in rows), "classes": len(classes)},
        "feature_policy": "Base 89 structural/telemetry features plus Train-vocabulary spec numeric/boolean/low-cardinality enum values. Excludes kind, names, UID, namespace, labels, annotations, ownerReferences, status, source outcomes and free text.",
        "feature_coverage": {"histories_with_spec": sum(r["observed_windows"] > 0 for r in extracted),
                             "numeric_paths": len(numeric_paths), "boolean_paths": len(boolean_paths),
                             "enum_tokens": len(category_vocab), "base_features": len(base_names),
                             "added_features": len(spec_names), "total_features": int(x_full.shape[1])},
        "models": models,
        "selection_policy": "3-seed group-OOF ranks model candidates; frozen Validation is reported and not used to select feature vocabulary or model family.",
        "limitations": ["This is a tabular feature ablation, not the canonical graph GNN0 checkpoint.",
                        "Validation was inspected in earlier project runs and labels are source-class proxies; independent generalization is not established.",
                        "Category values are low-cardinality source enums; assess system-holdout leakage before release."],
        "test_materialized": False,
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "feature_coverage": result["feature_coverage"],
                      "ranking": [{k: r[k] for k in ("model", "mean_oof_macro_f1", "mean_validation_accuracy", "mean_validation_macro_f1")}
                                  for r in models]}, indent=2))


if __name__ == "__main__":
    main()
