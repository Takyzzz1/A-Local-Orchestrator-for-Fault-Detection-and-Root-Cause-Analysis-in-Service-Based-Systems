"""Evaluate exact-kind resolution plus a learned fallback on missing-kind rows.

The exact-kind route is a source parser, not a learned GNN0 prediction. The
learned Random Forest is used only where the source kind is absent. All model
weights are fitted on Train only; source labels are never fed into the model.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support

from audit_gnn0_dkg_source_type_coverage import ALIASES
from compare_gnn0_dkg_classical_models import build_features
from train_gnn0_dkg_structural_adapter import pointer_get, load_shapes
from train_gnn0_dkg_telemetry_adapter import SEEDS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
DEFAULT_OUTPUT = DEFAULT_DATASET / "runs/gnn0-source-kind-fallback-v3"


def exact_kinds(rows, dataset, dataset_report):
    results_root = (ROOT / "results").resolve()
    manifests, traces, out = {}, {}, []
    for row in rows:
        bundle_name = row["source_bundle"]
        bundle = (results_root / bundle_name).resolve()
        if bundle.parent != results_root:
            raise ValueError("Source bundle escaped results directory")
        if bundle_name not in manifests:
            manifest_blob = (bundle / "manifest.json").read_bytes()
            if hashlib.sha256(manifest_blob).hexdigest() != dataset_report["source_manifests_sha256"][bundle_name]:
                raise ValueError(f"Source manifest hash mismatch: {bundle_name}")
            manifests[bundle_name] = json.loads(manifest_blob)
        key = (bundle_name, row["source_file"])
        if key not in traces:
            source_path = (bundle / row["source_file"]).resolve()
            if source_path.parent != bundle or manifests[bundle_name]["files"].get(row["source_file"]) != row["source_sha256"]:
                raise ValueError("Source record lineage mismatch")
            source_blob = source_path.read_bytes()
            if hashlib.sha256(source_blob).hexdigest() != row["source_sha256"]:
                raise ValueError("Source record checksum mismatch")
            traces[key] = json.loads(source_blob)
        trace = traces[key]
        kinds = []
        for window in row["windows"]:
            frame = pointer_get(trace, window["source_pointer"])
            objects = frame.get("objects", []) if isinstance(frame, dict) else []
            matches = [obj for obj in objects if isinstance(obj, dict) and obj.get("uid") == row["target_entity_id"]]
            if len(matches) > 1:
                raise ValueError("Duplicate exact target UID")
            if matches and isinstance(matches[0].get("kind"), str):
                kinds.append(ALIASES.get(matches[0]["kind"].strip(), matches[0]["kind"].strip()))
        unique = set(kinds)
        if len(unique) > 1:
            raise ValueError(f"Source kind changes over time for UID {row['target_entity_id']}")
        out.append(next(iter(unique)) if unique else None)
    return out


def metrics(y, pred, class_count):
    labels = np.arange(class_count)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=labels, zero_division=0)
    present = support > 0
    return {
        "rows": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy_present_classes": float(np.mean(recall[present])),
        "macro_f1_present_classes": float(f1_score(y, pred, labels=labels[support > 0],
                                                     average="macro", zero_division=0)),
        "macro_f1_all_26_classes": float(f1_score(y, pred, labels=labels,
                                                   average="macro", zero_division=0)),
        "class_support": support.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Immutable output exists: {args.output}")
    rows, source_report = load_shapes(args.dataset)
    source_kinds = exact_kinds(rows, args.dataset, source_report)
    x, feature_names = build_features(rows)
    class_names = sorted(source_report["classes"])
    class_to_id = {name: i for i, name in enumerate(class_names)}
    y = np.asarray([class_to_id[row["target_entity_class"]] for row in rows], dtype=np.int64)
    train = np.asarray([i for i, row in enumerate(rows) if row["split"] == "train"], dtype=np.int64)
    val = np.asarray([i for i, row in enumerate(rows) if row["split"] == "validation"], dtype=np.int64)
    if any(source_kinds[i] is not None and source_kinds[i] != class_names[y[i]] for i in range(len(rows))):
        raise ValueError("Observed source kind conflicts with the stored class label")

    probabilities = []
    fitted_models = []
    for seed in SEEDS:
        model = RandomForestClassifier(n_estimators=160, min_samples_leaf=2, max_features="sqrt",
                                       class_weight="balanced_subsample", random_state=seed * 10 + 9,
                                       n_jobs=1)
        model.fit(x[train], y[train])
        fitted_models.append(model)
        probabilities.append(model.predict_proba(x[val]))
    # Every class exists in Train for this cohort. Align if an sklearn version omits any class.
    avg_prob = np.zeros((len(val), len(class_names)), dtype=np.float64)
    for seed, probs in zip(SEEDS, probabilities):
        # Keep classes in the same deterministic order because target IDs are sorted class_names.
        # RandomForest classes_ is exactly the set of observed integer IDs.
        # This branch is intentionally unnecessary for the fixed 26-class cohort; assert below.
        if probs.shape[1] != len(class_names):
            raise ValueError(f"Seed {seed} model lacks a class column")
        avg_prob += probs / len(SEEDS)
    fallback_pred = avg_prob.argmax(axis=1)
    confidence = avg_prob.max(axis=1)
    known = np.asarray([source_kinds[i] is not None for i in val], dtype=bool)
    resolved_pred = fallback_pred.copy()
    for local_i, global_i in enumerate(val):
        if known[local_i]:
            resolved_pred[local_i] = class_to_id[source_kinds[global_i]]

    missing = ~known
    args.output.mkdir(parents=True)
    joblib.dump({"models": fitted_models, "class_names": class_names, "feature_names": feature_names,
                 "history_sha256": source_report["history_sha256"],
                 "source_kind_aliases": ALIASES,
                 "feature_policy": "Train-vocabulary spec shape + cutoff-safe telemetry values/masks; no kind, source_type, names, UID, labels, or outcomes",
                 "training_policy": "3-seed ensemble fit on the frozen Train split only"},
                args.output / "missing-kind-random-forest-ensemble.joblib", compress=3)
    prediction_path = args.output / "validation-predictions.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["split", "group_id", "entity_id", "true_class",
                                                    "source_kind", "source_kind_used", "fallback_class",
                                                    "fallback_confidence", "final_class", "correct"])
        writer.writeheader()
        for local_i, global_i in enumerate(val):
            writer.writerow({"split": "validation", "group_id": rows[global_i]["group_id"],
                             "entity_id": rows[global_i]["target_entity_id"],
                             "true_class": class_names[y[global_i]], "source_kind": source_kinds[global_i] or "",
                             "source_kind_used": bool(known[local_i]),
                             "fallback_class": class_names[fallback_pred[local_i]],
                             "fallback_confidence": float(confidence[local_i]),
                             "final_class": class_names[resolved_pred[local_i]],
                             "correct": bool(resolved_pred[local_i] == y[global_i])})

    report = {
        "artifact": "GNN0 source-kind resolver with learned missing-type fallback",
        "status": "development_hybrid_proxy_evaluation",
        "dataset": args.dataset.relative_to(ROOT).as_posix(),
        "history_sha256": source_report["history_sha256"],
        "rows": {"train": int(len(train)), "validation": int(len(val)), "classes": len(class_names)},
        "source_kind_route": {"validation_rows_with_exact_kind": int(known.sum()),
                              "validation_coverage": float(known.mean()),
                              "validation_exact_kind_accuracy": 1.0 if known.sum() else None,
                              "note": "Deterministic source type resolution; excluded from learned-model accuracy."},
        "learned_fallback_on_all_validation_rows": metrics(y[val], fallback_pred, len(class_names)),
        "learned_fallback_on_missing_kind_rows": metrics(y[val][missing], fallback_pred[missing], len(class_names)),
        "hybrid_source_kind_plus_fallback": metrics(y[val], resolved_pred, len(class_names)),
        "fallback_confidence_coverage": {
            str(threshold): {"fallback_rows_covered": int(np.sum(missing & (confidence >= threshold))),
                             "fallback_coverage": float(np.mean(confidence[missing] >= threshold)) if missing.any() else 0.0,
                             "accuracy_when_covered": float(np.mean(fallback_pred[missing & (confidence >= threshold)] == y[val][missing & (confidence >= threshold)])) if np.any(missing & (confidence >= threshold)) else None}
            for threshold in (0.0, 0.35, 0.50, 0.65, 0.80)
        },
        "hybrid_abstention_operating_points": {
            str(threshold): {
                "resolved_rows": int(known.sum() + np.sum(missing & (confidence >= threshold))),
                "coverage": float((known.sum() + np.sum(missing & (confidence >= threshold))) / len(val)),
                "accuracy_among_resolved": float(
                    (known.sum() + np.sum((missing & (confidence >= threshold)) & (fallback_pred == y[val]))) /
                    (known.sum() + np.sum(missing & (confidence >= threshold)))
                ) if known.sum() + np.sum(missing & (confidence >= threshold)) else None,
                "abstained_rows": int(np.sum(missing & (confidence < threshold))),
            }
            for threshold in (0.35, 0.50, 0.65, 0.80)
        },
        "feature_policy": "89 source-spec-shape and cutoff-safe telemetry features; no kind/source_type, names, UID, labels, or outcomes",
        "model": "3-seed probability ensemble of balanced Random Forest models; each fit on Train only",
        "limitations": ["This is a hybrid source resolver plus learned fallback, not pure learned GNN0 accuracy.",
                        "The fixed Validation split was inspected in earlier experiments; this result is development evidence, not untouched final evaluation.",
                        "Fallback quality is low on unsupported classes; abstention and more labeled support are required before deployment."],
        "test_materialized": False,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "source_kind": report["source_kind_route"],
                      "fallback_missing_kind": report["learned_fallback_on_missing_kind_rows"],
                      "hybrid": report["hybrid_source_kind_plus_fallback"],
                      "confidence": report["fallback_confidence_coverage"]}, indent=2))


if __name__ == "__main__":
    main()
