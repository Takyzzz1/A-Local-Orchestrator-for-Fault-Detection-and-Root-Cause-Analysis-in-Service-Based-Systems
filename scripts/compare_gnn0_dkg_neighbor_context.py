"""Ablate cutoff-safe one/two-hop DKG neighbor-kind context for GNN0."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from compare_gnn0_dkg_classical_models import build_features, fit_model, metrics, model_factories
from train_gnn0_dkg_structural_adapter import FOLDS, SEEDS, load_shapes, pointer_get

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
OUT = DATASET / "runs/gnn0-neighbor-context-v1"
RELATIONS = ("owner", "parent", "ready_endpoint")


def frame_graph(objects):
    nodes = {o["uid"]: o for o in objects if isinstance(o, dict) and isinstance(o.get("uid"), str)
             and isinstance(o.get("kind"), str)}
    edges = []
    name_index = defaultdict(list)
    for uid, obj in nodes.items():
        name_index[(obj.get("kind"), obj.get("namespace", ""), obj.get("name"))].append(uid)
    for uid, obj in nodes.items():
        for owner in obj.get("owners", []) or []:
            if isinstance(owner, dict) and owner.get("uid") in nodes:
                edges.append((uid, owner["uid"], "owner"))
        for parent in obj.get("parents", []) or []:
            if not isinstance(parent, dict):
                continue
            ref = parent.get("parentRef") if isinstance(parent.get("parentRef"), dict) else parent
            kind, name = ref.get("kind"), ref.get("name")
            namespace = ref.get("namespace", obj.get("namespace", ""))
            matches = name_index.get((kind, namespace, name), [])
            if len(matches) == 1:
                edges.append((uid, matches[0], "parent"))
        for endpoint in obj.get("ready_endpoints", []) or []:
            if endpoint in nodes:
                edges.append((uid, endpoint, "ready_endpoint"))
    return nodes, edges


def count_target_context(target, nodes, edges):
    if target not in nodes:
        return Counter()
    direct = set()
    features = Counter()
    for source, dest, relation in edges:
        if source == target and dest != target:
            kind = nodes[dest]["kind"]
            features[f"out_{relation}:{kind}"] += 1
            direct.add(dest)
        if dest == target and source != target:
            kind = nodes[source]["kind"]
            features[f"in_{relation}:{kind}"] += 1
            direct.add(source)
    adjacency = defaultdict(set)
    for source, dest, _relation in edges:
        if source != dest:
            adjacency[source].add(dest)
            adjacency[dest].add(source)
    second = set()
    for neighbor in direct:
        second.update(adjacency[neighbor])
    second.discard(target)
    second.difference_update(direct)
    for uid in second:
        features[f"hop2:{nodes[uid]['kind']}"] += 1
    return features


def extract_context(rows, report):
    results_root = (ROOT / "results").resolve()
    bundle_manifests, traces, output = {}, {}, []
    for row in rows:
        bundle_name, filename = row["source_bundle"], row["source_file"]
        bundle = (results_root / bundle_name).resolve()
        if bundle.parent != results_root:
            raise ValueError("Source bundle escaped results directory")
        if bundle_name not in bundle_manifests:
            raw_manifest = (bundle / "manifest.json").read_bytes()
            if hashlib.sha256(raw_manifest).hexdigest() != report["source_manifests_sha256"][bundle_name]:
                raise ValueError("Source bundle manifest checksum changed")
            bundle_manifests[bundle_name] = json.loads(raw_manifest)
        key = (bundle_name, filename)
        if key not in traces:
            path = (bundle / filename).resolve()
            if path.parent != bundle or bundle_manifests[bundle_name]["files"].get(filename) != row["source_sha256"]:
                raise ValueError("Source trace lineage differs from frozen shared dataset")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
                raise ValueError("Source trace checksum changed")
            traces[key] = json.loads(raw)
        trace = traces[key]
        windows = []
        for window in row["windows"]:
            frame = pointer_get(trace, window["source_pointer"])
            nodes, edges = frame_graph(frame.get("objects", []) if isinstance(frame, dict) else [])
            windows.append(count_target_context(row["target_entity_id"], nodes, edges))
        output.append(windows)
    return output


def main():
    if OUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUT}")
    rows, source_report = load_shapes(DATASET)
    base_x, base_names = build_features(rows)
    contexts = extract_context(rows, source_report)
    train_rows = [r for r in rows if r["split"] == "train"]
    vocab = sorted({key for i, r in enumerate(rows) if r["split"] == "train"
                    for window in contexts[i] for key in window})
    context_x = np.zeros((len(rows), len(vocab) * 2), dtype=np.float32)
    feature_names = [f"neighbor_mean:{k}" for k in vocab] + [f"neighbor_max:{k}" for k in vocab]
    coverage = Counter()
    for i, windows in enumerate(contexts):
        matrix = np.asarray([[w.get(k, 0) for k in vocab] for w in windows], dtype=np.float32)
        if matrix.size and matrix.sum() > 0:
            coverage[rows[i]["split"]] += 1
        if vocab:
            context_x[i, :len(vocab)] = matrix.mean(axis=0)
            context_x[i, len(vocab):] = matrix.max(axis=0)
    full_x = np.concatenate((base_x, context_x), axis=1)
    classes = sorted(source_report["classes"])
    class_index = {name: i for i, name in enumerate(classes)}
    y = np.asarray([class_index[r["target_entity_class"]] for r in rows], dtype=np.int64)
    train_idx = np.asarray([i for i, r in enumerate(rows) if r["split"] == "train"], dtype=np.int64)
    val_idx = np.asarray([i for i, r in enumerate(rows) if r["split"] == "validation"], dtype=np.int64)
    groups = sorted({rows[i]["group_id"] for i in train_idx})
    modes = {"base_89_features": base_x, "base_plus_neighbor_context": full_x}
    results = {}
    for mode_name, x in modes.items():
        results[mode_name] = {}
        for model_name in ("random_forest_balanced", "extra_trees_balanced"):
            seed_rows = []
            for seed in SEEDS:
                shuffled = groups.copy()
                random.Random(seed).shuffle(shuffled)
                fold_by_group = {g: i % FOLDS for i, g in enumerate(shuffled)}
                oof = np.full(len(rows), -1, dtype=np.int64)
                for fold in range(FOLDS):
                    held_groups = {g for g in groups if fold_by_group[g] == fold}
                    held = np.asarray([i for i in train_idx if rows[i]["group_id"] in held_groups], dtype=np.int64)
                    fit_idx = np.asarray([i for i in train_idx if rows[i]["group_id"] not in held_groups], dtype=np.int64)
                    model = fit_model(model_factories(seed * 10 + fold)[model_name](), x, y, fit_idx)
                    oof[held] = model.predict(x[held])
                if np.any(oof[train_idx] < 0):
                    raise ValueError("Incomplete group-OOF predictions")
                model = fit_model(model_factories(seed * 10 + 9)[model_name](), x, y, train_idx)
                seed_rows.append({"seed": seed, "train_group_oof": metrics(y[train_idx], oof[train_idx], classes),
                                  "validation_train_only": metrics(y[val_idx], model.predict(x[val_idx]), classes)})
            results[mode_name][model_name] = seed_rows
    summary = {}
    for mode_name, models in results.items():
        summary[mode_name] = {}
        for model_name, seed_rows in models.items():
            summary[mode_name][model_name] = {
                "mean_oof_macro_f1": float(np.mean([r["train_group_oof"]["macro_f1"] for r in seed_rows])),
                "mean_validation_accuracy": float(np.mean([r["validation_train_only"]["accuracy"] for r in seed_rows])),
                "mean_validation_macro_f1": float(np.mean([r["validation_train_only"]["macro_f1"] for r in seed_rows])),
                "mean_validation_balanced_accuracy": float(np.mean([r["validation_train_only"]["balanced_accuracy"] for r in seed_rows])),
            }
    OUT.mkdir(parents=True)
    report = {"artifact": "GNN0 DKG cutoff-safe neighbor-class context ablation",
              "status": "development_proxy_only", "history_sha256": source_report["history_sha256"],
              "rows": {"train": len(train_idx), "validation": len(val_idx), "classes": len(classes)},
              "base_feature_count": len(base_names), "train_neighbor_vocabulary_size": len(vocab),
              "neighbor_vocabulary": vocab, "total_feature_count": int(full_x.shape[1]),
              "histories_with_any_neighbor_context": dict(coverage),
              "feature_policy": "Mean/max one-hop relation-specific and two-hop neighbor class counts from cutoff-aligned raw source snapshots; target node kind is excluded. Relation edges: owners, resolvable parents, ready endpoints. Names/UIDs are used only for exact link resolution and never enter model features.",
              "evaluation_policy": "Same frozen split, 3 seeds, 3-fold group-OOF, fit on Train only for Validation; compare balanced RF and ExtraTrees on base vs enriched features.",
              "metrics": results, "summary": summary,
              "limitations": ["Development proxy labels and previously inspected Validation; no independent Test.",
                              "This is a tabular graph-context ablation, not a message-passing GATv2/R-GCN/HGT model.",
                              "Two-hop topology is limited to the owner/parent/ready-endpoint relations explicitly present and resolvable in raw snapshots."],
              "test_materialized": False}
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT / "report.json"), "base_feature_count": len(base_names),
                      "neighbor_feature_count": len(vocab) * 2,
                      "coverage": dict(coverage), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
