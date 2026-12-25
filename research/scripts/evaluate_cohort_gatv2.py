"""Run graph controls on 26R development and overfit on rebuilt 26R2 dev."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from torch import nn

from audit_gnn0_normalized_group_key_cv import norm_group
from evaluate_cohort_26r import cutoff_row, interval, load_development, sha, splits, threshold
from initialize_cohort_26r import ROOT, RUN, family, row_key
from logrca.training.cohort_gatv2 import GATv2Config, GATv2SnapshotHead
from logrca.training.gnn1_dynamic_entity import EntityFrame
from train_gnn0_dkg_telemetry_adapter import FEATURES

SEEDS = (1305, 1306, 1307)
DEFAULT = GATv2Config(hidden=16, heads=2, layers=1, dropout=0.1)
DIAGNOSTIC = GATv2Config(hidden=48, heads=2, layers=2, dropout=0)
FAR = (0.01, 0.025)


def telemetry(entries):
    values = np.array([[entry["feature_values"].get(key, np.nan) for key in FEATURES]
                       for entry in entries.values()], dtype=np.float32)
    mask = np.isfinite(values)
    values = np.log1p(np.where(mask, values, 0))
    return torch.from_numpy(np.concatenate([values, mask], axis=1))


def make_frame(features, ids, edges, targets):
    by_uid = {uid: i for i, uid in enumerate(ids)}
    index = torch.tensor([(by_uid[a], by_uid[b]) for a, b in edges], dtype=torch.long).reshape(-1, 2).T
    return EntityFrame(features, index.contiguous(), torch.tensor([by_uid[uid] for uid in targets]))


def read_26r():
    digest, _, rows, labels = load_development()
    audit_path = RUN / "phase3c/topology_audit.json"
    audit = json.loads(audit_path.read_text())
    edge_path = audit_path.with_name("derived_edges.csv")
    if audit["preregistered_sha256"] != digest or sha(edge_path.read_bytes()) != audit["route_1"]["edge_sha256"]:
        raise ValueError("Derived graph hash mismatch")
    indexed = defaultdict(list)
    with edge_path.open(newline="", encoding="utf-8") as stream:
        for record in csv.DictReader(stream):
            indexed[row_key(record), int(record["window"])].append(record)
    frames = []
    for row in map(cutoff_row, rows):
        history = []
        for i, window in enumerate(row["windows"]):
            entries = window["telemetry_by_entity"]
            relations = indexed[row_key(row), i]
            if any(float(edge["cutoff"]) != window["cutoff"] or edge["trace_sha256_claim"] != row["source_sha256"]
                   for edge in relations):
                raise ValueError("Derived edge cutoff or source mismatch")
            edges = [(edge["source_uid"], edge["target_uid"]) for edge in relations]
            history.append(make_frame(telemetry(entries), entries, edges, [row["target_entity_id"]]))
        frames.append(tuple(history))
    classes = sorted({row["target_entity_class"] for row in rows})
    kind = np.array([classes.index(row["target_entity_class"]) for row in rows])
    fault = np.array([r["proposed_label"] == "fault" for r in labels], dtype=int)
    groups = np.array([family(row["source_bundle"]) for row in rows])
    keys = np.array([norm_group(row["group_id"]) for row in rows])
    return frames, classes, kind, fault, groups, keys, rows


def read_26r2():
    directory = ROOT / "results/gnn012-common-dkg-26r2-v1"
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    protocol_path = RUN / "preregistered-v2.json"
    if sha(protocol_path.read_bytes()) != (RUN / "PREREGISTERED_V2_SHA256.txt").read_text().split()[0]:
        raise ValueError("v2 preregistration mismatch")
    if sha(manifest_path.read_bytes()) != json.loads(protocol_path.read_text())["cohort_manifest_sha256"]:
        raise ValueError("v2 dataset manifest mismatch")
    for name in ("nodes.parquet", "edges.parquet"):
        if sha((directory / "dev" / name).read_bytes()) != manifest["partition_sha256"][f"dev/{name}"]:
            raise ValueError(f"v2 checksum mismatch: {name}")
    nodes = defaultdict(list)
    for row in pq.read_table(directory / "dev/nodes.parquet").to_pylist():
        nodes[row["repository_family"]].append(row)
    edges = defaultdict(list)
    for row in pq.read_table(directory / "dev/edges.parquet").to_pylist():
        edges[row["group_id"]].append((row["source_entity_id"], row["target_entity_id"]))
    classes = sorted(manifest["kind_counts"])
    records = []
    for group in sorted(nodes):
        rows = nodes[group]
        ids = [row["entity_id"] for row in rows]
        x = torch.tensor([row["values"] + row["mask"] for row in rows], dtype=torch.float32)
        records.append((group, (make_frame(x, ids, edges[group], ids),),
                        torch.tensor([classes.index(row["kind"]) for row in rows])))
    return records, classes


def scale_parameters(histories):
    matrix = torch.cat([frame.node_features for sequence in histories for frame in sequence])
    values, masks = matrix.chunk(2, dim=1)
    count = masks.sum(0).clamp_min(1)
    center = (values * masks).sum(0) / count
    std = (((values - center).square() * masks).sum(0) / count).sqrt()
    return center, torch.where(std > 1e-7, std, 1.0)


def batch_frames(histories, scale, control="graph"):
    batches = []
    for i in range(len(histories[0])):
        x, edges, targets, offset = [], [], [], 0
        for history in histories:
            frame = history[i]
            features = frame.node_features
            if scale is not None:
                values, masks = features.chunk(2, dim=1)
                features = torch.cat((((values - scale[0]) / scale[1]) * masks, masks), dim=1)
            edge = frame.edge_index
            if control == "shuffled" and edge.numel():
                # Permute endpoint identities inside the snapshot, preserving its degree sequence.
                generator = torch.Generator().manual_seed(1305 + i)
                edge = torch.randperm(len(features), generator=generator)[edge]
            x.append(features)
            edges.append(edge + offset)
            targets.append(frame.target_rows + offset)
            offset += len(features)
        batches.append(EntityFrame(torch.cat(x), torch.cat(edges, dim=1), torch.cat(targets)))
    return tuple(batches)


def fit_predict(train_frames, labels, test_frames, task, output, seed, control, *, epochs=12,
                normalized=True, config=DEFAULT):
    torch.manual_seed(seed)
    scale = scale_parameters(train_frames) if normalized else None
    train = batch_frames(train_frames, scale, control)
    test = batch_frames(test_frames, scale, control)
    model = GATv2SnapshotHead(train[0].node_features.shape[1], output, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    labels = torch.as_tensor(labels)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(train, remove_edges=control == "edge_free", allow_isolated_batch=True)
        if task == "kind":
            loss = nn.functional.cross_entropy(logits, labels.long())
        else:
            loss = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], labels.float())
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        logits = model(test, remove_edges=control == "edge_free", allow_isolated_batch=True)
        if task == "kind":
            absent = sorted(set(range(output)) - set(labels.tolist()))
            logits[:, absent] = -torch.inf
    return logits.numpy()


def probe(histories, kind, fault, classes, fit, epochs=120):
    selected = [histories[i] for i in fit]
    result = {}
    for norm in (False, True):
        results = {}
        for task, targets, width in (("kind", kind, len(classes)), ("fault", fault, 1)):
            if targets is None:
                continue
            truth = targets[fit]
            result_rows = fit_predict(selected, truth, selected, task, width, 1305, "graph",
                                      epochs=epochs, normalized=norm, config=DIAGNOSTIC)
            results[task] = ({"accuracy": float(np.mean(result_rows.argmax(1) == truth))} if task == "kind"
                             else {"accuracy": float(np.mean((result_rows[:, 0] > 0) == truth)),
                                   "auc": float(roc_auc_score(truth, result_rows[:, 0]))})
        result["normalized" if norm else "raw"] = results
    return result


def a1_folds(groups, keys):
    tests = [[] for _ in range(3)]
    for name in sorted(set(groups)):
        family_rows = np.flatnonzero(groups == name)
        distinct = sorted(set(keys[family_rows]), key=lambda value: sha(("1305:" + value).encode()))
        for i, key in enumerate(distinct):
            tests[i % 3].extend(family_rows[keys[family_rows] == key])
    for values in tests:
        test = np.array(sorted(values))
        train = np.setdiff1d(np.arange(len(groups)), test)
        assert not set(keys[train]) & set(keys[test])
        inner = [(train[fit], train[valid]) for fit, valid in GroupKFold(3).split(train, groups=keys[train])]
        yield train, test, inner


def controls(histories, classes, kind, fault, families, folds):
    modes = ("graph", "edge_free", "shuffled")
    outputs = {mode: np.full((len(kind), 2), np.nan) for mode in modes}
    decisions = {mode: np.zeros((len(kind), 2), dtype=bool) for mode in modes}
    fold_evidence = []
    for j, (fit, test, inner) in enumerate(folds):
        evidence = {"fold": j, "fit_rows": len(fit), "test_rows": len(test), "thresholds": {}}
        for mode in modes:
            def ensemble(a, b, task, target, width):
                return np.mean([fit_predict([histories[i] for i in a], target[a],
                                            [histories[i] for i in b], task, width, seed, mode)
                                for seed in SEEDS], axis=0)
            kind_logits = ensemble(fit, test, "kind", kind, len(classes))
            fault_logits = ensemble(fit, test, "fault", fault, 1)[:, 0]
            outputs[mode][test, 0] = kind_logits.argmax(1)
            outputs[mode][test, 1] = fault_logits
            calibration = np.full(len(kind), np.nan)
            for a, b in inner:
                calibration[b] = ensemble(a, b, "fault", fault, 1)[:, 0]
            if not np.isfinite(calibration[fit]).all():
                raise ValueError("Missing inner OOF")
            limits = [threshold(calibration[fit], fault[fit], far) for far in FAR]
            evidence["thresholds"][mode] = limits
            decisions[mode][test] = fault_logits[:, None] > limits
        fold_evidence.append(evidence)
        print("completed fold", j + 1, flush=True)
    if any(not np.isfinite(out).all() for out in outputs.values()):
        raise ValueError("Missing outer OOF")

    def metrics(idx, mode):
        predictions = outputs[mode][idx]
        truth = fault[idx]
        p = predictions[:, 0]
        return np.array([np.mean(kind[idx] == p), f1_score(kind[idx], p, average="macro",
                         labels=np.arange(len(classes)), zero_division=0),
                         roc_auc_score(truth, predictions[:, 1]) if len(set(truth)) == 2 else np.nan])

    names = ("raw_kind_accuracy", "raw_kind_macro_f1", "fault_auc")
    all_rows = np.arange(len(kind))
    point = {}
    for mode in modes:
        point[mode] = dict(zip(names, metrics(all_rows, mode).tolist()))
        for i, far in enumerate(FAR):
            point[mode][f"far_at_{far}"] = float(np.mean(decisions[mode][fault == 0, i]))
            point[mode][f"recall_at_{far}"] = float(np.mean(decisions[mode][fault == 1, i]))
    groups = [np.flatnonzero(families == name) for name in sorted(set(families))]
    rng = np.random.default_rng(1305)
    draws = defaultdict(list)
    for _ in range(2000):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        graph = metrics(idx, "graph")
        for mode in ("edge_free", "shuffled"):
            draws[mode].append(graph - metrics(idx, mode))
    paired = {mode: {name: interval(np.asarray(draws[mode])[:, i]) for i, name in enumerate(names)}
              for mode in draws}
    return {"metrics": point, "graph_minus_control_paired_family_ci": paired, "folds": fold_evidence}, outputs


def save(path, result):
    path.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("26r-lofo", "26r-a1", "26r2-overfit"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = RUN / "phase3c" / args.mode if args.mode.startswith("26r-") else RUN / "phase3d-overfit"
    if out.exists():
        raise FileExistsError(out)
    if args.mode == "26r2-overfit":
        groups, classes = read_26r2()
        selected = sorted(groups, key=lambda record: sha(("1305:" + record[0]).encode()))[:12]
        histories = [frames for _, frames, _ in selected]
        kind = torch.cat([labels for _, _, labels in selected]).numpy()
        result = {}
        for normalized in (False, True):
            pred = fit_predict(histories, kind, histories, "kind", len(classes), 1305, "graph",
                               epochs=120, normalized=normalized, config=DIAGNOSTIC)
            result["normalized" if normalized else "raw"] = float(np.mean(pred.argmax(1) == kind))
        out.mkdir()
        save(out / "metrics.json", {"graph_provenance": "tier-C", "kind_train_rows": len(kind),
             "repository_families": [group for group, _, _ in selected],
             "edges": sum(history[0].edge_index.shape[1] for history in histories),
             "kind_train_accuracy": result, "fault": "NOT RUN: no fault-aligned processed DKG",
             "scope": "12 fixed hash-selected development repositories, diagnostic train fit only"})
        print(result)
        return
    histories, classes, kind, fault, families, keys, rows = read_26r()
    folds = list(splits(families, keys) if args.mode == "26r-lofo" else a1_folds(families, keys))
    result = {"graph_provenance": "tier-derived-from-verified-file", "development_rows": len(rows),
              "scope": args.mode, "seeds": SEEDS, "asha": "one fixed config; no search", "epochs": 12,
              "config": vars(DEFAULT), "resolver": "validated hybrid unavailable; report raw GATv2 kind only"}
    if args.mode == "26r-lofo":
        result["overfit_first_outer_train_fold"] = probe(histories, kind, fault, classes, folds[0][0])
        print("overfit:", result["overfit_first_outer_train_fold"], flush=True)
    summary, outputs = controls(histories, classes, kind, fault, families, folds)
    result.update(summary)
    out.mkdir()
    with (out / "oof.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "group_id", "target_entity_id", "prediction_time", "family", "kind", "fault",
                         "graph_provenance", *(f"{mode}_{task}" for mode in outputs for task in ("kind", "fault_logit"))])
        for i, row in enumerate(rows):
            writer.writerow([*row_key(row), families[i], row["target_entity_class"], fault[i],
                             result["graph_provenance"], *(value for mode in outputs
                                for value in (classes[int(outputs[mode][i, 0])], outputs[mode][i, 1]))])
    result["oof_sha256"] = sha((out / "oof.csv").read_bytes())
    save(out / "metrics.json", result)
    print(result["metrics"], flush=True)


if __name__ == "__main__":
    main()
