"""Audit the RF reference inside each registered RCAEval development partition."""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from cryptography.fernet import Fernet
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import prepare_rcaeval_phase1 as phase
import run_rcaeval_nested_dev as pilot

CHANNELS = phase.CHANNELS
BASE = Path("runs/rcaeval-v2")


def repeat_groups(base, key):
    groups = {}
    for manifest in sorted(base.glob("parquet-*/validation.json")):
        for case in json.loads(manifest.read_text())["cases"]:
            system = case["system"]
            ident = case["case_id"]
            parts = ident.split("_")
            fault = case.get("fault_type") or parts[-2]
            group = (system, str(fault).lower(), phase.canonical(system, case["root_service"]))
            folder = manifest.parent / f"dataset={case['dataset']}" / f"system={system}" / f"case_id={ident}"
            metrics = folder / ("data.parquet" if case["dataset"] == "RE1" else "metrics.parquet")
            groups[phase.opaque(key, ident)] = (group, metrics, case["inject_time_unix_s"])
    return groups


def feature_groups(task):
    indices = defaultdict(list)
    start = 0
    blocks = [("z_max", 14), ("z_mean", 14), ("coverage", 1), ("degree", 2)] if task == "GNN1" else [
        ("z", 14), ("anchor_level", 7), ("degree", 2), ("coverage", 1)
    ]
    for name, size in blocks:
        indices[name] = list(range(start, start + size))
        start += size
    for channel, name in enumerate(CHANNELS):
        indices[f"metric_{name}"] = ([channel, channel + 7, channel + 14, channel + 21]
                                     if task == "GNN1" else [channel, channel + 7, channel + 14])
    return indices, start


def leakage_audit(root, seal, case, timing, readonly_meta, verified_raw):
    for folder, feature in (("inputs", "frames"), ("gnn1-inputs", "values")):
        view = pilot.common.read(pilot.common.verified(root, seal, f"{folder}/{case}.json"))
        assert set(view) == {"case", "graph", "nodes"}
        for node in view["nodes"]:
            assert set(node) == {"id", "anchor", feature}
            assert len(node["anchor"]) == len(CHANNELS)
            assert set(node[feature]) == {"15", "30"}
    for row in timing[case]:
        assert int(row["violations"]) == 0
        stop = {"fault": 60, "normal": 0, "anchor": -60}[row["side"]]
        assert not row["last_input_relative_s"] or float(row["last_input_relative_s"]) < stop
    assert len(timing[case]) == 5
    if case not in verified_raw:
        _, path, inject = readonly_meta[case]
        clock = pq.ParquetFile(path).read(columns=["time"]).column("time").to_numpy()
        # Each valid counter derivative requires its predecessor to be strictly earlier.
        early = (clock[1:] >= inject - 180) & (clock[1:] < inject + 60)
        used_counter = early & (clock[1:] > clock[:-1])
        assert not np.any(clock[:-1][used_counter] >= inject + 60)
        verified_raw.add(case)


def design(records, task):
    x = [pilot.diagnostic_features(record, task)[0] for record in records]
    y = [[r[1]] if task == "GNN1" else np.arange(len(a)) == r[1] for r, a in zip(records, x)]
    return np.concatenate(x), np.concatenate(y), np.cumsum([len(a) for a in x])[:-1]


def score(records, predictions, task):
    if task == "GNN1":
        return float(roc_auc_score([r[1] for r in records], predictions))
    hits = []
    for r, scores in zip(records, predictions):
        at_root = scores[r[1]]
        hits.append(0 if np.any(scores > at_root) else 1 / np.sum(scores == at_root))
    return float(np.mean(hits))


def rule_predictions(records, task, channels, aggregation="max"):
    predictions = []
    for record in records:
        frames = record[4]
        z = np.where(np.isfinite(frames), frames, -1.0)[:, :, channels]
        if aggregation == "persistent":
            z = np.min(z, axis=1)
        node = np.max(z.reshape(len(frames), -1), axis=1)
        predictions.append(np.max(node) if task == "GNN1" else node)
    return predictions


def run():
    root = BASE / "phase1-taxonomy"
    pilot.check_resources(root)
    seal = pilot.common.manifest(root)
    key = pilot.common.verified(root, seal, "scorer-key").read_bytes()
    cipher = Fernet(key)
    meta = repeat_groups(BASE, key)
    timing = defaultdict(list)
    for r in pilot.common.rows(pilot.common.verified(root, seal, "CUTOFF_AUDIT.csv")):
        timing[r["case"]].append(r)
    membership = defaultdict(set)
    for r in pilot.common.rows(pilot.common.verified(root, seal, "FOLDS.csv")):
        if r["partition"] == "holdout":
            membership[r["axis"], r["family"]].add(r["case"])
    out = BASE / "rf-leakage-audit"
    out.mkdir(exist_ok=True)
    protocol = {"source_sha256": pilot.common.digest(Path(__file__)), "groups": "system + normalized fault + canonical service",
                "split": "GroupKFold (5) inside each of 14 outer dev partitions", "score": "AUC or expected Hit@1",
                "rule_selection": "Choose channel or all channels, max or persistent, on fit only",
                "seeds": list(pilot.SEEDS), "forest": "24 estimators, max_depth=5",
                "width": 30}
    pilot.common.write_json(out / "AUDIT_SPEC.json", protocol)
    (out / "AUDIT_SPEC.sha256").write_text(pilot.common.digest(out / "AUDIT_SPEC.json") + "\n")
    results = []
    verified_raw = set()
    for (axis, outer), excluded in sorted(membership.items()):
        allowed = set(meta) - excluded
        group_ids = {g: i for i, g in enumerate(sorted({v[0] for v in meta.values()}))}
        for task in ("GNN1", "GNN2"):
            groups, n_features = feature_groups(task)
            for case in sorted(allowed):
                leakage_audit(root, seal, case, timing, meta, verified_raw)
            per_case = {case: pilot.load_case(root, seal, case, allowed, cipher, task) for case in sorted(allowed)}
            cases = [c for c, records in per_case.items() if records]
            repeated = np.asarray([group_ids[meta[c][0]] for c in cases])
            for inner, (train, val) in enumerate(GroupKFold(5).split(cases, groups=repeated)):
                pilot.check_resources(root)
                assert not set(repeated[train]) & set(repeated[val])
                fit = [r for i in train for r in per_case[cases[i]]]
                dev = [r for i in val for r in per_case[cases[i]]]
                x, y, _ = design(fit, task)
                z, _, boundaries = design(dev, task)
                assert x.shape[1] == z.shape[1] == n_features
                rule_config = [(tuple(range(len(CHANNELS))), "max"), (tuple(range(len(CHANNELS))), "persistent")]
                rule_config.extend(((i,), agg) for i in range(len(CHANNELS)) for agg in ("max", "persistent"))
                rule = max(rule_config, key=lambda cfg: score(fit, rule_predictions(fit, task, *cfg), task))
                context = dict(axis=axis, outer=outer, task=task, inner=inner, n_val=len(val),
                               n_val_groups=len(set(repeated[val])), n_train=len(train))
                for label, config in [("rule_all", rule_config[0]), ("rule_selected", rule)]:
                    results.append(dict(context, method=label, seed="", score=score(dev, rule_predictions(dev, task, *config), task),
                                        importance="", rule=str(config)))
                for seed in pilot.SEEDS:
                    for removed in ("none", *groups):
                        keep = np.setdiff1d(np.arange(n_features), groups.get(removed, []))
                        forest = RandomForestClassifier(n_estimators=24, max_depth=5, n_jobs=1, random_state=seed)
                        forest.fit(x[:, keep], y)
                        pred = forest.predict_proba(z[:, keep])[:, 1]
                        if task == "GNN2":
                            pred = np.split(pred, boundaries)
                        raw_importance = forest.feature_importances_
                        importance = {g: float(raw_importance[ix].sum()) for g, ix in groups.items()} if removed == "none" else {}
                        results.append(dict(context, method=f"RF_without_{removed}", seed=seed, score=score(dev, pred, task),
                                            importance=json.dumps(importance), rule=""))
            print(axis, outer, task, len(cases), flush=True)
            with (out / "RESULTS.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=results[0])
                writer.writeheader()
                writer.writerows(results)
    print("case time arrays checked", len(verified_raw))


if __name__ == "__main__":
    run()
