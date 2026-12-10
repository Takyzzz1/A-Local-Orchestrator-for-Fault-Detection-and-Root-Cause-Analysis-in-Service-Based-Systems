"""COHORT-26R development-only evaluation with frozen family folds."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from torch import nn

from audit_gnn0_normalized_group_key_cv import norm_group
from build_cohort_26r_review import read_csv
from initialize_cohort_26r import COHORT, ROOT, RUN, family, row_key
from logrca.training.gnn1_dynamic_entity import DynamicEntityAnomalyModel, EntityFrame
from train_gnn0_dkg_telemetry_adapter import FEATURES, fit_predict, row_features

AMBIGUOUS = {"Application", "Certificate", "Task", "Container", "CronJob", "Job"}
FAR = (0.01, 0.025)
SEED = 1305
EPOCHS = 30


def sha(content):
    return hashlib.sha256(content).hexdigest()


def load_development():
    config = (RUN / "preregistered.json").read_bytes()
    expected = (RUN / "PREREGISTERED_SHA256.txt").read_text().split()[0]
    if sha(config) != expected:
        raise ValueError("Preregistration mismatch")
    protocol = json.loads(config)
    dev = COHORT / "partition/dev"
    files = {}
    for name in ("entity-histories.jsonl", "label-review.csv", "keys.jsonl"):
        files[name] = (dev / name).read_bytes()
        if sha(files[name]) != protocol["partition_sha256"][f"dev/{name}"]:
            raise ValueError(f"Development input mismatch: {name}")
    rows = list(map(json.loads, files["entity-histories.jsonl"].splitlines()))
    ledger = {row_key(row): row for row in read_csv(dev / "label-review.csv")}
    keys = [row_key(row) for row in rows]
    locked = {tuple(json.loads(line)) for line in files["keys.jsonl"].splitlines()}
    if len(set(keys)) != len(keys) or set(keys) != locked or set(keys) != set(ledger):
        raise ValueError("Development key mismatch")
    return expected, protocol, rows, [ledger[key] for key in keys]


def cutoff_row(row):
    windows = []
    for window in row["windows"]:
        if window["cutoff"] > row["prediction_time"]:
            raise ValueError("Window exceeds prediction cutoff")
        windows.append(dict(window, telemetry_by_entity={
            uid: entry for uid, entry in window["telemetry_by_entity"].items()
            if entry["observed_at"] <= entry["available_at"] <= window["cutoff"]
        }))
    return dict(row, windows=windows)


def splits(groups, scenario):
    for train, test in LeaveOneGroupOut().split(groups, groups=groups):
        inner = [(train[fit], train[valid])
                 for fit, valid in GroupKFold(min(3, len(set(groups[train])))).split(train, groups=groups[train])]
        for fit, valid in [(train, test), *inner]:
            if set(groups[fit]) & set(groups[valid]) or set(scenario[fit]) & set(scenario[valid]):
                raise ValueError("Family or normalized key crosses a fold")
        yield train, test, inner


def fit_statistics(x, y, fit, evaluate):
    normal = x[fit[y[fit] == 0]]
    width = normal.shape[1] // 2
    score = np.zeros((len(evaluate), width))
    for col in range(width):
        baseline = normal[normal[:, width + col] > 0, col]
        if len(baseline) == 0:
            continue
        center = np.median(baseline)
        mad = max(0.05, 1.4826 * np.median(np.abs(baseline - center)))
        score[:, col] = np.abs(x[evaluate, col] - center) / mad * x[evaluate, width + col]
    return score.max(axis=1)


def fault_frames(x, indexes):
    targets = torch.arange(len(indexes))
    no_edges = torch.empty((2, 0), dtype=torch.long)
    return [EntityFrame(x[indexes, window], no_edges, targets) for window in range(3)]


def fit_temporal(x, y, fit, predict, seed):
    torch.manual_seed(seed)
    model = DynamicEntityAnomalyModel(x.shape[-1], use_graph=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(EPOCHS):
        model.train()
        for batch in np.array_split(
            fit[torch.randperm(len(fit)).numpy()], max(1, (len(fit) + 255) // 256)
        ):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(fault_frames(x, batch)), y[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(fault_frames(x, predict)).sigmoid().numpy()


def threshold(scores, truth, far):
    normals = np.sort(scores[truth == 0])
    if not len(normals):
        raise ValueError("FAR calibration has no negatives")
    return float(normals[len(normals) - 1 - int(far * len(normals))])


def interval(draws):
    values = np.asarray(draws, dtype=float)
    valid = values[np.isfinite(values)]
    return {"ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
            "valid_draws": len(valid)}


def divide(success, population):
    return float(np.mean(success[population])) if population.any() else float("nan")


def metric_summary(kind, fault, prior, predicted, hybrid, scores, decisions, groups, classes, reps):
    readable = np.array([i for i, name in enumerate(classes) if name not in AMBIGUOUS])
    ambiguous = np.array([i for i, name in enumerate(classes) if name in AMBIGUOUS])
    partitions = [np.flatnonzero(groups == group) for group in sorted(set(groups))]

    def metrics(idx):
        actual, binary = kind[idx], fault[idx]
        read = np.isin(actual, readable)
        hard = np.isin(actual, ambiguous)
        result = {
            "kind_prior_accuracy": np.mean(actual == prior[idx]),
            "resolver_only_accuracy": 0.0,
            "p0_hybrid_accuracy": np.mean(actual == hybrid[idx]),
            "p0_telemetry_macro_f1_readable": f1_score(actual[read], predicted[idx][read],
                                                      labels=readable, average="macro", zero_division=0),
            "p0_hybrid_macro_f1_ambiguous": f1_score(actual[hard], hybrid[idx][hard], labels=ambiguous,
                                                    average="macro", zero_division=0),
            "p0_hybrid_abstention_rate": np.mean(hybrid[idx] == -1),
        }
        for name, score in scores.items():
            result[f"{name}_auc"] = roc_auc_score(binary, score[idx]) if len(set(binary)) == 2 else float("nan")
            for far in FAR:
                detected = decisions[name, far][idx]
                result[f"{name}_far_at_{far}"] = divide(detected, binary == 0)
                result[f"{name}_recall_at_{far}"] = divide(detected, binary == 1)
        return result

    all_rows = np.arange(len(kind))
    point = metrics(all_rows)
    draws = defaultdict(list)
    rng = np.random.default_rng(SEED)
    for _ in range(reps):
        selected = rng.integers(len(partitions), size=len(partitions))
        for name, value in metrics(np.concatenate([partitions[i] for i in selected])).items():
            draws[name].append(value)
    return {name: {"point": float(value) if np.isfinite(value) else None, **interval(draws[name])}
            for name, value in point.items()}


def impact_inventory(rows):
    """Count witness-backed, distinct measurement times across matched histories."""
    samples = defaultdict(lambda: defaultdict(set))
    for row in rows:
        incident = (row["source_bundle"], row["source_file"], row["group_id"])
        for window in row["windows"]:
            phase = window["source_pointer"].split("/")[2]
            if phase not in {"normal", "baseline", "fault", "recovery"}:
                continue
            period = "pre" if phase in {"normal", "baseline"} else "post"
            for uid, entry in window["telemetry_by_entity"].items():
                for feature in entry["feature_values"]:
                    samples[incident, uid, feature][period].add(entry["observed_at"])
    eligible = set()
    for (incident, uid, _), by_period in samples.items():
        if len(by_period["pre"]) >= 3 and len(by_period["post"]) >= 2:
            eligible.add((incident, uid))
    return {"matched_incident_node_channel_series": len(samples),
            "nodes_meeting_distinct_time_minimum": len(eligible),
            "incidents_meeting_distinct_time_minimum": len({incident for incident, _ in eligible})}


def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    prereg_hash, protocol, inputs, reviews = load_development()
    rows = [cutoff_row(row) for row in inputs]
    playbook = read_csv(ROOT / "review/ACTION_PLAYBOOK.csv")
    classes = sorted({name for action in playbook for name in action["applicable_kinds"].split("|")})
    row_count = len(rows)
    groups = np.array([family(row["source_bundle"]) for row in rows])
    scenario = np.array([norm_group(row["group_id"]) for row in rows])
    kind = np.array([classes.index(row["target_entity_class"]) for row in rows])
    if any(row["proposed_label"] not in {"normal", "fault"} for row in reviews):
        raise ValueError("Unknown binary fault label")
    fault = np.array([row["proposed_label"] == "fault" for row in reviews], dtype=int)
    features = np.array([row_features(row) for row in rows], dtype=np.float32)
    width = len(FEATURES)
    values, masks = np.split(features.reshape(row_count, 2, 3, width), 2, axis=1)
    temporal = torch.from_numpy(np.concatenate((values[:, 0], masks[:, 0]), axis=2))
    tabular, kind_t, fault_t = map(torch.from_numpy, (features, kind, fault.astype(np.float32)))
    prior, predicted, hybrid = (np.full(row_count, -1) for _ in range(3))
    scores = {name: np.full(row_count, np.nan) for name in ("statistical_reference", "p0_temporal")}
    decisions = {(name, far): np.zeros(row_count, dtype=bool) for name in scores for far in FAR}
    folds = []
    seeds = protocol["budget"]["seeds"]

    def ensemble(fit, evaluate):
        return np.mean([fit_temporal(temporal, fault_t, fit, evaluate, seed) for seed in seeds], axis=0)

    for train, test, inner in splits(groups, scenario):
        fold = {"family": groups[test[0]], "train_rows": len(train), "test_rows": len(test),
                "inner": [{"train_families": sorted(set(groups[fit])), "validation_families": sorted(set(groups[valid]))}
                          for fit, valid in inner], "thresholds": {}}
        prior[test] = Counter(kind[train]).most_common(1)[0][0]
        logits = np.mean([fit_predict(tabular, kind_t, torch.from_numpy(train), torch.from_numpy(test),
                                      len(classes), seed, epochs=EPOCHS)[1].numpy() for seed in seeds], axis=0)
        present = set(kind[train])
        logits[:, [i for i in range(len(classes)) if i not in present]] = -np.inf
        predicted[test] = logits.argmax(axis=1)
        hybrid[test] = [index if classes[index] not in AMBIGUOUS else -1 for index in predicted[test]]
        for name, estimate in (("statistical_reference", lambda fit, evaluate: fit_statistics(features, fault, fit, evaluate)),
                               ("p0_temporal", ensemble)):
            inner_scores = np.full(row_count, np.nan)
            for fit, valid in inner:
                inner_scores[valid] = estimate(fit, valid)
            if not np.isfinite(inner_scores[train]).all():
                raise ValueError("Incomplete inner OOF predictions")
            scores[name][test] = estimate(train, test)
            fold["thresholds"][name] = {}
            for far in FAR:
                limit = threshold(inner_scores[train], fault[train], far)
                decisions[name, far][test] = scores[name][test] > limit
                fold["thresholds"][name][str(far)] = limit
        folds.append(fold)
    if any(not np.isfinite(value).all() for value in scores.values()) or (predicted < 0).any():
        raise ValueError("Incomplete outer OOF predictions")

    metrics = metric_summary(kind, fault, prior, predicted, hybrid, scores, decisions, groups, classes, 2000)
    report = {
        "preregistered_sha256": prereg_hash,
        "code_sha256": sha(Path(__file__).read_bytes()),
        "scope": "Development only; outer LOFO, three inner GroupKFold folds, seed-ensemble predictions",
        "rows": row_count,
        "families": len(folds),
        "development_classes": sorted({classes[i] for i in kind}),
        "fixed_config": {"epochs": EPOCHS, "seeds": seeds, "gnn0": "existing telemetry MLP adapter",
                         "gnn1": "existing temporal GRU with graph disabled"},
        "resolver": "Abstain: no independent locator provenance established in Phase 1.",
        "metrics": metrics,
        "worst_family_hybrid_accuracy": min(float(np.mean(kind[groups == name] == hybrid[groups == name])) for name in set(groups)),
        "folds": folds,
        "impact_inventory": impact_inventory(rows),
        "unavailable": {
            "GNN2": "Missing hash-matched root trace and source-backed candidate graph. Conditional prior and supervised ranker NOT ESTIMABLE.",
            "GNN-P": "Missing source-backed edges and verified measured impact labels. BFS/diffusion and graph evaluation NOT ESTIMABLE.",
            "GNN3": "Missing independently evidenced root and no correct-root subset. Playbook lookup exists; conditional evaluation NOT ESTIMABLE.",
            "end_to_end": "Missing verified root/action eligibility. NOT ESTIMABLE.",
        },
    }
    out.mkdir(parents=True)
    with (out / "oof.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "group_id", "target_entity_id", "prediction_time", "family", "kind", "fault",
                         "prior", "p0_telemetry", "p0_hybrid", *scores,
                         *(f"{name}_detected_at_{far}" for name, far in decisions)])
        for i, row in enumerate(rows):
            writer.writerow([*row_key(row), groups[i], classes[kind[i]], fault[i], classes[prior[i]],
                             classes[predicted[i]], classes[hybrid[i]] if hybrid[i] >= 0 else "ABSTAIN",
                             *(score[i] for score in scores.values()), *(rule[i] for rule in decisions.values())])
    report["oof_sha256"] = sha((out / "oof.csv").read_bytes())
    (out / "metrics.json").write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="phase2-p0-v0")
    args = parser.parse_args()
    if Path(args.run).name != args.run or not args.run:
        parser.error("Use a single run directory name")
    run(RUN / args.run)
