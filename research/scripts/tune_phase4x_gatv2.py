"""Controlled GATv2 model rounds: family Group DRO, hierarchical kind and ASHA."""

import argparse
import csv
import json
import math
from dataclasses import replace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from evaluate_cohort_26r import sha, splits
from evaluate_cohort_gatv2 import DEFAULT, SEEDS, batch_frames, fit_predict, read_26r, save, scale_parameters
from initialize_cohort_26r import RUN, row_key
from logrca.training.cohort_gatv2 import GATv2SnapshotHead
from try_phase4x_features import BASE, MODES, acceptance, baseline_predictions

TAXONOMY = (
    {"Pod", "Container", "CronJob", "Job", "Deployment", "DaemonSet", "StatefulSet", "HorizontalPodAutoscaler", "Task", "Application"},
    {"KubernetesService", "Gateway", "Ingress", "NetworkPolicy", "Route"},
    {"ConfigMap", "Secret", "Role", "RoleBinding", "ServiceAccount", "Namespace", "Certificate"},
    {"PersistentVolume", "PersistentVolumeClaim", "StorageClass", "Volume"},
)
CANDIDATES = (DEFAULT, replace(DEFAULT, hidden=24), replace(DEFAULT, layers=2, pooling="last"))


def fit_modified(train, evaluate, labels, groups, classes, seed, mode, change, *, model_only=False):
    torch.manual_seed(seed)
    scale = scale_parameters(train)
    train, evaluate = batch_frames(train, scale, mode), batch_frames(evaluate, scale, mode)
    y = torch.as_tensor(labels)
    hierarchical = change == "hierarchy"
    width = len(classes) if hierarchical else 1
    model = GATv2SnapshotHead(train[0].node_features.shape[1],
                              width + len(TAXONOMY) if hierarchical else width, DEFAULT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005)
    if hierarchical:
        coarse = torch.tensor([next(i for i, group in enumerate(TAXONOMY) if c in group) for c in classes])
    else:
        members = [np.flatnonzero(groups == group) for group in sorted(set(groups))]
        weights = torch.full((len(members),), 1. / len(members))
    for _ in range(12):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train, remove_edges=mode == "edge_free", allow_isolated_batch=True)
        if hierarchical:
            loss = (nn.functional.cross_entropy(logits[:, :width], y.long()) +
                    nn.functional.cross_entropy(logits[:, width:], coarse[y])) / 2
        else:
            loss_rows = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], y.float(), reduction="none")
            losses = torch.stack([loss_rows[idx].mean() for idx in members])
            weights = torch.softmax(weights.clamp_min(1e-12).log() + 0.1 * losses.detach(), dim=0)
            loss = (weights * losses).sum()
        loss.backward()
        optimizer.step()
    model.eval()
    if model_only:
        return model
    with torch.inference_mode():
        logits = model(evaluate, remove_edges=mode == "edge_free", allow_isolated_batch=True)
        if not hierarchical:
            return logits[:, 0].numpy()
        fine, parent = logits[:, :width], logits[:, width:].log_softmax(1)
        fine[:, sorted(set(range(width)) - set(labels))] = -torch.inf
        for k in range(len(TAXONOMY)):
            scope = torch.where(coarse == k)[0]
            scope = torch.tensor([i for i in scope.tolist() if i in set(labels)], dtype=torch.long)
            if len(scope):
                fine[:, scope] = fine[:, scope].log_softmax(1) + parent[:, k, None]
        return fine.numpy()


def select_asha(histories, truth, inner, task, width):
    """Three-trial asynchronous-rung rule on a deterministic serial executor.

    Each arrival compares to completed rung peers. Refit at the higher epoch
    resource deterministically from the same seed and initial state.
    """
    trace = []
    rung_scores = {4: [], 12: []}
    finalists = []
    for trial, cfg in enumerate(CANDIDATES):
        for epochs in (4, 12):
            y, out = [], []
            for fit, valid in inner:
                scores = np.mean([fit_predict([histories[i] for i in fit], truth[fit],
                                               [histories[i] for i in valid], task, width, seed,
                                               "graph", epochs=epochs, config=cfg) for seed in SEEDS], axis=0)
                out.extend(scores.argmax(1) if task == "kind" else scores[:, 0])
                y.extend(truth[valid])
            value = float(np.mean(np.array(y) == out)) if task == "kind" else float(roc_auc_score(y, out))
            peers = rung_scores[epochs]
            rank = 1 + sum(v > value for v in peers)
            peers.append(value)
            promote = rank <= math.ceil(len(peers)/2)
            trace.append({"trial": trial, "epochs": epochs, "score": value, "promoted": promote if epochs == 4 else None})
            if epochs == 4 and not promote:
                break
            if epochs == 12:
                finalists.append((value, trial))
    _, best = max(finalists, key=lambda pair: (pair[0], -pair[1]))
    return CANDIDATES[best], {"chosen_trial": best, "rungs": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("change", choices=("dro", "hierarchy", "asha"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = RUN / "phase4x" / args.change
    if out.exists():
        raise FileExistsError(out)
    histories, classes, kind, fault, families, keys, rows = read_26r()
    baseline = baseline_predictions(rows, classes, BASE)
    tasks = (("fault", fault, 1),) if args.change == "dro" else (
        (("kind", kind, len(classes)),) if args.change == "hierarchy" else
        (("kind", kind, len(classes)), ("fault", fault, 1)))
    predictions = {task: {mode: np.empty(len(rows)) for mode in MODES} for task, _, _ in tasks}
    trace = []
    for fit, test, inner in splits(families, keys):
        train = [histories[i] for i in fit]
        held = [histories[i] for i in test]
        for task, y, width in tasks:
            if args.change == "asha":
                config, evidence = select_asha(histories, y, inner, task, width)
                trace.append({"held_family": str(families[test[0]]), "task": task, **evidence})
            for mode in MODES:
                if args.change == "asha":
                    scores = np.mean([fit_predict(train, y[fit], held, task, width, seed, mode, config=config)
                                      for seed in SEEDS], axis=0)
                    pred = scores.argmax(1) if task == "kind" else scores[:, 0]
                else:
                    scores = np.mean([fit_modified(train, held, y[fit], families[fit], classes, seed, mode, args.change)
                                      for seed in SEEDS], axis=0)
                    pred = scores.argmax(1) if task == "kind" else scores
                predictions[task][mode][test] = pred
        print(args.change, families[test[0]], flush=True)
    result = {task: acceptance(y, baseline[task], predictions[task], families, task)
              for task, y, _ in tasks}
    out.mkdir(parents=True)
    with (out / "oof.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        columns = [(task, mode) for task, _, _ in tasks for mode in MODES]
        writer.writerow(["split", "group_id", "target_entity_id", "prediction_time", "family",
                         *(f"{mode}_{'kind' if task == 'kind' else 'fault_logit'}" for task, mode in columns)])
        for i, row in enumerate(rows):
            writer.writerow([*row_key(row), families[i], *(classes[int(predictions[task][mode][i])]
                            if task == "kind" else predictions[task][mode][i] for task, mode in columns)])
    save(out / "metrics.json", {"graph_provenance": "tier-derived-from-verified-file", "change": args.change,
         "metrics": result, "seeds": SEEDS, "oof_sha256": sha((out/"oof.csv").read_bytes()),
         "candidate_configs": [vars(cfg) for cfg in CANDIDATES] if args.change == "asha" else [],
         "search_trace": trace})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
