"""Nested two-tool GATv2 P2/P3 diagnostic comparison on 26R development."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from evaluate_cohort_26r import sha, splits
from evaluate_cohort_gatv2 import DEFAULT, SEEDS, batch_frames, fit_predict, read_26r, save, scale_parameters
from initialize_cohort_26r import RUN, row_key
from logrca.training.cohort_gatv2 import GATv2SnapshotHead
from try_phase4x_features import BASE, MODES, acceptance, baseline_predictions


def fit_joint(train, kind, fault, held, n, seed, mode):
    torch.manual_seed(seed)
    scale = scale_parameters(train)
    train = batch_frames(train, scale, mode)
    held = batch_frames(held, scale, mode)
    model = GATv2SnapshotHead(train[0].node_features.shape[1], n + 1, DEFAULT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005)
    y = torch.as_tensor(kind, dtype=torch.long)
    z = torch.as_tensor(fault, dtype=torch.float32)
    for _ in range(12):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(train, remove_edges=mode == "edge_free", allow_isolated_batch=True)
        loss = (nn.functional.cross_entropy(logits[:, :n], y) +
                nn.functional.binary_cross_entropy_with_logits(logits[:, n], z)) / 2
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        logits = model(held, remove_edges=mode == "edge_free", allow_isolated_batch=True)
        logits[:, sorted(set(range(n)) - set(kind))] = -torch.inf
        return logits.numpy()


def base_logits(histories, kind, fault, fit, held, n, mode):
    train_frames = [histories[i] for i in fit]
    test_frames = [histories[i] for i in held]
    heads = []
    for task, y, width in (("kind", kind, n), ("fault", fault, 1)):
        scores = np.mean([fit_predict(train_frames, y[fit], test_frames, task, width, seed, mode)
                          for seed in SEEDS], axis=0)
        heads.append(np.where(np.isfinite(scores), scores, -20.0))
    return np.column_stack(heads)


def fusion(train, kind, fault, test, n, seed):
    torch.manual_seed(seed)
    x, test = torch.tensor(train, dtype=torch.float32), torch.tensor(test, dtype=torch.float32)
    center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(.05)
    x, test = (x - center) / scale, (test - center) / scale
    model = nn.Sequential(nn.Linear(n + 1, 16), nn.ELU(), nn.Linear(16, n + 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005)
    y, z = torch.as_tensor(kind, dtype=torch.long), torch.as_tensor(fault, dtype=torch.float32)
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = (nn.functional.cross_entropy(logits[:, :n], y) +
                nn.functional.binary_cross_entropy_with_logits(logits[:, n], z)) / 2
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        logits = model(test)
        logits[:, sorted(set(range(n)) - set(kind))] = -torch.inf
    return logits.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("p2", "p3"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = RUN / "phase4x" / args.method
    if out.exists():
        raise FileExistsError(out)
    histories, classes, kind, fault, families, keys, rows = read_26r()
    n = len(classes)
    old = baseline_predictions(rows, classes, BASE)
    preds = {task: {mode: np.empty(len(rows)) for mode in MODES} for task in ("kind", "fault")}
    evidence = []
    for fit, held, inner in splits(families, keys):
        family = families[held[0]]
        evidence.append({"outer_family": family, "fit_rows": len(fit), "held_rows": len(held),
                         "inner_validation_families": [sorted(set(families[v])) for _, v in inner]})
        for mode in MODES:
            if args.method == "p2":
                train_frames, held_frames = [histories[i] for i in fit], [histories[i] for i in held]
                scores = np.mean([fit_joint(train_frames, kind[fit], fault[fit], held_frames, n, s, mode)
                                  for s in SEEDS], axis=0)
            else:
                meta = np.full((len(rows), n + 1), np.nan)
                for train, valid in inner:
                    meta[valid] = base_logits(histories, kind, fault, train, valid, n, mode)
                if not np.isfinite(meta[fit]).all():
                    raise ValueError("Missing base OOF logits for fusion training")
                test = base_logits(histories, kind, fault, fit, held, n, mode)
                scores = np.mean([fusion(meta[fit], kind[fit], fault[fit], test, n, s)
                                  for s in SEEDS], axis=0)
            preds["kind"][mode][held] = scores[:, :n].argmax(1)
            preds["fault"][mode][held] = scores[:, n]
        print(args.method, str(family), flush=True)
    result = {task: acceptance(y, old[task], preds[task], families, task)
              for task, y in (("kind", kind), ("fault", fault))}
    out.mkdir(parents=True)
    with (out / "oof.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "group_id", "target_entity_id", "prediction_time", "family",
                         *(f"{mode}_{name}" for mode in MODES for name in ("kind", "fault_logit"))])
        for i, row in enumerate(rows):
            writer.writerow([*row_key(row), families[i], *(e for mode in MODES for e in
                (classes[int(preds["kind"][mode][i])], preds["fault"][mode][i]))])
    save(out / "metrics.json", {"method": args.method, "graph_provenance": "tier-derived-from-verified-file",
         "scope": "Two-tool diagnostic kind/fault; complete mentor four-tool comparison remains unavailable.",
         "folds": evidence, "seeds": SEEDS, "metrics": result, "oof_sha256": sha((out/"oof.csv").read_bytes()),
         "far": "NOT RUN for this comparison. Do not substitute ranking AUC for realized FAR or validated hybrid accuracy."})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
