"""Compare GNN0 class-loss choices on the frozen DKG 26-class group split."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch import nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from train_gnn0_dkg_structural_adapter import Classifier, FOLDS, SEEDS, load_shapes
from train_gnn0_dkg_telemetry_adapter import FEATURES, row_features

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
OUT = DATASET / "runs/gnn0-loss-ablation-v1"
EPOCHS = 60
BETA = 0.999


def make_loss_weights(counts, mode):
    present = counts > 0
    if mode == "uniform_ce":
        return torch.ones_like(counts)
    if mode == "inverse_sqrt_ce":
        weights = torch.where(present, counts.clamp_min(1).rsqrt(), 0.0)
    else:
        weights = torch.where(present, (1 - BETA) / (1 - torch.pow(BETA, counts.clamp_min(1))), 0.0)
    weights = weights / weights[present].mean()
    return weights


def fit_predict(x, y, train, predict, classes, seed, mode):
    torch.manual_seed(seed)
    random.seed(seed)
    model = Classifier(x.shape[1], classes)
    counts = torch.bincount(y[train], minlength=classes).float()
    weights = make_loss_weights(counts, "inverse_sqrt_ce" if mode == "focal" else mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        order = train[torch.randperm(len(train), generator=generator)]
        for batch in order.split(256):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[batch])
            if mode == "focal":
                log_probs = nn.functional.log_softmax(logits, dim=1)
                probs = log_probs.exp()
                target = y[batch]
                loss_vec = -weights[target] * (1 - probs.gather(1, target[:, None]).squeeze(1)).pow(2) * log_probs.gather(1, target[:, None]).squeeze(1)
                loss = loss_vec.mean()
            else:
                loss = nn.functional.cross_entropy(logits, y[batch], weight=weights)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(x[predict]).cpu()


def metrics(y, logits, classes):
    pred = logits.argmax(1).cpu().numpy()
    truth = y.cpu().numpy()
    return {"accuracy": float(accuracy_score(truth, pred)),
            "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, pred))}


def main():
    if OUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUT}")
    rows, source_report = load_shapes(DATASET)
    train_rows = [r for r in rows if r["split"] == "train"]
    vocabulary = sorted({p for r in train_rows for p in r["structural_paths"]})
    x = torch.tensor([
        [float(p in set(r["structural_paths"])) for p in vocabulary]
        + [r["structural_observed_windows"] / 3.0, *r["structural_counts"]]
        + row_features(r)
        for r in rows
    ], dtype=torch.float32)
    class_names = sorted(source_report["classes"])
    class_index = {c: i for i, c in enumerate(class_names)}
    y = torch.tensor([class_index[r["target_entity_class"]] for r in rows], dtype=torch.long)
    train_idx = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "train"])
    val_idx = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "validation"])
    train_groups = sorted({rows[i]["group_id"] for i in train_idx.tolist()})
    results = {mode: {"train_group_oof": [], "validation": []}
               for mode in ("uniform_ce", "inverse_sqrt_ce", "effective_number_ce", "focal")}
    for seed in SEEDS:
        shuffled = train_groups.copy()
        random.Random(seed).shuffle(shuffled)
        fold_by_group = {g: i % FOLDS for i, g in enumerate(shuffled)}
        for mode in results:
            oof_logits = [None] * len(rows)
            for fold in range(FOLDS):
                held_groups = {g for g in train_groups if fold_by_group[g] == fold}
                held = torch.tensor([i for i in train_idx.tolist() if rows[i]["group_id"] in held_groups])
                fit = torch.tensor([i for i in train_idx.tolist() if rows[i]["group_id"] not in held_groups])
                logits = fit_predict(x, y, fit, held, len(class_names), seed * 100 + fold, mode)
                for i, score in zip(held.tolist(), logits):
                    oof_logits[i] = score
            oof = torch.stack([oof_logits[i] for i in train_idx.tolist()])
            results[mode]["train_group_oof"].append({"seed": seed, **metrics(y[train_idx], oof, len(class_names))})
            logits = fit_predict(x, y, train_idx, val_idx, len(class_names), seed * 100 + 99, mode)
            results[mode]["validation"].append({"seed": seed, **metrics(y[val_idx], logits, len(class_names))})
    OUT.mkdir(parents=True)
    report = {"artifact": "GNN0 26-class loss-function ablation",
              "status": "development_proxy_only", "history_sha256": source_report["history_sha256"],
              "rows": {"train": len(train_idx), "validation": len(val_idx), "classes": len(class_names)},
              "features": "Same target-object spec structure and three-window own-entity telemetry plus masks as combined adapter; target kind/name/UID/group and outcomes excluded.",
              "fit_policy": "3 seeds; same group-wise 3-fold OOF assignment policy; Validation fit on Train only; 60 epochs for every loss.",
              "effective_number_beta": BETA,
              "models": results,
              "summary": {mode: {
                  "mean_oof_macro_f1": sum(r["macro_f1"] for r in values["train_group_oof"]) / len(SEEDS),
                  "mean_validation_accuracy": sum(r["accuracy"] for r in values["validation"]) / len(SEEDS),
                  "mean_validation_macro_f1": sum(r["macro_f1"] for r in values["validation"]) / len(SEEDS),
                  "mean_validation_balanced_accuracy": sum(r["balanced_accuracy"] for r in values["validation"]) / len(SEEDS),
              } for mode, values in results.items()},
              "limitations": ["Validation has been inspected in prior project work and source class labels are proxies; use this only to screen loss choices.",
                              "No graph edges are stored in the shared history package, so this is the existing MLP adapter, not full GATv2/R-GCN/HGT.",
                              "No untouched Test set exists."], "test_materialized": False}
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT / "report.json"), "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
