"""Train a cutoff-safe 26-class GNN0 MLP adapter on exact DKG entity histories.

The adapter is intentionally distinct from the frozen 27-class GNN0 V8 model:
it accepts only observed DKG telemetry and exports class logits keyed by exact
entity, group, split, and prediction cutoff. Train outputs are group-OOF.
"""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "results/gnn1-v8-joint-telemetry-histories-v15"
DEFAULT_OUT = ROOT / "results/gnn0-dkg-26-telemetry-adapter-v2"
SEEDS = (1305, 1306, 1307)
FOLDS = 3
EPOCHS = 60
FEATURES = (
    "api_read_seconds", "cpu_ticks", "kubectl_read_seconds",
    "routed_response_seconds", "rss_bytes", "tcp_connect_seconds",
    "tls_handshake_seconds",
)


class Adapter(nn.Module):
    def __init__(self, width: int, classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, 64), nn.ELU(), nn.Dropout(0.25),
            nn.Linear(64, 64), nn.ELU(), nn.Dropout(0.25),
            nn.Linear(64, classes),
        )

    def forward(self, x):
        return self.net(x)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_features(row):
    values, masks = [], []
    uid = row["target_entity_id"]
    for window in row["windows"]:
        entry = window.get("telemetry_by_entity", {}).get(uid)
        observed = entry.get("feature_values", {}) if entry else {}
        for name in FEATURES:
            value = observed.get(name)
            if value is None:
                values.append(0.0)
                masks.append(0.0)
            else:
                value = float(value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid DKG telemetry value {name} for {uid}")
                values.append(math.log1p(value))
                masks.append(1.0)
    return values + masks


def metrics(y, pred, class_count):
    cm = torch.zeros((class_count, class_count), dtype=torch.int64)
    for a, b in zip(y.tolist(), pred.tolist()):
        cm[a, b] += 1
    tp = cm.diag().float()
    support = cm.sum(1).float()
    predicted = cm.sum(0).float()
    precision = torch.nan_to_num(tp / predicted)
    recall = torch.nan_to_num(tp / support)
    f1 = torch.nan_to_num(2 * precision * recall / (precision + recall))
    present = support > 0
    return {
        "rows": int(len(y)),
        "accuracy": float((pred == y).float().mean()),
        "macro_precision_present_classes": float(precision[present].mean()),
        "macro_recall_present_classes": float(recall[present].mean()),
        "macro_f1_present_classes": float(f1[present].mean()),
        "class_support": support.to(torch.int64).tolist(),
        "confusion_matrix": cm.tolist(),
    }


def fit_predict(x, y, train_idx, predict_idx, class_count, seed, *, epochs=EPOCHS):
    torch.manual_seed(seed)
    random.seed(seed)
    model = Adapter(x.shape[1], class_count)
    counts = torch.bincount(y[train_idx], minlength=class_count).float()
    weights = torch.where(counts > 0, counts.clamp_min(1).rsqrt(), 0.0)
    weights = weights / weights[weights > 0].mean()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        order = train_idx[torch.randperm(len(train_idx), generator=generator)]
        for batch in order.split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch], weight=weights)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        logits = model(x[predict_idx]).cpu()
    return model, logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="one shared DKG cohort package with report.json and entity-histories.jsonl")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    source = args.dataset / "entity-histories.jsonl"
    out = args.output
    if out.exists():
        raise FileExistsError(f"Output is immutable and already exists: {out}")
    raw = source.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not items or any(len(item["windows"]) != 3 for item in items):
        raise ValueError("Expected the frozen three-window V8 DKG history cohort")
    classes = sorted({item["target_entity_class"] for item in items})
    class_to_id = {name: i for i, name in enumerate(classes)}
    x = torch.tensor([row_features(item) for item in items], dtype=torch.float32)
    y = torch.tensor([class_to_id[item["target_entity_class"]] for item in items], dtype=torch.long)
    train_idx = torch.tensor([i for i, item in enumerate(items) if item["split"] == "train"])
    val_idx = torch.tensor([i for i, item in enumerate(items) if item["split"] == "validation"])
    if not len(train_idx) or not len(val_idx):
        raise ValueError("Both frozen Train and Validation splits are required")
    groups_by_split = defaultdict(set)
    entity_splits = {}
    for item in items:
        split, group, entity = item["split"], item["group_id"], item["target_entity_id"]
        groups_by_split[split].add(group)
        if entity in entity_splits and entity_splits[entity] != split:
            raise ValueError("Entity UID crosses Train/Validation")
        entity_splits[entity] = split
    train_groups = sorted(groups_by_split["train"])
    fold_map = {}
    for seed in SEEDS:
        shuffled = train_groups.copy()
        random.Random(seed).shuffle(shuffled)
        for j, group in enumerate(shuffled):
            fold_map[seed, group] = j % FOLDS

    out.mkdir(parents=True)
    mask_columns = [window * len(FEATURES) * 2 + len(FEATURES) + feature
                    for window in range(3) for feature in range(len(FEATURES))]
    feature_names = [name for window in range(3) for feature in FEATURES
                     for name in (f"log1p_{feature}@window{window}", f"{feature}_observed@window{window}")]
    score_rows = []
    summary = {"full_telemetry": {}, "mask_only_baseline": {}}
    for mode in ("full_telemetry", "mask_only_baseline"):
        mode_x = x if mode == "full_telemetry" else x[:, mask_columns]
        train_metric_runs, val_metric_runs = [], []
        seed_oof = {seed: [None] * len(items) for seed in SEEDS}
        seed_val = {seed: None for seed in SEEDS}
        for seed in SEEDS:
            for fold in range(FOLDS):
                held_groups = {g for g in train_groups if fold_map[seed, g] == fold}
                held = torch.tensor([i for i in train_idx.tolist() if items[i]["group_id"] in held_groups])
                fit = torch.tensor([i for i in train_idx.tolist() if items[i]["group_id"] not in held_groups])
                if set(items[i]["group_id"] for i in held) & set(items[i]["group_id"] for i in fit):
                    raise ValueError("Group leakage in OOF fold")
                model, logits = fit_predict(mode_x, y, fit, held, len(classes), seed * 10 + fold)
                if mode == "full_telemetry":
                    fold_path = out / f"full_telemetry-seed{seed}-oof-fold{fold}.pt"
                    torch.save({"state_dict": model.state_dict(), "class_names": classes,
                                "feature_names": feature_names, "mode": mode,
                                "seed": seed, "fold": fold, "epochs": EPOCHS,
                                "excluded_groups": sorted(held_groups),
                                "source_sha256": hashlib.sha256(raw).hexdigest()}, fold_path)
                for index, score in zip(held.tolist(), logits):
                    seed_oof[seed][index] = score.tolist()
            model, val_logits = fit_predict(mode_x, y, train_idx, val_idx, len(classes), seed * 10 + 9)
            seed_val[seed] = val_logits
            with torch.no_grad():
                oof_idx = torch.tensor(train_idx.tolist())
                oof_logits = torch.tensor([seed_oof[seed][i] for i in oof_idx.tolist()])
            train_metric_runs.append(metrics(y[oof_idx], oof_logits.argmax(1), len(classes)))
            val_metric_runs.append(metrics(y[val_idx], val_logits.argmax(1), len(classes)))
            torch.save({"state_dict": model.state_dict(), "class_names": classes,
                        "feature_names": feature_names if mode == "full_telemetry" else
                                         [feature_names[i] for i in mask_columns],
                        "mode": mode, "seed": seed, "epochs": EPOCHS,
                        "source_sha256": hashlib.sha256(raw).hexdigest()},
                       out / f"{mode}-seed{seed}-validation-model.pt")
            # Per-row exports preserve exact identity, group, split, cutoff, and fold policy.
            for i, item in enumerate(items):
                if item["split"] == "train":
                    scores = seed_oof[seed][i]
                    fold = fold_map[seed, item["group_id"]]
                    policy = f"group_oof_fold_{fold}"
                else:
                    pos = val_idx.tolist().index(i)
                    scores = seed_val[seed][pos].tolist()
                    policy = "train_only_fit_validation"
                score_rows.append({
                    "mode": mode, "seed": seed, "split": item["split"],
                    "group_id": item["group_id"], "target_entity_id": item["target_entity_id"],
                    "target_entity_class": item["target_entity_class"],
                    "prediction_time": item["prediction_time"], "score_policy": policy,
                    "class_order": json.dumps(classes, separators=(",", ":")),
                    "raw_logits": json.dumps(scores, separators=(",", ":")),
                    "predicted_class": classes[max(range(len(scores)), key=scores.__getitem__)],
                })
        summary[mode] = {
            "train_group_oof_by_seed": train_metric_runs,
            "validation_by_seed": val_metric_runs,
            "mean_validation_accuracy": sum(m["accuracy"] for m in val_metric_runs) / len(val_metric_runs),
            "mean_validation_macro_f1": sum(m["macro_f1_present_classes"] for m in val_metric_runs) / len(val_metric_runs),
        }

    score_path = out / "gnn0-dkg-class-scores.csv"
    with score_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    report = {
        "artifact": "GNN0 DKG 26-class observed-telemetry adapter",
        "status": "development_proxy_adapter",
        "training_authorized_for_causal_tasks": False,
        "task": "predict DKG target entity class from that entity's own cutoff-safe telemetry only",
        "label_basis": "exact target_entity_class metadata in the source DKG history; not a fault/root-cause label",
        "excluded_inputs": ["target_entity_class", "fault/proposed labels", "intervention/outcome", "UID", "group ID", "source locator", "graph edges"],
        "feature_names": feature_names,
        "feature_encoding": "three cutoff-safe windows; log1p(value) plus explicit observed mask for each of seven telemetry channels",
        "classes": classes,
        "counts": {
            "records": len(items), "train_records": len(train_idx), "validation_records": len(val_idx),
            "unique_entities": len(entity_splits), "train_groups": len(groups_by_split["train"]),
            "validation_groups": len(groups_by_split["validation"]),
            "records_per_class_split": {f"{cls}|{split}": sum(1 for x in items if x["target_entity_class"] == cls and x["split"] == split) for cls in classes for split in ("train", "validation")},
        },
        "oof": {"folds": FOLDS, "seeds": list(SEEDS), "policy": "Train groups partitioned into three folds; each Train score comes only from a model that excluded the entire group."},
        "validation_policy": "Each seed model fits all Train groups only; Validation is scored once and never enters gradient updates.",
        "comparison": summary,
        "scores_file": score_path.name,
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "score_file_sha256": sha(score_path),
        "test_materialized": False,
        "limitations": [
            "This is a DKG-specific MLP adapter, not the frozen GNN0 V8 checkpoint; its feature contract is deliberately matched to the DKG intake.",
            "GNN0 class metadata is known at collection time and serves as the class target; the adapter does not establish causal/fault truth.",
            "The telemetry-channel mask may reveal collection scenario, so compare the mask-only baseline and do not interpret accuracy as production generalization.",
            "Proxy GNN1/GNN2 label review remains pending; this adapter alone does not authorize their supervised training or causal claims."
        ],
    }
    report_path = out / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "classes": len(classes), "counts": report["counts"],
                      "full_telemetry_validation_accuracy": summary["full_telemetry"]["mean_validation_accuracy"],
                      "full_telemetry_validation_macro_f1": summary["full_telemetry"]["mean_validation_macro_f1"],
                      "mask_only_validation_accuracy": summary["mask_only_baseline"]["mean_validation_accuracy"],
                      "mask_only_validation_macro_f1": summary["mask_only_baseline"]["mean_validation_macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
