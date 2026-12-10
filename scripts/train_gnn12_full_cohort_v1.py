"""Train qualified GNN1 tasks from scratch; leave GNN2 blocked without valid labels."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump, rows
from logrca.training.gnn0_frozen import save_atomic
from logrca.training.frozen_incident import examples as phase_examples
from logrca.training.incident_research import PhaseModel


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "gnn12-full-cohort-v1"
OUT = ROOT / "results" / "gnn12-full-cohort-v1"
EVENT_LABELS = ("SUBMIT", "SCHEDULE", "FINISH", "KILL", "FAIL", "EVICT")
SEED = 1305
MAX_EPOCHS = 12
PATIENCE = 4
PHASE_BATCH = 512
EVENT_BATCH = 1024


class LifecycleEventModel(PhaseModel):
    def __init__(self, width: int, labels: int):
        super().__init__(width)
        self.head = nn.Linear(24, labels)


def metrics(y: np.ndarray, prediction: np.ndarray, names: tuple[str, ...]) -> dict:
    matrix = np.zeros((len(names), len(names)), dtype=np.int64)
    for truth, predicted in zip(y, prediction):
        matrix[int(truth), int(predicted)] += 1
    support = matrix.sum(1)
    predicted_count = matrix.sum(0)
    result = {}
    f1 = []
    for i, name in enumerate(names):
        precision = matrix[i, i] / max(1, predicted_count[i])
        recall = matrix[i, i] / max(1, support[i])
        score = 2 * precision * recall / max(precision + recall, 1e-12)
        result[name] = {
            "support": int(support[i]),
            "predicted": int(predicted_count[i]),
            "precision": float(precision) if support[i] else None,
            "recall": float(recall) if support[i] else None,
            "f1": float(score) if support[i] else None,
        }
        if support[i]:
            f1.append(score)
    return {
        "records": int(len(y)),
        "accuracy": float(np.mean(y == prediction)) if len(y) else None,
        "macro_f1": float(np.mean(f1)) if f1 else None,
        "confusion_matrix": matrix.tolist(),
        "per_class": result,
    }


def grouped_metrics(y, prediction, groups, names):
    grouped = defaultdict(list)
    for truth, predicted, group in zip(y, prediction, groups):
        grouped[group].append((int(truth), int(predicted)))
    per_group = {}
    for group, values in grouped.items():
        per_group[group] = metrics(
            np.asarray([row[0] for row in values]),
            np.asarray([row[1] for row in values]),
            names,
        )
    estimate = None
    if len(per_group) >= 20:
        group_scores = np.asarray([row["macro_f1"] for row in per_group.values()], dtype=float)
        rng = np.random.default_rng(SEED)
        draws = np.empty(1000)
        for i in range(len(draws)):
            draws[i] = rng.choice(group_scores, size=len(group_scores), replace=True).mean()
        estimate = [float(x) for x in np.quantile(draws, [0.025, 0.975])]
    scores = [row["macro_f1"] for row in per_group.values()]
    return {
        "independent_groups": len(per_group),
        "group_macro_f1_mean": float(np.mean(scores)) if scores else None,
        "group_macro_f1_range": [float(min(scores)), float(max(scores))] if scores else None,
        "group_macro_f1_bootstrap_ci95": estimate,
        "bootstrap_status": "estimable" if estimate else "NOT_ESTIMABLE: fewer than 20 independent groups",
        "per_group": per_group,
    }


def _predict(model, x, batch_size, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            outputs.append(model(x[start:start + batch_size].to(device))[0].cpu())
    return torch.cat(outputs).numpy()


def device_metadata(device: torch.device) -> dict:
    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def train_phase(data: Path, out: Path, device: torch.device, group_by_incident: dict) -> dict:
    records = phase_examples(data)
    def metric_feature_backed(record) -> bool:
        target = record[5][-1]
        width = (len(target) - 1) // 2
        return bool(np.any(target[width:2 * width]))

    train_rows, valid_rows = records["train"], records["validation"]
    if not train_rows or not valid_rows:
        raise ValueError("GNN1 phase task requires non-empty Train and Validation")
    x_train = torch.from_numpy(np.stack([item[5] for item in train_rows])).float()
    y_train = torch.tensor([item[4] for item in train_rows], dtype=torch.long)
    x_valid = torch.from_numpy(np.stack([item[5] for item in valid_rows])).float()
    y_valid = torch.tensor([item[4] for item in valid_rows], dtype=torch.long)
    if set(group_by_incident[row[0]] for row in train_rows) & set(group_by_incident[row[0]] for row in valid_rows):
        raise ValueError("GNN1 phase Train/Validation groups overlap")

    torch.manual_seed(SEED)
    model = PhaseModel(x_train.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    history = []
    best_f1 = -1.0
    best_epoch = 0
    stale = 0
    steps = 0
    checkpoint = out / "gnn1-phase-best.pt"
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(y_train))
        total_loss = 0.0
        for indices in order.split(PHASE_BATCH):
            optimizer.zero_grad(set_to_none=True)
            batch_x = x_train[indices].to(device)
            batch_y = y_train[indices].to(device)
            loss = F.cross_entropy(model(batch_x)[0], batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            steps += 1
        logits = _predict(model, x_valid, PHASE_BATCH, device)
        valid_loss = float(F.cross_entropy(torch.from_numpy(logits), y_valid))
        prediction = logits.argmax(1)
        result = metrics(y_valid.numpy(), prediction, ("pre_injection", "post_injection"))
        row = {
            "epoch": epoch,
            "train_loss": total_loss / len(y_train),
            "validation_loss": valid_loss,
            "validation": result,
        }
        history.append(row)
        if result["macro_f1"] > best_f1:
            best_f1 = result["macro_f1"]
            best_epoch = epoch
            stale = 0
            save_atomic(checkpoint, {
                "model": model.state_dict(),
                "width": int(x_train.shape[-1]),
                "seed": SEED,
                "task": "weak-injection-phase",
            })
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    state = torch.load(checkpoint, weights_only=True, map_location=device)
    model.load_state_dict(state["model"])
    logits = _predict(model, x_valid, PHASE_BATCH, device)
    prediction = logits.argmax(1)
    group_ids = [group_by_incident[row[0]] for row in valid_rows]
    score = metrics(y_valid.numpy(), prediction, ("pre_injection", "post_injection"))
    score["group_metrics"] = grouped_metrics(y_valid.numpy(), prediction, group_ids, ("pre_injection", "post_injection"))
    score["status"] = "WEAK-DEVELOPMENT-ONLY"
    score["label_semantics"] = "recorded injection phase proxy; not ground-truth fault detection"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report = {
        "status": score["status"],
        "task": "injection-phase classification",
        "seed": SEED,
        "initialization": "fresh random initialization",
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": digest,
        "train_records": len(train_rows),
        "validation_records": len(valid_rows),
        "target_window_metric_support": {
            "train_metric_backed": sum(metric_feature_backed(row) for row in train_rows),
            "train_timestamp_only": sum(not metric_feature_backed(row) for row in train_rows),
            "validation_metric_backed": sum(metric_feature_backed(row) for row in valid_rows),
            "validation_timestamp_only": sum(not metric_feature_backed(row) for row in valid_rows),
        },
        "train_incidents": len({r[0] for r in train_rows}),
        "validation_incidents": len({r[0] for r in valid_rows}),
        "train_groups": len({group_by_incident[r[0]] for r in train_rows}),
        "validation_groups": len({group_by_incident[r[0]] for r in valid_rows}),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "optimizer_steps": steps,
        "optimizer_steps_at_best_epoch": best_epoch * int(np.ceil(len(train_rows) / PHASE_BATCH)),
        **device_metadata(device),
        "elapsed_seconds": time.perf_counter() - started,
        "metrics": score,
        "history": history,
    }
    dump(out / "gnn1-phase-report.json", report)
    return report


def train_lifecycle(data: Path, out: Path, device: torch.device) -> dict:
    records = pq.read_table(data / "lifecycle-events.parquet").to_pylist()
    train_rows = [row for row in records if row["split"] == "train"]
    valid_rows = [row for row in records if row["split"] == "validation"]
    if not train_rows or not valid_rows:
        raise ValueError("Lifecycle task requires non-empty Train and Validation")
    train_groups = {row["group_id"] for row in train_rows}
    valid_groups = {row["group_id"] for row in valid_rows}
    if train_groups & valid_groups:
        raise ValueError("Lifecycle event Train/Validation groups overlap")
    label_ids = {name: index for index, name in enumerate(EVENT_LABELS)}

    def tensorize(rows):
        x = torch.tensor([row["history_features"] for row in rows], dtype=torch.float32)
        y = torch.tensor([label_ids[row["event_label"]] for row in rows], dtype=torch.long)
        return x, y

    x_train, y_train = tensorize(train_rows)
    x_valid, y_valid = tensorize(valid_rows)
    counts = torch.bincount(y_train, minlength=len(EVENT_LABELS)).float()
    if (counts == 0).any():
        raise ValueError("A lifecycle class has no Train examples")
    class_weights = (counts.sum() / (len(EVENT_LABELS) * counts)).sqrt()
    class_weights = class_weights.clamp(max=8.0)
    class_weights = (class_weights / class_weights.mean()).to(device)

    torch.manual_seed(SEED)
    model = LifecycleEventModel(x_train.shape[-1], len(EVENT_LABELS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    history = []
    best_f1 = -1.0
    best_epoch = 0
    stale = 0
    steps = 0
    checkpoint = out / "gnn1-lifecycle-event-best.pt"
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(y_train))
        total_loss = 0.0
        for indices in order.split(EVENT_BATCH):
            optimizer.zero_grad(set_to_none=True)
            batch_x = x_train[indices].to(device)
            batch_y = y_train[indices].to(device)
            logits = model(batch_x)[0]
            loss = F.cross_entropy(logits, batch_y, weight=class_weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            steps += 1
        logits = _predict(model, x_valid, EVENT_BATCH, device)
        valid_loss = float(F.cross_entropy(torch.from_numpy(logits), y_valid))
        prediction = logits.argmax(1)
        result = metrics(y_valid.numpy(), prediction, EVENT_LABELS)
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / len(y_train),
            "validation_loss": valid_loss,
            "validation": result,
        })
        if result["macro_f1"] > best_f1:
            best_f1 = result["macro_f1"]
            best_epoch = epoch
            stale = 0
            save_atomic(checkpoint, {
                "model": model.state_dict(),
                "width": int(x_train.shape[-1]),
                "labels": list(EVENT_LABELS),
                "seed": SEED,
                "task": "lifecycle-event-prediction",
                "class_weights": class_weights.cpu(),
            })
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    state = torch.load(checkpoint, weights_only=True, map_location=device)
    model.load_state_dict(state["model"])
    logits = _predict(model, x_valid, EVENT_BATCH, device)
    prediction = logits.argmax(1)
    score = metrics(y_valid.numpy(), prediction, EVENT_LABELS)
    score["group_metrics"] = grouped_metrics(
        y_valid.numpy(), prediction, [row["group_id"] for row in valid_rows], EVENT_LABELS
    )
    score["status"] = "OFFICIAL_RESEARCH"
    score["label_semantics"] = "source lifecycle event type; not root cause, recovery, or injection phase"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report = {
        "status": "OFFICIAL_RESEARCH",
        "task": "predict lifecycle event type from strictly earlier event history",
        "labels": list(EVENT_LABELS),
        "seed": SEED,
        "initialization": "fresh random initialization",
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": digest,
        "train_records": len(train_rows),
        "validation_records": len(valid_rows),
        "train_tasks": len({row["task_entity_id"] for row in train_rows}),
        "validation_tasks": len({row["task_entity_id"] for row in valid_rows}),
        "train_groups": len(train_groups),
        "validation_groups": len(valid_groups),
        "train_by_label": dict(Counter(row["event_label"] for row in train_rows)),
        "validation_by_label": dict(Counter(row["event_label"] for row in valid_rows)),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "optimizer_steps": steps,
        "optimizer_steps_at_best_epoch": best_epoch * int(np.ceil(len(train_rows) / EVENT_BATCH)),
        **device_metadata(device),
        "elapsed_seconds": time.perf_counter() - started,
        "metrics": score,
        "history": history,
    }
    dump(out / "gnn1-lifecycle-event-report.json", report)
    return report


def qualify_gnn2(data: Path) -> dict:
    candidates = rows(data, "gnn2-candidates", ["incident_id", "entity_id", "split", "cutoff_unix_seconds"])
    targets = rows(data, "gnn2-weak-targets", ["incident_id", "entity_id", "label_id", "verification_status"])
    groups = {row["incident_id"]: row for row in rows(data, "incident-groups")}
    feature_support = {
        (row["incident_id"], row["entity_id"]): row
        for row in rows(data, "gnn2-candidate-feature-support")
    }
    target_pairs = {(row["incident_id"], row["entity_id"]) for row in targets}
    candidate_pairs = {(row["incident_id"], row["entity_id"]) for row in candidates}
    by_incident = defaultdict(list)
    for row in candidates:
        by_incident[row["incident_id"]].append(row)
    weak = Counter(row["verification_status"] for row in targets)
    train_groups = {groups[row["incident_id"]]["group_id"] for row in candidates if row["split"] == "train"}
    validation_groups = {groups[row["incident_id"]]["group_id"] for row in candidates if row["split"] == "validation"}
    if train_groups & validation_groups:
        raise ValueError("GNN2 incident Train/Validation groups overlap")
    target_support_by_split = {}
    for split in ("train", "validation"):
        targets_split = [
            row for row in targets
            if groups[row["incident_id"]]["split"] == split
        ]
        target_support_by_split[split] = {
            "targets": len(targets_split),
            "feature_backed": sum(
                feature_support[(row["incident_id"], row["entity_id"])]["feature_supported"]
                for row in targets_split
            ),
            "feature_missing": sum(
                not feature_support[(row["incident_id"], row["entity_id"])]["feature_supported"]
                for row in targets_split
            ),
            "independent_groups": len({
                groups[row["incident_id"]]["group_id"] for row in targets_split
            }),
        }
    return {
        "status": "BLOCKED",
        "training_performed": False,
        "reason": "unverified weak positives do not define reliable negatives for the remaining unknown candidates; no exact, time-valid entity adjacency is available",
        "train_incidents": len({row["incident_id"] for row in candidates if row["split"] == "train"}),
        "validation_incidents": len({row["incident_id"] for row in candidates if row["split"] == "validation"}),
        "train_candidates": sum(row["split"] == "train" for row in candidates),
        "validation_candidates": sum(row["split"] == "validation" for row in candidates),
        "candidate_count_per_incident": {
            "min": min(len(rows_) for rows_ in by_incident.values()),
            "median": float(np.median([len(rows_) for rows_ in by_incident.values()])),
            "max": max(len(rows_) for rows_ in by_incident.values()),
        },
        "exact_weak_target_candidate_coverage": len(target_pairs & candidate_pairs),
        "weak_target_count": len(targets),
        "unique_weak_target_label_ids": len({row["label_id"] for row in targets}),
        "label_provenance": dict(weak),
        "target_feature_support_by_split": target_support_by_split,
        "train_groups": len(train_groups),
        "validation_groups": len(validation_groups),
        "train_validation_group_overlap": 0,
        "applications_by_split": {
            split: len({row["application_family"] for row in groups.values() if row["split"] == split})
            for split in ("train", "validation")
        },
        "deployments_by_split": {
            split: len({row["deployment_id"] for row in groups.values() if row["split"] == split})
            for split in ("train", "validation")
        },
    }


def run(data: Path = DATA, output: Path = OUT) -> dict:
    data = Path(data)
    output = Path(output)
    if not (data / "manifest.json").is_file():
        raise FileNotFoundError(f"Qualified cohort manifest missing: {data}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite training results: {output}")
    data_manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if data_manifest.get("test_access") != "none; source tables were filtered to Train/Validation before row materialization":
        raise ValueError("Dataset manifest does not confirm Train/Validation-only access")
    for filename, expected in data_manifest["derived_file_checksums"].items():
        path = data / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Derived dataset checksum mismatch: {filename}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    incident_groups = {
        row["incident_id"]: row["group_id"] for row in rows(data, "incident-groups")
    }
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        stage = Path(temp)
        phase = train_phase(data, stage, device, incident_groups)
        lifecycle = train_lifecycle(data, stage, device)
        gnn2 = qualify_gnn2(data)
        dump(stage / "gnn2-qualification.json", gnn2)
        report = {
            "status": {
                "gnn1_injection_phase": phase["status"],
                "gnn1_lifecycle_event": lifecycle["status"],
                "gnn2": gnn2["status"],
            },
            **device_metadata(device),
            "fresh_initialization": True,
            "test_access": "none",
            "gnn1_injection_phase": {
                key: value for key, value in phase.items() if key != "history"
            },
            "gnn1_lifecycle_event": {
                key: value for key, value in lifecycle.items() if key != "history"
            },
            "gnn2": gnn2,
        }
        dump(stage / "summary.json", report)
        data_manifest["training"] = {
            **device_metadata(device),
            "test_access": "none",
            "gnn1_phase_optimizer_steps": phase["optimizer_steps"],
            "gnn1_lifecycle_optimizer_steps": lifecycle["optimizer_steps"],
            "gnn2_training_performed": False,
            "outputs": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(stage.iterdir()) if path.is_file()
            },
        }
        dump(stage / "manifest.json", data_manifest)
        os.replace(stage, output)
        return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
