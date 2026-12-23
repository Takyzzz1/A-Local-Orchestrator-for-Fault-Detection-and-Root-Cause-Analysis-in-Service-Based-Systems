"""Run a weak-development GNN2 root-ranking pilot on the 26-class DKG cohort.

Root labels are the exact injected target in each sandbox trace. GNN1 Train
scores are group-OOF; Validation scores come from the frozen all-Train GNN1
checkpoint. This artifact is not an independently reviewed RCA result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from build_gnn1_joint_telemetry_history import (  # noqa: E402
    DkgEvidenceGraph,
    encode_history,
    join_phase,
)
from gnn1_precutoff_telemetry import (  # noqa: E402
    ACCESS_FEATURES,
    CONSUMER_FEATURES,
    DEPENDENCY_FEATURES,
    FEATURES as PRE_CUTOFF_FEATURES,
    HEALTH_FEATURES,
    JOINT_PROBE_FEATURES,
    RBAC_FEATURES,
    augment,
    augment_authorization,
    augment_consumer,
    augment_dependency_check,
    augment_joint_probe,
    augment_rbac_structure,
    augment_route_controller,
)
from logrca.training.gnn0_frozen import Attention  # noqa: E402
from train_gnn1_dynamic_reviewed import (  # noqa: E402
    DynamicEntityAnomalyModel,
    SPLITS,
    evaluate as evaluate_anomaly,
    fit_epoch,
    group_folds,
    load_approved,
    materialize,
)


TELEMETRY = {
    "precutoff_telemetry": True,
    "access_telemetry": "observed",
    "consumer_telemetry": "observed",
    "route_controller_telemetry": "observed",
    "rbac_telemetry": "observed",
    "dependency_telemetry": "observed",
    "joint_probe_telemetry": "observed",
}
SEED = 1305
GNN1_EPOCHS = 14
GNN1_POSITIVE_WEIGHT = 0.5


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_target_class(history, cls: str, class_index: dict[str, int]):
    result = []
    for frame in history:
        encoded = frame.node_features.new_zeros((len(frame.node_features), len(class_index)))
        encoded[frame.target_rows, class_index[cls]] = 1.0
        result.append(replace(frame, node_features=torch.cat((frame.node_features, encoded), dim=1)))
    return tuple(result)


def add_target_class_scores(history, scores):
    """Append cutoff-matched GNN0 class probabilities on the exact target node."""
    result = []
    for frame in history:
        encoded = frame.node_features.new_zeros((len(frame.node_features), len(scores)))
        encoded[frame.target_rows] = torch.as_tensor(scores, dtype=frame.node_features.dtype)
        result.append(replace(frame, node_features=torch.cat((frame.node_features, encoded), dim=1)))
    return tuple(result)


def load_gnn0_class_scores(path: Path | None, classes: list[str], expected_history_sha256: str):
    if path is None:
        return None, None
    from collections import defaultdict
    grouped = defaultdict(list)
    lineage = defaultdict(list)
    group_folds = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["mode"] != "full_telemetry":
                continue
            class_order = json.loads(row["class_order"])
            if class_order != classes:
                raise ValueError("GNN0 score class order differs from the frozen DKG mapping")
            logits = torch.tensor(json.loads(row["raw_logits"]), dtype=torch.float64)
            probs = torch.softmax(logits, dim=0).tolist()
            key = (row["split"], row["group_id"], row["target_entity_id"],
                   row["target_entity_class"], float(row["prediction_time"]))
            expected_policy = "group_oof_fold_" if row["split"] == "train" else "train_only_fit_validation"
            if not row["score_policy"].startswith(expected_policy):
                raise ValueError("GNN0 score policy violates Train OOF / Train-only Validation")
            if row["split"] == "train":
                fold = int(row["score_policy"].rsplit("_", 1)[1])
                fold_key = (row["seed"], row["group_id"])
                if fold_key in group_folds and group_folds[fold_key] != fold:
                    raise ValueError("A Train group maps to multiple GNN0 OOF folds")
                group_folds[fold_key] = fold
            grouped[key].append(probs)
            lineage[key].append({"seed": row["seed"], "score_policy": row["score_policy"]})
    scores = {key: np.mean(np.asarray(values, dtype=np.float64), axis=0).astype(np.float32)
              for key, values in grouped.items()}
    if not scores:
        raise ValueError("No full-telemetry GNN0 class scores found")
    from train_gnn0_dkg_telemetry_adapter import Adapter, FEATURES as GNN0_FEATURES
    from train_gnn0_dkg_telemetry_adapter import row_features as gnn0_row_features
    models = {"fold": {}, "validation": {}}
    for seed in ("1305", "1306", "1307"):
        checkpoint = torch.load(path.parent / f"full_telemetry-seed{seed}-validation-model.pt",
                               map_location="cpu", weights_only=True)
        model = Adapter(len(checkpoint["feature_names"]), len(classes))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        models["validation"][seed] = model
        for fold in range(3):
            checkpoint = torch.load(path.parent / f"full_telemetry-seed{seed}-oof-fold{fold}.pt",
                                   map_location="cpu", weights_only=True)
            if sorted(checkpoint["class_names"]) != classes or checkpoint["source_sha256"] != expected_history_sha256:
                raise ValueError("GNN0 OOF checkpoint class/source lineage mismatch")
            model = Adapter(len(checkpoint["feature_names"]), len(classes))
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            models["fold"][seed, fold] = model
    models["group_folds"] = group_folds
    models["classes"] = classes
    models["row_features"] = gnn0_row_features
    models["feature_width"] = 3 * len(GNN0_FEATURES) * 2
    return scores, lineage, models


def exact_gnn0_scores(scores, split, group, uid, cls, prediction_time):
    key = (split, group, uid, cls, float(prediction_time))
    if key not in scores:
        raise ValueError(f"Missing exact GNN0 score for DKG target {uid} at cutoff {prediction_time}")
    return scores[key]


def infer_gnn0_candidate(adapter, split, group, uid, windows):
    from train_gnn0_dkg_telemetry_adapter import FEATURES as GNN0_FEATURES
    vector = adapter["row_features"]({"target_entity_id": uid, "windows": windows})
    x = torch.tensor(vector, dtype=torch.float32).reshape(1, -1)
    if x.shape[1] != adapter["feature_width"]:
        raise ValueError("GNN0 candidate telemetry vector width mismatch")
    probabilities = []
    for seed in ("1305", "1306", "1307"):
        if split == "train":
            fold = adapter["group_folds"].get((seed, group))
            if fold is None:
                raise ValueError(f"No group-OOF assignment for GNN0 Train group {group}")
            model = adapter["fold"][seed, fold]
        else:
            model = adapter["validation"][seed]
        with torch.no_grad():
            probabilities.append(torch.softmax(model(x), dim=-1)[0].numpy())
    scores = np.mean(np.stack(probabilities), axis=0).astype(np.float32)
    if not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1.0, atol=1e-5):
        raise ValueError("GNN0 candidate class probabilities are invalid")
    return scores


def build_gnn1_data(dataset: Path, classes: list[str], class_scores=None):
    source = json.loads((dataset / "report.json").read_bytes())
    proposals = dataset / "label-review.csv"
    protocol = json.loads((ROOT / "configs/gnn12-sandbox-data-protocol-v1.json").read_text(encoding="utf-8-sig"))
    floors = {split: protocol[f"minimum_pilot_reviewed_groups_per_{split}_cell"] for split in SPLITS}
    approved, source_report = load_approved(dataset, proposals, set(classes), floors, sandbox_proxy=True)
    if source_report["history_sha256"] != source["history_sha256"]:
        raise ValueError("GNN1 history source changed")
    base_data = materialize(approved, source_report, **TELEMETRY)
    class_index = {cls: index for index, cls in enumerate(classes)}
    data = {split: [] for split in SPLITS}
    histories_by_key = {}
    for split in SPLITS:
        pairs = [(item, approval) for item, approval in approved if item["split"] == split]
        if len(pairs) != len(base_data[split]):
            raise ValueError("GNN1 histories and review rows are misaligned")
        for (history, label, group), (item, _) in zip(base_data[split], pairs, strict=True):
            if class_scores is None:
                expanded = add_target_class(history, item["target_entity_class"], class_index)
            else:
                scores = exact_gnn0_scores(class_scores, item["split"], item["group_id"],
                                           item["target_entity_id"], item["target_entity_class"],
                                           item["prediction_time"])
                expanded = add_target_class_scores(history, scores)
            data[split].append((expanded, label, group))
            key = (item["split"], item["group_id"], item["target_entity_id"],
                   item["target_entity_class"], float(item["prediction_time"]),
                   item["source_bundle"], item["source_file"], item["source_sha256"])
            histories_by_key[key] = (history, item)
    return data, histories_by_key, approved, source_report, proposals


def anomaly_inputs_for_root(dataset: Path, item: dict[str, Any], classes: list[str], base_width: int,
                            class_scores=None, gnn0_adapter=None):
    bundle = ROOT / "results" / item["source_bundle"]
    source_path = bundle / item["source_file"]
    if source_path.resolve().parent != bundle.resolve() or sha256(source_path) != item["source_sha256"]:
        raise ValueError("Root candidate source evidence failed checksum verification")
    trace = json.loads(source_path.read_bytes())
    root_uid = trace.get("injection", {}).get("target_uid")
    if not root_uid or trace.get("split") != item["split"] or trace.get("group_id") != item["group_id"]:
        return None
    if root_uid != item["target_entity_id"]:
        return None

    graph = DkgEvidenceGraph(bundle)
    raw_history, metadata, _ = join_phase(
        graph, trace, item["source_file"], item["source_sha256"], "fault"
    )
    if (metadata["target_entity_id"], metadata["target_entity_class"],
            float(metadata["prediction_time"])) != (
        item["target_entity_id"], item["target_entity_class"], float(item["prediction_time"])
    ):
        raise ValueError("Fault history does not align to the exact root proposal")
    base = encode_history(raw_history, ("api_read_seconds",), tuple(
        json.loads((dataset / "report.json").read_bytes())["model_feature_columns"]
    ))
    windows = metadata["windows"]
    if len(base) != len(windows):
        raise ValueError("Expected aligned fault histories and telemetry windows")

    snapshots = []
    node_orders = []
    for frame, window in zip(base, windows, strict=True):
        node_order = list(window["telemetry_by_entity"])
        if len(node_order) != len(frame.node_features):
            raise ValueError("Telemetry node order differs from the verified DKG frame")
        snap = graph.snapshot(split=item["split"], group_id=item["group_id"], as_of=window["cutoff"])
        class_map = {node["entity_id"]: node["entity_class"] for node in snap["nodes"]}
        if any(uid not in class_map for uid in node_order):
            raise ValueError("A telemetry node has no exact class in the cutoff DKG")
        snapshots.append(class_map)
        node_orders.append(node_order)

    available = set.intersection(*(set(order) for order in node_orders))
    candidates = sorted(
        uid for uid in available
        if snapshots[-1].get(uid) in classes
        and all(snapshot.get(uid) == snapshots[-1].get(uid) for snapshot in snapshots)
    )
    if root_uid not in candidates or len(candidates) < 2:
        return None

    import gnn1_precutoff_telemetry as telemetry

    candidate_histories = {}
    candidate_classes = {}
    for uid in candidates:
        cls = snapshots[-1][uid]
        row_by_window = [order.index(uid) for order in node_orders]
        targeted = tuple(
            replace(frame, node_features=frame.node_features[:, :base_width],
                    target_rows=torch.tensor([row], dtype=torch.long))
            for frame, row in zip(base, row_by_window, strict=True)
        )
        candidate_item = {**metadata, "target_entity_id": uid, "target_entity_class": cls}
        expanded = telemetry.augment(targeted, candidate_item, trace)
        expanded = telemetry.augment_authorization(expanded, candidate_item, trace, observed=True)
        expanded = telemetry.augment_consumer(expanded, candidate_item, trace, observed=True)
        expanded = telemetry.augment_route_controller(expanded, candidate_item, trace, observed=True)
        expanded = telemetry.augment_rbac_structure(expanded, candidate_item, trace, observed=True)
        expanded = telemetry.augment_dependency_check(expanded, candidate_item, trace, observed=True)
        expanded = telemetry.augment_joint_probe(expanded, candidate_item, trace, observed=True)
        if class_scores is None:
            candidate_histories[uid] = add_target_class(expanded, cls, {name: i for i, name in enumerate(classes)})
        else:
            scores = infer_gnn0_candidate(gnn0_adapter, item["split"], item["group_id"], uid, windows)
            candidate_histories[uid] = add_target_class_scores(expanded, scores)
        candidate_classes[uid] = cls

    merged = []
    for time_index, base_frame in enumerate(base):
        node_order = node_orders[time_index]
        rows = [node_order.index(uid) for uid in candidates]
        width = candidate_histories[candidates[0]][time_index].node_features.shape[1]
        features = base_frame.node_features.new_zeros((len(node_order), width))
        for uid, row in zip(candidates, rows, strict=True):
            features[row] = candidate_histories[uid][time_index].node_features[row]
        merged.append(replace(base_frame, node_features=features,
                              target_rows=torch.tensor(rows, dtype=torch.long)))

    root_index = candidates.index(root_uid)
    latest_order = node_orders[-1]
    candidate_index = {uid: i for i, uid in enumerate(candidates)}
    old_to_uid = {i: uid for i, uid in enumerate(latest_order)}
    edges = []
    for left, right in base[-1].edge_index.T.tolist():
        left_uid, right_uid = old_to_uid[left], old_to_uid[right]
        if left_uid in candidate_index and right_uid in candidate_index:
            edges.append((candidate_index[left_uid], candidate_index[right_uid]))
    edge_index = (torch.tensor(edges, dtype=torch.long).T.contiguous()
                  if edges else torch.empty((2, 0), dtype=torch.long))
    return {
        "split": item["split"], "group_id": item["group_id"], "root_uid": root_uid,
        "prediction_time": float(item["prediction_time"]),
        "candidate_ids": candidates, "candidate_classes": candidate_classes,
        "candidate_class_scores": ({uid: infer_gnn0_candidate(gnn0_adapter, item["split"], item["group_id"], uid,
                                                               windows)
                                     for uid in candidates} if class_scores is not None else None),
        "root_index": root_index, "gnn1_history": tuple(merged), "edge_index": edge_index,
    }


def score_gnn1_candidates(model, descriptor):
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(descriptor["gnn1_history"])).cpu().numpy().astype(np.float32)
    if len(scores) != len(descriptor["candidate_ids"]) or not np.isfinite(scores).all():
        raise ValueError("GNN1 did not produce one finite score per exact candidate")
    return scores


def make_rank_case(descriptor, anomaly_scores, classes):
    class_index = {cls: index for index, cls in enumerate(classes)}
    ids = descriptor["candidate_ids"]
    onehot = np.zeros((len(ids), len(classes)), dtype=np.float32)
    for row, uid in enumerate(ids):
        onehot[row, class_index[descriptor["candidate_classes"][uid]]] = 1.0
    edges = descriptor["edge_index"].cpu().numpy()
    indegree = np.bincount(edges[1], minlength=len(ids)).astype(np.float32)
    outdegree = np.bincount(edges[0], minlength=len(ids)).astype(np.float32)
    degrees = np.column_stack((indegree, outdegree)) / max(len(ids), 1)
    class_context = onehot if descriptor.get("candidate_class_scores") is None else np.stack(
        [descriptor["candidate_class_scores"][uid] for uid in ids]
    )
    features = np.column_stack((anomaly_scores, class_context, degrees)).astype(np.float32)
    return RankCase(descriptor["group_id"], descriptor["split"], tuple(ids),
                    tuple(descriptor["candidate_classes"][uid] for uid in ids),
                    torch.from_numpy(features), descriptor["edge_index"], descriptor["root_index"])


@dataclass(frozen=True)
class RankCase:
    group_id: str
    split: str
    candidate_ids: tuple[str, ...]
    candidate_classes: tuple[str, ...]
    features: torch.Tensor
    edge_index: torch.Tensor
    root_index: int


class RootGATv2(nn.Module):
    def __init__(self, width: int, hidden: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.ELU())
        self.attention1 = Attention(hidden, 2)
        self.attention2 = Attention(hidden, 2)
        self.head = nn.Linear(hidden, 1)

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.encoder(features)
        x = (x + self.attention1(x, edge_index)) * (2 ** -0.5)
        x = (x + self.attention2(x, edge_index)) * (2 ** -0.5)
        return self.head(x).squeeze(-1)


class RootMLP(nn.Module):
    """Feature-only control with the same listwise objective and no graph edges."""
    def __init__(self, width: int, hidden: int = 32):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.ELU(),
            nn.Dropout(0.1), nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        del edge_index
        return self.scorer(features).squeeze(-1)


class RootCNN(nn.Module):
    """Task-specific CNN ranker over the frozen GNN0 class-score order."""
    def __init__(self, width: int, class_count: int = 26, hidden: int = 32):
        super().__init__()
        if width != class_count + 3:
            raise ValueError("Expected [GNN1 score, ordered GNN0 classes, indegree, outdegree]")
        self.class_count = class_count
        self.convs = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=3, padding=1), nn.ELU(),
            nn.Conv1d(8, 8, kernel_size=3, padding=1), nn.ELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.scorer = nn.Sequential(
            nn.Linear(8 + 3, hidden), nn.LayerNorm(hidden), nn.ELU(),
            nn.Dropout(0.1), nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        del edge_index
        class_vector = features[:, 1:1 + self.class_count].unsqueeze(1)
        cnn_context = self.convs(class_vector)
        other_context = torch.cat((features[:, :1], features[:, -2:]), dim=1)
        return self.scorer(torch.cat((cnn_context, other_context), dim=1)).squeeze(-1)


def ranks_for(model, cases):
    model.eval()
    ranks, rows = [], []
    with torch.no_grad():
        for case in cases:
            scores = model(case.features, case.edge_index).cpu().tolist()
            order = sorted(range(len(scores)), key=lambda idx: (-scores[idx], case.candidate_ids[idx]))
            rank = order.index(case.root_index) + 1
            ranks.append(rank)
            rows.append({"split": case.split, "group_id": case.group_id,
                         "candidate_count": len(case.candidate_ids), "root_rank": rank,
                         "root_entity_id": case.candidate_ids[case.root_index],
                         "top_entity_id": case.candidate_ids[order[0]], "top1_correct": int(rank == 1)})
    return ranks, rows


def rank_metrics(ranks, counts):
    if not ranks:
        return {"incidents": 0, "hit_at_1": 0, "hit_at_3": 0, "hit_at_5": 0, "mrr": 0}
    return {
        "incidents": len(ranks),
        "hit_at_1": float(np.mean(np.asarray(ranks) <= 1)),
        "hit_at_3": float(np.mean(np.asarray(ranks) <= 3)),
        "hit_at_5": float(np.mean(np.asarray(ranks) <= 5)),
        "mrr": float(np.mean(1 / np.asarray(ranks, dtype=np.float64))),
        "mean_candidate_count": float(np.mean(counts)),
    }


def class_prior_baseline(train_cases, validation_cases):
    from collections import Counter
    priors = Counter(case.candidate_classes[case.root_index] for case in train_cases)
    ranks = []
    for case in validation_cases:
        order = sorted(range(len(case.candidate_ids)),
                       key=lambda i: (-priors[case.candidate_classes[i]], case.candidate_ids[i]))
        ranks.append(order.index(case.root_index) + 1)
    return rank_metrics(ranks, [len(case.candidate_ids) for case in validation_cases])


def degree_only_baseline(validation_cases):
    ranks = []
    for case in validation_cases:
        degree_sum = case.features[:, -2:].sum(dim=1).tolist()
        order = sorted(range(len(case.candidate_ids)),
                       key=lambda i: (-float(degree_sum[i]), case.candidate_ids[i]))
        ranks.append(order.index(case.root_index) + 1)
    return rank_metrics(ranks, [len(case.candidate_ids) for case in validation_cases])


def baseline_ranks(cases, *, use_gnn1: bool, descriptors, scores):
    ranks = []
    counts = []
    for case in cases:
        if use_gnn1:
            vector = scores[case.group_id]
            order = sorted(range(len(vector)), key=lambda i: (-float(vector[i]), case.candidate_ids[i]))
            ranks.append(order.index(case.root_index) + 1)
        else:
            # Deterministic random expectation is reported separately; this is the
            # exact top-1 rate from uniform candidate selection.
            ranks.append(1)
        counts.append(len(case.candidate_ids))
    return rank_metrics(ranks, counts)


def train_ranker(train_cases, validation_cases, seeds, epochs, patience, device, out,
                 *, architecture="gatv2", name="root-gatv2"):
    results, prediction_rows, models = {}, [], {}
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model_type = {"gatv2": RootGATv2, "mlp": RootMLP, "cnn": RootCNN}[architecture]
        model = model_type(train_cases[0].features.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        best_mrr, best_epoch, best_state, stale = -1.0, 0, None, 0
        history = []
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = [
                F.cross_entropy(
                    model(case.features.to(device), case.edge_index.to(device)).unsqueeze(0),
                    torch.tensor([case.root_index], dtype=torch.long, device=device),
                )
                for case in train_cases
            ]
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite GNN2 listwise loss")
            loss.backward()
            optimizer.step()
            ranks, _ = ranks_for(model, validation_cases)
            metrics = rank_metrics(ranks, [len(case.candidate_ids) for case in validation_cases])
            history.append({"epoch": epoch, "train_loss": float(loss.detach().cpu()), "validation": metrics})
            if metrics["mrr"] > best_mrr:
                best_mrr, best_epoch = metrics["mrr"], epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= patience:
                break
        if best_state is None:
            raise RuntimeError("GNN2 did not produce a checkpoint")
        model.load_state_dict(best_state)
        path = out / f"{name}-seed{seed}.pt"
        torch.save({"state": best_state, "seed": seed, "best_epoch": best_epoch,
                    "feature_width": train_cases[0].features.shape[1]}, path)
        ranks, rows = ranks_for(model, validation_cases)
        results[str(seed)] = {
            "seed": seed, "architecture": architecture,
            "best_epoch": best_epoch, "epochs": len(history),
            "selection": "highest Validation MRR; proxy development only",
            "validation": rank_metrics(ranks, [len(case.candidate_ids) for case in validation_cases]),
            "history": history, "checkpoint_sha256": sha256(path),
        }
        prediction_rows.extend({"model": name, "seed": seed, **row} for row in rows)
        models[str(seed)] = model
    return results, prediction_rows, models


def run(args):
    if args.output.exists() and not args.resume_existing_output:
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    if args.resume_existing_output and not args.output.exists():
        raise FileNotFoundError(f"Cannot resume; output directory does not exist: {args.output}")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable")

    dataset = args.dataset
    dataset_report = json.loads((dataset / "report.json").read_bytes())
    if dataset_report.get("test_materialized") is not False:
        raise ValueError("Expected a Train/Validation-only DKG cohort")
    classes = sorted(set(dataset_report["classes"]) - {"Host"})
    class_scores, class_score_lineage, gnn0_adapter = load_gnn0_class_scores(
        args.gnn0_scores, classes, dataset_report["history_sha256"]
    )
    data, histories_by_key, approved, source_report, proposals = build_gnn1_data(
        dataset, classes, class_scores=class_scores
    )

    gnn1_run = args.gnn1_run
    gnn1_report = json.loads((gnn1_run / "report.json").read_bytes())
    if (gnn1_report.get("status") != "trained_sandbox_proxy_pilot"
            or gnn1_report.get("history_sha256") != source_report["history_sha256"]
            or gnn1_report.get("review_sha256") != sha256(proposals)
            or gnn1_report.get("classes") != classes
            or gnn1_report.get("class_feature") != "26-way target-entity one-hot on target node only"
            or gnn1_report.get("fixed_positive_weight") != GNN1_POSITIVE_WEIGHT):
        raise ValueError("GNN1 checkpoint run does not match the current 26-class proxy cohort")
    checkpoint_path = None
    if class_scores is None:
        checkpoint_info = gnn1_report["runs"]["gatv2_gru"]
        checkpoint_path = gnn1_run / "gatv2_gru.pt"
        if sha256(checkpoint_path) != checkpoint_info["checkpoint_sha256"]:
            raise ValueError("Frozen GNN1 GATv2+GRU checksum mismatch")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        gnn1 = DynamicEntityAnomalyModel(len(checkpoint["feature_columns"]), use_graph=True).to(device)
        gnn1.load_state_dict(checkpoint["state"])
        model_width = len(checkpoint["feature_columns"])
    else:
        model_width = data["train"][0][0][0].node_features.shape[1]
        gnn1 = DynamicEntityAnomalyModel(model_width, use_graph=True).to(device)
    base_width = len(source_report["model_feature_columns"])

    # Build candidate graphs only from exact fault-phase records whose injected
    # target is present in every pre-cutoff telemetry window.
    descriptors_by_group = {}
    for item, approval in approved:
        if (item["split"] not in SPLITS or approval["proposed_label"] != "fault"
                or approval["label_pointer"] != "/phases/fault/confirmed"):
            continue
        descriptor = anomaly_inputs_for_root(dataset, item, classes, base_width,
                                             class_scores=class_scores, gnn0_adapter=gnn0_adapter)
        if descriptor is None:
            continue
        key = item["split"], item["group_id"]
        if key in descriptors_by_group:
            raise ValueError("Multiple exact injected-root ranking cases in one group")
        descriptors_by_group[key] = descriptor
    if not descriptors_by_group:
        raise ValueError("No exact injected-root candidate graphs could be built")
    if not args.resume_existing_output:
        args.output.mkdir(parents=True, exist_ok=False)

    # Fit group-OOF GNN1 models on Train only, then score every candidate node in
    # each held-out incident graph. Validation uses the frozen all-Train checkpoint.
    folds = group_folds(data["train"], args.oof_folds)
    train_groups = {group for _, _, group in data["train"]}
    score_maps = {}
    fold_metadata = []
    for fold_index, held_out in enumerate(folds):
        fit_groups = train_groups - held_out
        fit = [row for row in data["train"] if row[2] in fit_groups]
        if {label for _, label, _ in fit} != {0.0, 1.0}:
            raise ValueError("A group-OOF GNN1 fit is missing one proxy label")
        torch.manual_seed(SEED)
        rng = random.Random(SEED)
        model = DynamicEntityAnomalyModel(model_width, use_graph=True).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        positive_weight = torch.tensor(GNN1_POSITIVE_WEIGHT, dtype=torch.float32, device=device)
        for _ in range(args.gnn1_epochs):
            fit_epoch(model, optimizer, fit, rng, positive_weight=positive_weight)
        fold_checkpoint_path = args.output / f"gnn1-gatv2-gru-oof-fold{fold_index}.pt"
        torch.save({"state": model.state_dict(), "fold": fold_index,
                    "held_out_groups": sorted(held_out), "fitted_groups": sorted(fit_groups),
                    "feature_width": model_width, "fixed_epochs": args.gnn1_epochs,
                    "gnn0_score_sha256": sha256(args.gnn0_scores) if args.gnn0_scores else None},
                   fold_checkpoint_path)
        for (split, group), descriptor in descriptors_by_group.items():
            if split == "train" and group in held_out:
                score_maps[group] = score_gnn1_candidates(model, descriptor)
        fold_metadata.append({"fold": fold_index, "held_out_groups": len(held_out),
                              "fitted_groups": len(fit_groups), "fixed_epochs": args.gnn1_epochs})

    if class_scores is not None:
        torch.manual_seed(SEED)
        rng = random.Random(SEED)
        gnn1 = DynamicEntityAnomalyModel(model_width, use_graph=True).to(device)
        optimizer = torch.optim.AdamW(gnn1.parameters(), lr=0.001)
        positive_weight = torch.tensor(GNN1_POSITIVE_WEIGHT, dtype=torch.float32, device=device)
        for _ in range(args.gnn1_epochs):
            fit_epoch(gnn1, optimizer, data["train"], rng, positive_weight=positive_weight)
        validation_checkpoint_path = args.output / "gnn1-gatv2-gru-train-only-validation.pt"
        torch.save({"state": gnn1.state_dict(), "fit_groups": sorted(train_groups),
                    "feature_width": model_width, "fixed_epochs": args.gnn1_epochs,
                    "gnn0_score_sha256": sha256(args.gnn0_scores)}, validation_checkpoint_path)
    gnn1.eval()
    for (split, group), descriptor in descriptors_by_group.items():
        if split == "validation":
            score_maps[group] = score_gnn1_candidates(gnn1, descriptor)
    expected_groups = {group for (_, group) in descriptors_by_group}
    if set(score_maps) != expected_groups:
        raise ValueError("Missing or duplicate group-OOF/Validation GNN1 candidate scores")

    cases = [make_rank_case(descriptor, score_maps[group], classes)
             for (_, group), descriptor in sorted(descriptors_by_group.items())]
    train_cases = [case for case in cases if case.split == "train"]
    validation_cases = [case for case in cases if case.split == "validation"]
    if not train_cases or not validation_cases:
        raise ValueError("GNN2 requires non-empty root-ranking Train and Validation groups")
    if {c.group_id for c in train_cases} & {c.group_id for c in validation_cases}:
        raise ValueError("GNN2 Train/Validation groups overlap")

    if class_scores is not None:
        with (args.output / "gnn1-candidate-scores.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = ["split", "group_id", "prediction_time", "candidate_entity_id",
                      "candidate_entity_class", "gnn1_fault_score", "score_policy"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for (split, group), descriptor in sorted(descriptors_by_group.items()):
                policy = ("group_oof" if split == "train" else "train_only_fit_validation")
                for uid, fault_score in zip(descriptor["candidate_ids"], score_maps[group], strict=True):
                    writer.writerow({"split": split, "group_id": group,
                                     "prediction_time": descriptor["prediction_time"],
                                     "candidate_entity_id": uid,
                                     "candidate_entity_class": descriptor["candidate_classes"][uid],
                                     "gnn1_fault_score": float(fault_score), "score_policy": policy})

    def evaluate_saved_rankers(architecture, name):
        model_type = RootGATv2 if architecture == "gatv2" else RootMLP
        results, predictions = {}, []
        for seed in args.seeds:
            checkpoint_path = args.output / f"{name}-seed{seed}.pt"
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            model = model_type(train_cases[0].features.shape[1]).to(device)
            model.load_state_dict(checkpoint["state"])
            ranks, rows = ranks_for(model, validation_cases)
            results[str(seed)] = {
                "seed": seed, "architecture": architecture,
                "best_epoch": int(checkpoint["best_epoch"]), "epochs": int(args.epochs),
                "selection": "highest Validation MRR; proxy development only",
                "validation": rank_metrics(ranks, [len(case.candidate_ids) for case in validation_cases]),
                "checkpoint_sha256": sha256(checkpoint_path),
            }
            predictions.extend({"model": name, "seed": seed, **row} for row in rows)
        return results, predictions

    if args.resume_existing_output:
        results, predictions = evaluate_saved_rankers("gatv2", "root-gatv2")
        mlp_results, mlp_predictions = evaluate_saved_rankers("mlp", "feature-mlp-control")
    else:
        results, predictions, _ = train_ranker(
            train_cases, validation_cases, args.seeds, args.epochs, args.patience, device, args.output,
            architecture="gatv2", name="root-gatv2",
        )
        mlp_results, mlp_predictions, _ = train_ranker(
            train_cases, validation_cases, args.seeds, args.epochs, args.patience, device, args.output,
            architecture="mlp", name="feature-mlp-control",
        )
    random_hit1 = float(np.mean([1 / len(case.candidate_ids) for case in validation_cases]))
    anomaly_only_ranks = []
    for case in validation_cases:
        vector = score_maps[case.group_id]
        order = sorted(range(len(vector)), key=lambda i: (-float(vector[i]), case.candidate_ids[i]))
        anomaly_only_ranks.append(order.index(case.root_index) + 1)
    report = {
        "artifact": "GNN2 DKG 26-class injected-root ranking pilot",
        "status": "WEAK-DEVELOPMENT-ONLY",
        "training_authorized": False,
        "label_status": "sandbox injection target proxy; pending independent causal review",
        "root_label_policy": "exact trace injection.target_uid; not a verified production RCA label",
        "candidate_policy": "all exact 26-class DKG entities with telemetry in every fault-history window",
        "graph_policy": "cutoff-scoped observed DKG topology; edges are not independently adjudicated causal edges",
        "gnn1_source": {
            "run": args.output.as_posix() if class_scores is not None else gnn1_run.as_posix(),
            "model": ("GATv2+GRU with all observed telemetry and cutoff-matched GNN0 class probabilities"
                      if class_scores is not None else
                      "GATv2+GRU with all observed telemetry and target-class one-hot"),
            "checkpoint_sha256": sha256(checkpoint_path) if checkpoint_path else None,
            "fit_policy": "new Train-only proxy fit with fixed epochs" if class_scores is not None else "frozen verified GNN1 checkpoint",
            "train_score_policy": "group-OOF over Train groups",
            "validation_score_policy": "frozen GNN1 model fitted on all Train groups",
            "folds": fold_metadata, "fixed_epochs": args.gnn1_epochs,
            "oof_checkpoint_sha256": [sha256(args.output / f"gnn1-gatv2-gru-oof-fold{i}.pt")
                                      for i in range(args.oof_folds)] if class_scores is not None else None,
            "validation_checkpoint_sha256": (sha256(args.output / "gnn1-gatv2-gru-train-only-validation.pt")
                                             if class_scores is not None else None),
            "candidate_score_file_sha256": (sha256(args.output / "gnn1-candidate-scores.csv")
                                            if class_scores is not None else None),
        },
        "gnn0_source": ({
            "run": args.gnn0_scores.parent.as_posix(),
            "report_sha256": sha256(args.gnn0_scores.parent / "report.json"),
            "score_file_sha256": sha256(args.gnn0_scores),
            "feature": "26-way class probability vector on each exact DKG target/candidate node",
            "train_policy": "OOF by DKG group, averaged across 3 seeds",
            "validation_policy": "Train-only fit, averaged across 3 seeds",
            "candidate_policy": "direct inference from each exact candidate UID's three telemetry windows already available before the ranking cutoff",
            "cutoff_safe_gnn1_training_score_keys": len(class_score_lineage),
        } if class_scores is not None else None),
        "test_materialized": False,
        "records_by_split": {split: len([c for c in cases if c.split == split]) for split in SPLITS},
        "candidate_count_mean_by_split": {
            split: float(np.mean([len(c.candidate_ids) for c in cases if c.split == split]))
            for split in SPLITS
        },
        "random_validation_hit_at_1": random_hit1,
        "class_prior_validation": class_prior_baseline(train_cases, validation_cases),
        "degree_only_validation": degree_only_baseline(validation_cases),
        "gnn1_anomaly_only_validation": rank_metrics(
            anomaly_only_ranks, [len(c.candidate_ids) for c in validation_cases]
        ),
        "gnn2_validation_by_seed": results,
        "feature_only_mlp_control_by_seed": mlp_results,
        "source_sha256": {
            "dataset_report": sha256(dataset / "report.json"),
            "entity_histories": sha256(dataset / "entity-histories.jsonl"),
            "label_review": sha256(proposals),
            "gnn1_report": sha256(gnn1_run / "report.json"),
            "gnn1_checkpoint": sha256(checkpoint_path) if checkpoint_path else
                              sha256(args.output / "gnn1-gatv2-gru-train-only-validation.pt"),
        },
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    torch.save({
        split: [{"group_id": case.group_id, "candidate_ids": case.candidate_ids,
                 "candidate_classes": case.candidate_classes, "features": case.features,
                 "edge_index": case.edge_index, "root_index": case.root_index}
                for case in cases if case.split == split]
        for split in SPLITS
    }, args.output / "rank-cases.pt")
    with (args.output / "validation-predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        all_predictions = predictions + mlp_predictions
        writer = csv.DictWriter(stream, fieldnames=list(all_predictions[0]))
        writer.writeheader()
        writer.writerows(all_predictions)
    print(json.dumps({
        "status": report["status"], "cases": report["records_by_split"],
        "candidate_count_mean_by_split": report["candidate_count_mean_by_split"],
        "random_validation_hit_at_1": random_hit1,
        "gnn1_anomaly_only_validation": report["gnn1_anomaly_only_validation"],
        "class_prior_validation": report["class_prior_validation"],
        "degree_only_validation": report["degree_only_validation"],
        "feature_only_mlp_control_by_seed": {
            seed: {"best_epoch": value["best_epoch"], **value["validation"]}
            for seed, value in mlp_results.items()
        },
        "gnn2_validation_by_seed": {
            seed: {"best_epoch": value["best_epoch"], **value["validation"]}
            for seed, value in results.items()
        },
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "results/gnn1-v8-joint-telemetry-histories-v15")
    parser.add_argument("--gnn1-run", type=Path,
                        default=ROOT / "results/gnn1-v15-dkg-26-class-context-all-telemetry-pilot-v1")
    parser.add_argument("--gnn0-scores", type=Path, default=None,
                        help="Optional exact-identity GNN0 DKG score CSV; retrains GNN1 using these OOF class probabilities.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-existing-output", action="store_true",
                        help="Rebuild the deterministic evaluation cases and finalize already-saved GNN2 checkpoints without retraining them.")
    parser.add_argument("--oof-folds", type=int, default=3)
    parser.add_argument("--gnn1-epochs", type=int, default=GNN1_EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1305, 1306, 1307])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.oof_folds < 2 or args.gnn1_epochs < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("Folds, epochs, and patience must be positive")
    run(args)


if __name__ == "__main__":
    main()
