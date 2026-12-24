"""Development training with a native PyTorch GATv2 and locked source holdout."""

import copy
import hashlib
import json
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import connectivity, dump

SEED = 1305
MODEL_NUMERIC_FIELDS = {
    "capacity_cpu",
    "capacity_memory",
    "cpu",
    "cpu_request_cores",
    "disk_request",
    "duration_seconds",
    "elapsed_ns",
    "error",
    "hits_delta",
    "latency-50",
    "latency-90",
    "mem",
    "memory_request",
    "misses_delta",
    "payload_bytes",
    "pending",
    "response_bytes",
    "rss_bytes",
    "status",
    "workload",
}


class GATv2(nn.Module):
    """One multi-head GATv2 layer with a residual node projection."""

    def __init__(self, width, classes, heads=2, channels=16):
        super().__init__()
        self.heads = heads
        self.channels = channels
        hidden = heads * channels
        self.left = nn.Linear(width, hidden)
        self.right = nn.Linear(width, hidden)
        self.attention = nn.Parameter(torch.empty(heads, channels))
        nn.init.xavier_uniform_(self.attention)
        self.normalization = nn.LayerNorm(hidden)
        self.classifier = nn.Linear(hidden, classes)

    def forward(self, x, edge):
        source, target = edge
        left = self.left(x).view(-1, self.heads, self.channels)
        right = self.right(x).view_as(left)
        score = (F.leaky_relu(left[source] + right[target], 0.2) * self.attention).sum(-1)
        destination = target[:, None].expand_as(score)
        max_score = score.new_full((len(x), self.heads), -torch.inf)
        max_score.scatter_reduce_(0, destination, score.detach(), reduce="amax")
        exp = (score - max_score[target]).exp()
        denominator = torch.zeros_like(max_score).scatter_add_(0, destination, exp)
        attention = F.dropout(exp / denominator[target], 0.1, self.training)
        messages = attention[..., None] * left[source]
        output = torch.zeros_like(left).index_add_(0, target, messages)
        hidden = F.elu(self.normalization((output + right).flatten(1)))
        return self.classifier(F.dropout(hidden, 0.2, self.training))


class MLP(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 32),
            nn.LayerNorm(32),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(32, classes),
        )

    def forward(self, x, edge):
        return self.layers(x)


def metrics(logits, y, classes):
    n = len(classes)
    prediction = logits.argmax(1)
    matrix = torch.bincount((y * n + prediction).cpu(), minlength=n * n).reshape(n, n)
    support = matrix.sum(1)
    recall = matrix.diag() / support.clamp(min=1)
    precision = matrix.diag() / matrix.sum(0).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    scored = support > 0
    return dict(
        accuracy=float(matrix.diag().sum() / max(int(support.sum()), 1)),
        macro_precision=float(precision[scored].mean()),
        macro_recall=float(recall[scored].mean()),
        macro_f1=float(f1[scored].mean()),
        per_class={
            name: dict(support=int(support[i]), recall=float(recall[i]))
            for i, name in enumerate(classes)
        },
        confusion_matrix=matrix.tolist(),
        n=int(support.sum()),
    )


def partitions(nodes):
    split = []
    for row in nodes:
        partition = row["split"]
        if row["source"] == "re2":
            if partition == "validation":
                partition = "source_holdout"
            elif hashlib.sha256(row["group_id"].encode()).digest()[1] < 51:
                partition = "validation"
        split.append(partition)
    return np.asarray(split)


def train(data, output, epochs=35):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graph = json.loads((data / "graph.json").read_text(encoding="utf-8"))
    nodes = pq.read_table(data / "nodes.parquet").to_pylist()
    split = partitions(nodes)
    with np.load(data / "features.npz") as archive:
        features = {key: archive[key] for key in archive.files}
    field_index = [
        i
        for i, k in enumerate(graph["numeric_fields"])
        if k in MODEL_NUMERIC_FIELDS or k.endswith(".elapsed_ns")
    ]
    timing_masks = list(range(len(graph["numeric_fields"]), features["masks"].shape[1]))
    features["numeric"] = features["numeric"][:, field_index]
    features["masks"] = features["masks"][:, field_index + timing_masks]
    numeric_fields = [graph["numeric_fields"][i] for i in field_index]
    available = features["masks"].any(1) | features["text"].any(1) | features["structural"].any(1)
    targets = np.asarray([r["target"] for r in nodes])
    classes = [
        name
        for name in graph["eligible_classes"]
        if all(
            np.count_nonzero((targets == name) & (split == stage) & available) >= minimum
            for stage, minimum in (("train", 3), ("validation", 2))
        )
    ]
    if len(classes) < 3:
        raise ValueError("fewer than three supported classes for development")
    class_id = {name: i for i, name in enumerate(classes)}
    y = np.asarray([class_id.get(name, -1) for name in targets])
    edges = pq.read_table(data / "adjacency.parquet", columns=["source_index", "target_index"])
    undirected = np.unique(
        np.sort(
            np.column_stack([edges[c].to_numpy() for c in ("source_index", "target_index")]), axis=1
        ),
        axis=0,
    )
    if np.any(split[undirected[:, 0]] != split[undirected[:, 1]]):
        raise ValueError("edge crosses an effective training partition")
    stages = {}
    graph_stats = {}
    for part in ("train", "validation", "source_holdout"):
        ids = np.flatnonzero(split == part)
        relocated = np.full(len(nodes), -1, dtype=np.int64)
        relocated[ids] = np.arange(len(ids))
        pairs = relocated[undirected[split[undirected[:, 0]] == part]]
        graph_stats[part] = connectivity(len(ids), pairs)
        loops = np.arange(len(ids))
        edge = np.column_stack(
            (
                np.concatenate((pairs[:, 0], pairs[:, 1], loops)),
                np.concatenate((pairs[:, 1], pairs[:, 0], loops)),
            )
        ).T.copy()
        chosen = (y[ids] >= 0) & available[ids]
        stages[part] = dict(
            ids=ids,
            edge=torch.as_tensor(edge, device=device),
            y=torch.as_tensor(y[ids], device=device),
            chosen=torch.as_tensor(chosen, device=device),
        )
    dump(
        output / "protocol.json",
        dict(
            classes=classes,
            device=str(device),
            seed=SEED,
            epochs=epochs,
            numeric_fields=numeric_fields,
            connectivity=graph_stats,
            test_access="disabled",
            source_holdout="RCAEval RE2 Train Ticket; never used for tuning",
            validation="V3 Validation plus deterministic ~20% of Online Boutique trace groups",
            stages={
                part: dict(
                    nodes=len(s["ids"]),
                    labeled=int(s["chosen"].sum()),
                    labels=dict(Counter(targets[s["ids"]][s["chosen"].cpu().numpy()])),
                )
                for part, s in stages.items()
            },
            dataset_manifest_sha256=hashlib.sha256(
                (data / "manifest.json").read_bytes()
            ).hexdigest(),
            graph_message_policy="undirected evidence edge projection; self terms are model operations",
            cap_per_class_per_epoch=4096,
            weighting="inverse square root capped class support",
        ),
    )

    def array(*names):
        return np.column_stack([features[name] for name in names]).astype(np.float32)

    variants = [
        ("mask_only", MLP, ("masks",)),
        ("numeric_without_masks", MLP, ("numeric",)),
        ("text_only", MLP, ("text",)),
        ("graph_only", GATv2, ("structural",)),
        ("mlp_multimodal", MLP, ("numeric", "text", "temporal", "masks", "structural")),
        ("gatv2_multimodal", GATv2, ("numeric", "text", "temporal", "masks", "structural")),
    ]
    training = stages["train"]
    validation = stages["validation"]
    holdout = stages["source_holdout"]
    by_class = [
        np.flatnonzero(((training["y"] == i) & training["chosen"]).cpu())
        for i in range(len(classes))
    ]
    weights = torch.tensor(
        [min(len(ids), 4096) ** -0.5 for ids in by_class], dtype=torch.float32, device=device
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    summaries = {}
    for name, architecture, feature_names in variants:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        feat = array(*feature_names)
        if name == "numeric_without_masks":
            present = features["masks"][:, : feat.shape[1]]
            train_ids = training["ids"]
            impute_rng = np.random.default_rng(SEED)
            for column in range(feat.shape[1]):
                donors = feat[train_ids[present[train_ids, column]], column]
                missing = ~present[:, column]
                if len(donors):
                    feat[missing, column] = impute_rng.choice(donors, int(missing.sum()))
        center = feat[training["ids"]].mean(0)
        scale = feat[training["ids"]].std(0).clip(min=0.05)
        feat = np.clip((feat - center) / scale, -10, 10)
        for stage in stages.values():
            stage["x"] = torch.as_tensor(feat[stage["ids"]], device=device)
        model = architecture(feat.shape[1], len(classes)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=4
        )
        best, best_epoch, history, best_state = -1.0, 0, [], None
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            selected = np.concatenate(
                [rng.choice(ids, min(len(ids), 4096), replace=False) for ids in by_class]
            )
            selected = torch.as_tensor(selected, device=device)
            logits = model(training["x"], training["edge"])
            loss = criterion(logits[selected], training["y"][selected])
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                mask = validation["chosen"]
                valid_logits = model(validation["x"], validation["edge"])[mask]
                valid_loss = criterion(valid_logits, validation["y"][mask])
                evaluated = metrics(valid_logits, validation["y"][mask], classes)
            score = evaluated["macro_f1"]
            history.append(
                dict(
                    epoch=epoch,
                    optimizer_steps=epoch,
                    loss=float(loss.detach()),
                    validation_loss=float(valid_loss),
                    lr=optimizer.param_groups[0]["lr"],
                    **evaluated,
                )
            )
            scheduler.step(score)
            if score > best:
                best, best_epoch = score, epoch
                best_state = copy.deepcopy(model.state_dict())
                if architecture is GATv2:
                    torch.save(
                        dict(
                            model=best_state,
                            optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(),
                            epoch=epoch,
                            optimizer_steps=epoch,
                            classes=classes,
                            architecture=architecture.__name__,
                            width=feat.shape[1],
                            feature_names=feature_names,
                            numeric_fields=numeric_fields,
                            normalization={
                                "center": torch.from_numpy(center),
                                "scale": torch.from_numpy(scale),
                            },
                            seed=SEED,
                        ),
                        output / f"{name}.pt",
                    )
            if epoch - best_epoch >= 9:
                break
        model.load_state_dict(best_state)
        with torch.no_grad():
            keep = holdout["chosen"]
            source_metrics = metrics(
                model(holdout["x"], holdout["edge"])[keep], holdout["y"][keep], classes
            )
        dump(output / f"{name}-history.json", history)
        summaries[name] = dict(
            best_epoch=best_epoch,
            optimizer_steps=len(history),
            validation=history[best_epoch - 1],
            source_holdout=source_metrics,
        )
        dump(output / "metrics.json", summaries)
        print(f"{name}: {len(history)} buoc; F1 Validation {best:.4f}", flush=True)
