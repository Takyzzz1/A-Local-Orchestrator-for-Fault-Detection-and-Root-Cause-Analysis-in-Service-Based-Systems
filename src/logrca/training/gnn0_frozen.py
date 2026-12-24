"""Train fixed-ontology LogRCA models using bounded two-hop minibatches."""

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump
from logrca.training.gnn0_gatv2 import GATv2, SEED

VARIANTS = {
    "mlp_multimodal": ("mlp", "all", "ce"),
    "gatv2_numeric": ("gatv2", "numeric", "ce"),
    "gatv2_text": ("gatv2", "text", "ce"),
    "gatv2_graph": ("gatv2", "structural", "ce"),
    "gatv2_multimodal": ("gatv2", "all", "ce"),
    "gatv2_weighted": ("gatv2", "all", "weighted"),
    "gatv2_focal": ("gatv2", "all", "focal"),
    "mask_only": ("mlp", "masks", "ce"),
}
MODALITIES = ("numeric", "text", "structural", "temporal", "masks")
PATIENCE = 15


class Attention(GATv2):
    """Reuse GATv2 attention with a hidden-state output."""

    def __init__(self, hidden, heads):
        super().__init__(hidden, hidden, heads=heads, channels=hidden // heads)
        self.classifier = nn.Identity()


class Classifier(nn.Module):
    def __init__(self, width, hidden, heads, use_graph):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.ELU())
        self.attention = nn.ModuleList(
            [Attention(hidden, heads), Attention(hidden, heads)] if use_graph else []
        )
        self.head = nn.Linear(hidden, 71)

    def forward(self, x, edges):
        x = self.encoder(x)
        for layer in self.attention:
            x = layer(x, edges)
        return self.head(x)

    def probabilities(self, x, edges):
        return self(x, edges).softmax(dim=-1)


class FusionClassifier(Classifier):
    def __init__(self, width, hidden, heads, architecture):
        super().__init__(width, hidden, heads, True)
        self.architecture = architecture
        if architecture == "encoder":
            self.encoder = nn.Sequential(
                nn.Linear(width, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
        if architecture in {"dense", "gated"}:
            self.parallel = nn.Sequential(
                nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden)
            )
            self.fusion = nn.Linear(2 * hidden, hidden)

    def forward(self, x, edges):
        h = self.encoder(x)
        for layer in self.attention:
            z = layer(h, edges)
            h = (h + z) * 0.70710678 if self.architecture == "residual" else z
        if self.architecture in {"dense", "gated"}:
            p = self.parallel(x)
            fused = self.fusion(torch.cat((h, p), dim=-1))
            if self.architecture == "gated":
                weight = fused.sigmoid()
                h = weight * h + (1 - weight) * p
            else:
                h = F.gelu(fused)
        return self.head(h)


def create_classifier(width, hidden, heads, arch):
    if arch in {"mlp", "gatv2"}:
        return Classifier(width, hidden, heads, arch == "gatv2")
    return FusionClassifier(width, hidden, heads, arch)


OPTIMIZATION = {
    "gatv2_control": ("gatv2", "all", "ce"),
    "residual": ("residual", "all", "ce"),
    "encoder": ("encoder", "all", "ce"),
    "dense": ("dense", "all", "ce"),
    "gated": ("gated", "all", "ce"),
    "gated_adjusted": ("gated", "all", "adjusted"),
}


def summarize(matrix, classes):
    matrix = np.asarray(matrix)
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    diag = matrix.diagonal()
    recall = diag / np.maximum(support, 1)
    precision = diag / np.maximum(predicted, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    included = support > 0
    return dict(
        accuracy=float(diag.sum() / max(1, support.sum())),
        macro_precision=float(precision[included].mean()),
        macro_recall=float(recall[included].mean()),
        macro_f1=float(f1[included].mean()),
        macro_f1_fixed71=float(f1.mean()),
        evaluated_classes=int(included.sum()),
        confusion_matrix=matrix.tolist(),
        per_class={
            name: dict(
                support=int(support[i]),
                predicted=int(predicted[i]),
                precision=float(precision[i]) if included[i] else None,
                recall=float(recall[i]) if included[i] else None,
                f1=float(f1[i]) if included[i] else None,
            )
            for i, name in enumerate(classes)
        },
    )


def graph_arrays(data, n, split):
    table = pq.read_table(data / "adjacency.parquet", columns=["source_index", "target_index"])
    a, b = (table[key].to_numpy() for key in table.column_names)
    if np.any(split[a] != split[b]):
        raise ValueError("adjacency crosses development splits")
    pairs = np.unique(np.column_stack((np.r_[a, b], np.r_[b, a])), axis=0)
    degree = np.bincount(pairs[:, 0], minlength=n)
    offsets = np.r_[0, degree.cumsum()]
    return pairs, offsets, degree


def minibatch(seed_nodes, pairs, offsets, degree, rng, fanout=6):
    frontier = seed_nodes
    incoming = []
    for _ in range(2):
        active = frontier[degree[frontier] > 0]
        if not len(active):
            break
        width = np.minimum(degree[active], fanout)
        small = degree[active] <= fanout
        take = np.arange(fanout) < width[:, None]
        choices = np.tile(np.arange(fanout), (len(active), 1))
        large = np.flatnonzero(~small)
        for i in large:
            choices[i] = rng.choice(degree[active[i]], fanout, replace=False)
        found = pairs[(offsets[active, None] + choices)[take], 1]
        incoming.append(np.column_stack((found, np.repeat(active, width))))
        frontier = np.unique(found)
    if incoming:
        edges = np.unique(np.concatenate(incoming), axis=0)
        all_ids = np.unique(np.r_[seed_nodes, edges.ravel()])
        local = np.searchsorted(all_ids, edges).T
    else:
        all_ids = np.unique(seed_nodes)
        local = np.empty((2, 0), dtype=np.int64)
    return all_ids, np.searchsorted(all_ids, seed_nodes), local


def execute(data, output, epochs, variant=None, resume=None, optimize=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mapping = json.loads((data / "class-mapping.json").read_text())
    classes = sorted(mapping, key=mapping.get)
    if len(classes) != 71 or sorted(mapping.values()) != list(range(71)):
        raise ValueError("mapping must contain precisely 71 contiguous classes")
    table = pq.read_table(
        data / "nodes.parquet", columns=["class_id", "split", "feature_available"]
    )
    all_y = table["class_id"].to_numpy()
    split = np.asarray(table["split"].to_pylist())
    usable = np.array(table["feature_available"].to_pylist())
    if set(split) != {"train", "validation"}:
        raise ValueError("only development rows are permitted")
    train = np.flatnonzero((split == "train") & usable)
    val = np.flatnonzero((split == "validation") & usable)
    pairs, offsets, degree = graph_arrays(data, len(split), split)
    val_nodes = np.flatnonzero(split == "validation")
    val_pairs = pairs[split[pairs[:, 0]] == "validation"]
    val_edges = torch.as_tensor(np.searchsorted(val_nodes, val_pairs).T, device=device)
    val_target = torch.as_tensor(all_y[val], device=device)
    val_local = torch.as_tensor(np.searchsorted(val_nodes, val), device=device)
    extra = None
    if optimize and variant == "evidence":
        evidence = output.parent / "logrca-frozen-evidence-v2" / "measurement-view.npz"
        with np.load(evidence) as side:
            ids = pq.read_table(data / "nodes.parquet", columns=["entity_id"])[
                "entity_id"
            ].to_pylist()
            if side["entity_ids"].tolist() != ids:
                raise ValueError("measurement sidecar node order mismatch")
            extra = {k: side[k].copy() for k in ("values", "observed")}
        usable |= extra["observed"].any(1)
        train = np.flatnonzero((split == "train") & usable)
    pools = [train[all_y[train] == index] for index in range(71)]
    sampling = np.array([min(len(ids), max(1, int(12 * math.sqrt(len(ids))))) for ids in pools])
    cap = 4096
    if sampling.sum() > cap:
        sampling = np.where(
            sampling > 0, np.maximum(1, (sampling * cap / sampling.sum()).astype(int)), 0
        )
    weights = torch.tensor(
        [max(1, count) ** -0.5 if count else 0 for count in sampling],
        dtype=torch.float32,
        device=device,
    )
    target_train = np.bincount(all_y[train], minlength=71)
    target_val = np.bincount(all_y[val], minlength=71)
    dump(
        output / "protocol.json",
        dict(
            seed=SEED,
            device=str(device),
            classes=classes,
            test="locked",
            max_epochs=epochs,
            patience=PATIENCE,
            sampling_per_epoch=sampling.tolist(),
            train_support=target_train.tolist(),
            validation_support=target_val.tolist(),
            train_without_features=int(((split == "train") & ~usable).sum()),
            validation_without_features=int(((split == "validation") & ~usable).sum()),
            epoch_budget="same unique class-balanced seeds for each experiment",
            macro_f1="validation classes with valid feature support; fixed-71 macro F1 also recorded",
            batch_size=512,
            fanout=[6, 6],
            gradient_clip=1.0,
        ),
    )
    with np.load(data / "features.npz") as archive:
        features = {k: archive[k].astype(np.float32) for k in MODALITIES}

    def run(name, spec, lr, hidden, heads, limit, previous=None, seed=SEED):
        torch.manual_seed(seed)
        arch, modality, objective = spec
        has_graph = arch != "mlp"
        fields = MODALITIES if modality == "all" else (modality,)
        raw = np.column_stack([features[k] for k in fields])
        if extra is not None:
            raw = np.column_stack((raw, extra["values"], extra["observed"])).astype(np.float32)
        center = raw[train].mean(0)
        scale = raw[train].std(0).clip(min=0.05)
        x = torch.from_numpy(np.clip((raw - center) / scale, -10, 10))
        val_x = x[val_nodes].to(device)
        model = create_classifier(x.shape[1], hidden, heads, arch).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)
        empty = torch.empty((2, 0), dtype=torch.long, device=device)
        start, best, best_epoch, steps, history = 1, -1.0, 0, 0, []
        if previous:
            state = torch.load(previous, map_location=device, weights_only=True)
            if (
                state["config"]["variant"] != name
                or state["classes"] != classes
                or state["config"]["input_manifest"] != (data / "manifest.json").read_text()
            ):
                raise ValueError("resume artifact differs in variant or dataset")
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["torch_rng"].cpu())
            history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
            start, steps = state["epoch"] + 1, state["optimizer_steps"]
            if limit < start:
                raise ValueError("resume epoch limit must exceed the saved epoch")
            import shutil

            for suffix in ("best.pt", "validation.json"):
                saved = previous.with_name(f"{name}-{suffix}")
                if not saved.is_file():
                    raise FileNotFoundError(saved)
                shutil.copyfile(saved, output / saved.name)
        conf = dict(
            variant=name,
            hidden=hidden,
            heads=heads,
            learning_rate=lr,
            objective=objective,
            modalities=fields,
            width=x.shape[1],
            architecture=arch,
            uses_adjacency=has_graph,
            input_manifest=(data / "manifest.json").read_text(),
            measurement_sidecar=extra is not None,
        )
        for epoch in range(start, limit + 1):
            rng = np.random.default_rng(seed + epoch)
            seeds = np.concatenate(
                [
                    rng.choice(ids, sample, replace=False)
                    for ids, sample in zip(pools, sampling)
                    if sample
                ]
            )
            rng.shuffle(seeds)
            model.train()
            total, count = 0.0, 0
            for batch in np.array_split(seeds, math.ceil(len(seeds) / 512)):
                opt.zero_grad(set_to_none=True)
                if has_graph:
                    ids, select, edges = minibatch(batch, pairs, offsets, degree, rng)
                    logits = model(x[ids].to(device), torch.as_tensor(edges, device=device))[select]
                else:
                    logits = model(x[batch].to(device), empty)
                targets = torch.as_tensor(all_y[batch], device=device)
                adjustment = torch.as_tensor(
                    np.log(np.maximum(sampling, 1)), dtype=logits.dtype, device=device
                )
                adjusted = logits + 0.5 * adjustment if objective == "adjusted" else logits
                losses = F.cross_entropy(adjusted, targets, reduction="none")
                if objective == "weighted":
                    w = weights[targets]
                    loss = (losses * w).sum() / w.sum()
                elif objective == "focal":
                    loss = ((1 - torch.exp(-losses)).square() * losses).mean()
                else:
                    loss = losses.mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("loss non-finite")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += float(loss.detach()) * len(batch)
                count += len(batch)
                steps += 1
            model.eval()
            with torch.no_grad():
                logits = model(val_x, val_edges if has_graph else empty)[val_local]
                vloss = float(F.cross_entropy(logits, val_target))
                prediction = logits.argmax(dim=-1)
                matrix = torch.bincount(
                    (val_target * 71 + prediction).cpu(), minlength=71**2
                ).reshape(71, 71)
            report = summarize(matrix.numpy(), classes)
            score = report["macro_f1"]
            history.append(
                dict(
                    epoch=epoch,
                    steps=steps,
                    train_loss=total / count,
                    validation_loss=vloss,
                    lr=opt.param_groups[0]["lr"],
                    **{
                        k: v
                        for k, v in report.items()
                        if k not in ("confusion_matrix", "per_class")
                    },
                )
            )
            sched.step(score)
            improved = score > best
            if improved:
                best, best_epoch = score, epoch
            payload = dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                epoch=epoch,
                optimizer_steps=steps,
                seed=seed,
                classes=classes,
                config=conf,
                center=torch.from_numpy(center),
                scale=torch.from_numpy(scale),
                history=history,
                best=best,
                best_epoch=best_epoch,
                torch_rng=torch.get_rng_state(),
            )
            if improved:
                save_atomic(output / f"{name}-best.pt", payload)
                if optimize:
                    for subset, selector in (
                        ("isolated", degree[val] == 0),
                        ("connected", degree[val] > 0),
                    ):
                        mask = torch.as_tensor(selector, device=device)
                        submatrix = torch.bincount(
                            (val_target[mask] * 71 + prediction[mask]).cpu(), minlength=71**2
                        ).reshape(71, 71)
                        dump(output / f"{name}-{subset}.json", summarize(submatrix, classes))
                dump(output / f"{name}-validation.json", report)
            save_atomic(output / f"{name}-resume.pt", payload)
            if epoch == 1 or epoch % 5 == 0:
                print(
                    f"{name} epoch {epoch} | buoc {steps} | F1 Validation {score:.4f}", flush=True
                )
            if epoch - best_epoch >= PATIENCE:
                break
        dump(output / f"{name}-history.json", history)
        return dict(
            best_f1=best,
            best_epoch=best_epoch,
            epochs_completed=history[-1]["epoch"],
            steps=steps,
            stop="early_stopping"
            if history[-1]["epoch"] - best_epoch >= PATIENCE
            else "epoch_budget",
        )

    if optimize and variant == "evidence":
        summary = {}
        for seed in (1305, 1306):
            key = f"encoder_evidence_seed{seed}"
            summary[key] = run(key, OPTIMIZATION["encoder"], 0.001, 128, 8, epochs, seed=seed)
    elif optimize:
        summary = {}
        for label, spec in OPTIMIZATION.items():
            summary[label] = run(label, spec, 0.001, 128, 8, epochs)
            dump(output / "comparison.json", summary)
        winner = max(summary, key=lambda name: summary[name]["best_f1"])
        for label in dict.fromkeys(("gatv2_control", winner)):
            key = f"{label}_seed1306"
            summary[key] = run(key, OPTIMIZATION[label], 0.001, 128, 8, epochs, seed=1306)
            dump(output / "comparison.json", summary)
    elif resume:
        if variant not in VARIANTS:
            raise ValueError("resume requires a named comparison variant")
        state = torch.load(resume, map_location="cpu", weights_only=True)
        cfg = state["config"]
        summary = {
            variant: run(
                variant,
                VARIANTS[variant],
                cfg["learning_rate"],
                cfg["hidden"],
                cfg["heads"],
                epochs,
                resume,
            )
        }
    elif variant:
        summary = {variant: run(variant, VARIANTS[variant], 0.0003, 32, 2, epochs)}
    else:
        candidates = [(0.0001, 32, 2), (0.0003, 64, 4), (0.001, 128, 8)]
        trials = []
        for i, config in enumerate(candidates):
            result = run(f"search_{i + 1}", VARIANTS["gatv2_multimodal"], *config, min(8, epochs))
            trials.append(dict(config=config, **result))
        choice = max(trials, key=lambda row: row["best_f1"])["config"]
        dump(output / "search.json", dict(trials=trials, chosen=choice))
        summary = {}
        ordered = [
            "gatv2_multimodal",
            "gatv2_weighted",
            "gatv2_focal",
            "mlp_multimodal",
            "gatv2_numeric",
            "gatv2_text",
            "gatv2_graph",
            "mask_only",
        ]
        for name in ordered:
            summary[name] = run(name, VARIANTS[name], *choice, epochs)
            dump(output / "comparison.json", summary)
    dump(output / "comparison.json", summary)


def save_atomic(path: Path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
