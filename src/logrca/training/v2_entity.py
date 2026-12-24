"""Development-only multimodal entity model and causal context for RCA."""

import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump
from logrca.training.gnn0_frozen import (
    Attention,
    MODALITIES,
    graph_arrays,
    minibatch,
    save_atomic,
    summarize,
)

SEEDS = (1305, 1306, 1307)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class EntityModel(nn.Module):
    def __init__(self, widths, hidden=64):
        super().__init__()
        self.widths = widths
        self.encoders = nn.ModuleList(
            nn.Sequential(nn.Linear(w, 16), nn.LayerNorm(16), nn.GELU()) for w in widths
        )
        self.project = nn.Linear(16 * len(widths), hidden)
        self.layers = nn.ModuleList(Attention(hidden, 4) for _ in range(2))
        self.head = nn.Linear(hidden, 71)

    def encode(self, x, edges):
        h = self.project(
            torch.cat(
                [module(part) for module, part in zip(self.encoders, x.split(self.widths, dim=-1))],
                dim=-1,
            )
        )
        for layer in self.layers:
            h = (h + layer(h, edges)) * 0.70710678
        return h

    def forward(self, x, edges):
        return self.head(self.encode(x, edges))


def graph_subset(pairs, keep):
    selected = pairs[keep[pairs].all(1)]
    degree = np.bincount(selected[:, 0], minlength=len(keep))
    return selected, np.r_[0, degree.cumsum()], degree


def values(root, data):
    path = root / "results/logrca-frozen-evidence-v2/measurement-view.npz"
    with np.load(data / "features.npz") as f, np.load(path) as evidence:
        table = pq.read_table(
            data / "nodes.parquet",
            columns=[
                "entity_id",
                "class_id",
                "split",
                "source",
                "group_id",
                "feature_available",
                "independent_identity",
                "representation",
            ],
        )
        assert evidence["entity_ids"].tolist() == table["entity_id"].to_pylist()
        dims = [f[k].shape[1] for k in MODALITIES]
        extra = np.column_stack([evidence["values"], evidence["observed"]])
        x = np.column_stack([*[f[k] for k in MODALITIES], extra]).astype(np.float32)
        present = np.asarray(table["feature_available"].to_pylist()) | evidence["observed"].any(1)
    return x, dims + [extra.shape[1]], table, present


def class_metrics(logits, y, classes):
    p = logits.argmax(1).numpy()
    confusion = np.bincount(y * 71 + p, minlength=71**2).reshape(71, 71)
    return summarize(confusion, classes)


def selection_metrics(logits, y, cal_or_eval, classes):
    t = torch.tensor(y)
    temps = np.geomspace(0.5, 4, 20)
    temperature = float(
        min(temps, key=lambda x: float(F.cross_entropy(logits[cal_or_eval] / x, t[cal_or_eval])))
    )
    ev = ~cal_or_eval

    def scores(tmp):
        p = (logits[ev] / tmp).softmax(1)
        conf, pred = p.max(1)
        correct = (pred == t[ev]).numpy()
        prob = p.numpy()
        c = conf.numpy()
        bins = np.minimum((c * 15).astype(int), 14)
        ece = float(
            sum(
                (bins == b).sum() * abs(c[bins == b].mean() - correct[bins == b].mean())
                for b in np.unique(bins)
            )
            / len(c)
        )
        return dict(
            nll=float(F.cross_entropy(logits[ev] / tmp, t[ev])),
            ece15=ece,
            confidence_mean=float(c.mean()),
            entropy_mean=float((-(prob * np.log(np.clip(prob, 1e-12, 1))).sum(1)).mean()),
        )

    p = (logits[ev] / temperature).softmax(1)
    best = p.max(1)
    margin = (p.topk(2, dim=1).values[:, 0] - p.topk(2, dim=1).values[:, 1]).numpy()
    entropy = -(p * p.clamp_min(1e-12).log()).sum(1).numpy()
    ordered = {}
    for name, priority in (
        ("confidence", best.values.numpy()),
        ("margin", margin),
        ("negative_entropy", -entropy),
    ):
        order = np.argsort(-priority, kind="stable")
        ordered[name] = []
        for fraction in (0.25, 0.5, 0.75, 0.9, 1.0):
            selected = order[: max(1, int(fraction * len(order)))]
            prediction = class_metrics(logits[ev][selected], y[ev][selected], classes)
            accepted_correct = np.bincount(
                y[ev][selected][best.indices.numpy()[selected] == y[ev][selected]], minlength=71
            )
            support = np.bincount(y[ev], minlength=71)
            ordered[name].append(
                dict(
                    coverage=len(selected) / len(order),
                    risk=1 - prediction["accuracy"],
                    accepted_macro_f1=prediction["macro_f1"],
                    rejection_as_failure_macro_recall=float(
                        np.mean(accepted_correct[support > 0] / support[support > 0])
                    ),
                )
            )
    return dict(
        temperature=temperature,
        raw=scores(1),
        calibrated=scores(temperature),
        audit_risk_coverage=ordered,
        default_unknown_threshold=None,
    )


def train(root, data, out, epochs):
    torch.set_num_threads(2)
    x, dims, table, present = values(root, data)
    split = np.asarray(table["split"].to_pylist())
    if set(split) != {"train", "validation"}:
        raise ValueError("only frozen development splits are permitted")
    source = np.asarray(table["source"].to_pylist())
    groups = np.asarray(table["group_id"].to_pylist())
    y = table["class_id"].to_numpy()
    # All downstream RE1 service subjects are held outside the upstream fit.
    re1 = np.asarray([k.startswith("rcaeval-re1-ss:") for k in table["entity_id"].to_pylist()])
    fit = (split == "train") & ~re1
    val = split == "validation"
    train_ids = np.flatnonzero(fit & present)
    val_ids = np.flatnonzero(val)
    label_ids = np.flatnonzero(present[val_ids])
    pairs, _, _ = graph_arrays(data, len(x), split)
    tr_graph = graph_subset(pairs, fit)
    z_edges = torch.from_numpy(np.searchsorted(val_ids, pairs[val[pairs].all(1)]).T)
    classes = sorted(read(data / "class-mapping.json"), key=read(data / "class-mapping.json").get)
    col = np.std(x[train_ids], axis=0).clip(0.05)
    center = x[train_ids].mean(0)
    normalized = torch.from_numpy(((x - center) / col).clip(-10, 10))
    target = torch.tensor(y)
    fit_groups = sorted(set(groups[fit]))
    RE1_groups = sorted(set(groups[re1]))
    assert not set(fit_groups) & set(RE1_groups)
    manifest = dict(
        dataset_manifest_sha256=digest(data / "manifest.json"),
        features_sha256=digest(data / "features.npz"),
        evidence_manifest_sha256=digest(root / "results/logrca-frozen-evidence-v2/manifest.json"),
        modalities=[*MODALITIES, "evidence"],
        widths=dims,
        classes=classes,
        seeds=SEEDS,
        test_access="none",
        excluded_downstream_groups=RE1_groups,
        fit_groups=fit_groups,
        scope="GNN0 fit excludes all RE1 groups; original Validation graph used to select checkpoint",
    )
    dump(out / "input-scope.json", manifest)
    connected = np.bincount(pairs[:, 0], minlength=len(x)) > 0
    quality = []
    for j, name in enumerate(classes):
        subset = y == j
        quality.append(
            dict(
                label=name,
                records=int(subset.sum()),
                independent=int(
                    np.sum(subset & np.asarray(table["independent_identity"].to_pylist()))
                ),
                representation={
                    str(k): int(v)
                    for k, v in zip(
                        *np.unique(
                            np.asarray(table["representation"].to_pylist())[subset],
                            return_counts=True,
                        )
                    )
                },
                feature_available=int(np.sum(subset & present)),
                connected=int(np.sum(subset & connected)),
                groups=len(set(groups[subset])),
                source={
                    str(k): int(v) for k, v in zip(*np.unique(source[subset], return_counts=True))
                },
                splits={k: int((subset & (split == k)).sum()) for k in ("train", "validation")},
            )
        )
    dump(
        out / "quality.json",
        dict(
            classes=quality,
            scope="Train/Validation only",
            identity_count_definition="independent identity flag; observations excluded",
        ),
    )
    pools = [train_ids[y[train_ids] == k] for k in range(71)]
    runs = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = EntityModel(dims)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=2)
        history = []
        best = None
        steps = 0
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            chosen = np.concatenate(
                [rng.choice(p, min(96, len(p)), replace=False) for p in pools if len(p)]
            )
            rng.shuffle(chosen)
            for ids in np.array_split(chosen, int(np.ceil(len(chosen) / 384))):
                nodes, select, edges = minibatch(ids, *tr_graph, rng)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(
                    model(normalized[nodes], torch.as_tensor(edges))[select], target[ids]
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                steps += 1
                losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                logits = model(normalized[val_ids], z_edges)[label_ids]
            score = class_metrics(logits, y[val_ids][label_ids], classes)
            f1 = score["macro_f1"]
            history.append(dict(epoch=epoch, steps=steps, loss=float(np.mean(losses)), macro_f1=f1))
            scheduler.step(f1)
            if best is None or f1 > best[0]:
                best = (f1, epoch, score, logits)
                save_atomic(
                    out / f"gnn0-{seed}.pt",
                    dict(
                        model=model.state_dict(),
                        widths=dims,
                        classes=classes,
                        center=torch.tensor(center),
                        scale=torch.tensor(col),
                        seed=seed,
                        epoch=epoch,
                        optimizer=opt.state_dict(),
                        scheduler=scheduler.state_dict(),
                        steps=steps,
                    ),
                )
            if epoch - best[1] >= 4:
                break
        gid = groups[val_ids][label_ids]
        half = set(sorted(set(gid), key=lambda k: hashlib.sha256(k.encode()).digest())[::2])
        cal = np.array([g in half for g in gid])
        audit = selection_metrics(best[3], y[val_ids][label_ids], cal, classes)
        found = {int(k) for k in y[train_ids]}
        iso = ~connected[val_ids][label_ids]
        target_val = y[val_ids][label_ids]
        shared = sorted(set(target_val[iso]) & set(target_val[~iso]))
        matched = {}
        for name, mask in (("isolated", iso), ("connected", ~iso)):
            score = class_metrics(best[3][mask], target_val[mask], classes)
            matched[name] = {classes[k]: score["per_class"][classes[k]] for k in shared}
        runs[seed] = dict(
            best_epoch=best[1],
            validation=best[2],
            history=history,
            optimizer_steps=steps,
            calibration=audit,
            shared_classes_by_connectivity=matched,
            positive_train_support=len(found),
            missing_positive=[classes[k] for k in range(71) if k not in found],
        )
        dump(out / "entity-results.json", runs)
        print(f"GNN0 {seed}: F1={best[0]:.4f}, steps={steps}", flush=True)
