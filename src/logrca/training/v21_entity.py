"""Factorial entity controls on the frozen development split."""

import time

import numpy as np
import torch
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump
from logrca.training.gnn0_frozen import create_classifier, graph_arrays, minibatch, save_atomic
from logrca.training.v2_entity import EntityModel, class_metrics, digest, graph_subset, read, values


def run(root, data, out, epochs, variant):
    torch.set_num_threads(2)
    x, widths, table, present = values(root, data)
    split = np.asarray(table["split"].to_pylist())
    if set(split) != {"train", "validation"}:
        raise ValueError("Expected a development-only dataset")
    re1 = np.asarray([key.startswith("rcaeval-re1-ss:") for key in table["entity_id"].to_pylist()])
    fit = (split == "train") & ~re1
    train = np.flatnonzero(fit & present)
    val = np.flatnonzero(split == "validation")
    selected = np.asarray(table["feature_available"].to_pylist())[val]
    y = table["class_id"].to_numpy()
    targets = torch.tensor(y, dtype=torch.long)
    mapping = read(data / "class-mapping.json")
    classes = sorted(mapping, key=mapping.get)
    pairs, _, _ = graph_arrays(data, len(y), split)
    graph = graph_subset(pairs, fit)
    val_edges = torch.from_numpy(
        np.searchsorted(val, pairs[(split[pairs] == "validation").all(1)]).T
    )
    pools = [train[y[train] == label] for label in range(71) if np.any(y[train] == label)]
    center = x[train].mean(0)
    scale = x[train].std(0).clip(0.05)
    x -= center
    x /= scale
    np.clip(x, -10, 10, out=x)
    source = np.asarray(table["source"].to_pylist())
    presence_start = sum(widths[:4])
    evidence_start = sum(widths[:-1]) + widths[-1] // 2
    presence = np.r_[presence_start : sum(widths[:5]), evidence_start : x.shape[1]]
    dump(
        out / "scope.json",
        dict(
            manifest_sha256=digest(data / "manifest.json"),
            feature_axis="Original V1 and V2 share inputs and train-only standardization. A/C/D use all historical inputs; B removes the measurement sidecar; E regularizes presence.",
            train=len(train),
            validation=int(selected.sum()),
            train_classes=len(pools),
            source_support={
                name: dict(
                    train=int((source[train] == name).sum()),
                    validation=int((source[val][selected] == name).sum()),
                )
                for name in sorted(set(source))
            },
            validation_edges=val_edges.shape[1],
            train_edges=len(graph[0]),
            test_access="none",
        ),
    )
    normalized = torch.from_numpy(x)
    seeds = (1305, 1306, 1307) if variant == "multi" else (1305,)
    results = {}
    for seed in seeds:
        for tag in ("A", "B", "D", "E"):
            started = time.monotonic()
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            optimizer_widths = widths[:-1] if tag == "B" else widths
            model = (
                create_classifier(sum(optimizer_widths), 64, 4, "encoder")
                if tag in "ABE"
                else EntityModel(optimizer_widths)
            )
            robust = tag == "E"
            features = normalized[:, : sum(optimizer_widths)]
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            history = []
            best = -1.0
            steps = 0
            for epoch in range(1, epochs + 1):
                chosen = np.concatenate(
                    [rng.choice(pool, min(96, len(pool)), replace=False) for pool in pools]
                )
                rng.shuffle(chosen)
                model.train()
                losses, norms = [], []
                for ids in np.array_split(chosen, int(np.ceil(len(chosen) / 384))):
                    nodes, take, edges = minibatch(ids, *graph, rng)
                    batch = features[nodes]
                    if robust:
                        batch[:, presence] *= torch.rand(len(nodes), 1) > 0.5
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(
                        model(batch, torch.from_numpy(edges))[take], targets[ids]
                    )
                    loss.backward()
                    norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
                    opt.step()
                    steps += 1
                    losses.append(float(loss.detach()))
                model.eval()
                with torch.no_grad():
                    logits = model(features[val], val_edges)[selected]
                metrics = class_metrics(logits, y[val][selected], classes)
                score = metrics["macro_f1"]
                history.append(
                    dict(
                        epoch=epoch,
                        steps=steps,
                        loss=float(np.mean(losses)),
                        gradient_norm=float(np.mean(norms)),
                        macro_f1=score,
                    )
                )
                if score > best:
                    best = score
                    result = dict(epoch=epoch, validation=metrics)
                    checkpoint = dict(
                        model={name: value.clone() for name, value in model.state_dict().items()},
                        seed=seed,
                        tag=tag,
                        epoch=epoch,
                        widths=optimizer_widths,
                        classes=classes,
                        center=torch.from_numpy(center[: sum(optimizer_widths)]),
                        scale=torch.from_numpy(scale[: sum(optimizer_widths)]),
                    )
            save_atomic(out / f"{tag}-{seed}.pt", checkpoint)
            results[f"{tag}-{seed}"] = dict(
                **result,
                history=history,
                optimizer_steps=steps,
                seconds=time.monotonic() - started,
                parameters=sum(p.numel() for p in model.parameters()),
                mask_dropout=robust,
                train_only_standardization=True,
            )
            dump(out / "controlled-comparison.json", results)
            print(f"V2.1 {tag} {seed}: macro F1={best:.4f}, steps={steps}", flush=True)
