"""Measure overlap and availability before attempting source transfer."""

import numpy as np
import torch
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump
from logrca.training.gnn0_frozen import create_classifier
from logrca.training.v2_entity import read, values


def run(root, data, out):
    features, widths, table, present = values(root, data)
    splits = np.asarray(table["split"].to_pylist())
    if set(splits) != {"train", "validation"}:
        raise ValueError("Expected only development rows")
    sources = np.asarray(table["source"].to_pylist())
    groups = np.asarray(table["group_id"].to_pylist())
    labels = table["class_id"].to_numpy()
    mapping = read(data / "class-mapping.json")
    numeric_width = widths[0]
    mask_start = sum(widths[:4])
    masks = features[:, mask_start : mask_start + numeric_width] > 0
    names = read(data / "graph.json")["numeric_fields"]
    diagnostics = {}
    for source in sorted(set(sources)):
        train = (sources == source) & present & (splits == "train")
        validation = (sources == source) & present & (splits == "validation")
        other = (sources != source) & present & (splits == "train")
        seen_elsewhere = set(labels[other])
        report = {}
        for j, name in enumerate(names):
            available = train & masks[:, j]
            quantiles = (
                np.quantile(features[available, j], [0.05, 0.5, 0.95]).tolist()
                if available.any()
                else None
            )
            report[name] = dict(
                observed=int(available.sum()),
                fraction=float(available.sum() / max(1, train.sum())),
                normalized_input_quantiles=quantiles,
            )
        diagnostics[source] = dict(
            train_rows=int(train.sum()),
            validation_rows=int(validation.sum()),
            groups=dict(
                train=len(set(groups[train])),
                validation=len(set(groups[validation])),
                shared=len(set(groups[train]) & set(groups[validation])),
            ),
            class_support={
                name: dict(
                    train=int((train & (labels == code)).sum()),
                    validation=int((validation & (labels == code)).sum()),
                    other_source_train=int((other & (labels == code)).sum()),
                )
                for name, code in mapping.items()
                if code in set(labels[train | validation])
            },
            held_source_evaluable_classes=[
                name
                for name, code in mapping.items()
                if code in seen_elsewhere and code in set(labels[validation])
            ],
            hashed_text_bucket_nonzero_fraction=(
                features[train, numeric_width : numeric_width + widths[1]] != 0
            )
            .mean(0)
            .tolist()
            if train.any()
            else None,
            measured_features=report,
        )
    dump(
        out / "source-overlap.json",
        dict(
            sources=diagnostics,
            test_access="none",
            scope="Diagnostics on persisted features. Hashed text coordinates cannot be inverted to original tokens.",
        ),
    )


def balanced_probe(inputs, labels, train, validation, classes):
    torch.manual_seed(1305)
    center = inputs[train].mean(0)
    scale = inputs[train].std(0, unbiased=False).clamp_min(0.05)
    x = ((inputs - center) / scale).clamp(-10, 10)
    y = torch.from_numpy(labels).long()
    model = torch.nn.Linear(x.shape[1], classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(12):
        shuffled = train[torch.randperm(len(train)).numpy()]
        for batch in np.array_split(shuffled, int(np.ceil(len(shuffled) / 512))):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        prediction = model(x[validation]).argmax(1).numpy()
    return {
        str(k): float(np.mean(prediction[labels[validation] == k] == k))
        for k in sorted(set(labels[validation]))
    }


def source_experiments(root, data, out):
    torch.set_num_threads(2)
    x, widths, nodes, _ = values(root, data)
    groups = np.asarray(nodes["group_id"].to_pylist())
    sources = np.asarray(nodes["source"].to_pylist())
    split = np.asarray(nodes["split"].to_pylist())
    labels = nodes["class_id"].to_numpy()
    names = read(data / "class-mapping.json")
    eligible = np.asarray(nodes["feature_available"].to_pylist())
    train = eligible & (split == "train") & (sources != "rcaeval-re1-ss")
    validation = eligible & (split == "validation")
    assert set(split) == {"train", "validation"} and not set(groups[train]) & set(
        groups[validation]
    )
    rng = np.random.default_rng(1305)
    named = [
        key
        for key in sorted(set(sources))
        if (train & (sources == key)).sum() >= 100 and (validation & (sources == key)).sum() >= 100
    ]
    sample_train = np.concatenate(
        [
            rng.choice(rows, min(1200, len(rows)), replace=False)
            for key in named
            if len(rows := np.flatnonzero(train & (sources == key)))
        ]
    )
    sample_val = np.flatnonzero(validation & np.isin(sources, named))
    sy = np.asarray([named.index(v) if v in named else -1 for v in sources])
    joint = np.r_[sample_train, sample_val]
    tr = np.arange(len(sample_train))
    va = np.arange(len(sample_train), len(joint))
    patterns = np.r_[sum(widths[:4]) : sum(widths[:5]), sum(widths) - widths[-1] // 2 : sum(widths)]
    raw_mask = balanced_probe(
        torch.from_numpy(x[joint][:, patterns]), sy[joint], tr, va, len(named)
    )
    leakage = {"raw_mask": raw_mask}
    for tag in ("A", "E"):
        for seed in (1305, 1306, 1307):
            path = out.parent / f"entity-controlled/{tag}-{seed}.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            model = create_classifier(sum(widths), 64, 4, "encoder").eval()
            model.load_state_dict(state["model"])
            f = torch.from_numpy(x[joint])
            with torch.no_grad():
                hidden = model.encoder(((f - state["center"]) / state["scale"]).clamp(-10, 10))
                for step in model.attention:
                    hidden = step(hidden, torch.empty((2, 0), dtype=torch.long))
            leakage[f"{tag}-{seed}"] = balanced_probe(hidden, sy[joint], tr, va, len(named))
    held = {}
    for key in named:
        test_mask = validation & (sources == key)
        training = train & (sources != key)
        supported = [
            i
            for i in range(71)
            if (training & (labels == i)).sum() >= 5 and (test_mask & (labels == i)).sum() >= 5
        ]
        if len(supported) < 2:
            continue
        training_ids = np.concatenate(
            [
                rng.choice(rows, min(1500, len(rows)), replace=False)
                for i in supported
                if len(rows := np.flatnonzero(training & (labels == i)))
            ]
        )
        valid_ids = np.flatnonzero(test_mask & np.isin(labels, supported))
        indexes = np.r_[training_ids, valid_ids]
        scores = balanced_probe(
            torch.from_numpy(x[indexes]),
            labels[indexes],
            np.arange(len(training_ids)),
            np.arange(len(training_ids), len(indexes)),
            71,
        )
        held[key] = dict(
            validation_rows=len(valid_ids),
            class_recall={
                name: scores[str(code)] for name, code in names.items() if code in supported
            },
        )
    dump(
        out / "source-experiments.json",
        dict(
            source_classes=named,
            identical_probe_on_self_loop_representations=leakage,
            balanced_accuracy={
                key: float(np.mean(list(value.values()))) for key, value in leakage.items()
            },
            held_source_linear_probe=held,
            test_access="none",
        ),
    )
