"""Calibration and causal forecast comparison on frozen development data."""

from collections import defaultdict
import hashlib
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump, rows
from logrca.training.frozen_incident import detection_metrics
from logrca.training.gnn0_frozen import create_classifier, graph_arrays, summarize, save_atomic
from logrca.training.incident_research import PhaseModel, measurement


def partition(groups):
    names = sorted(set(groups), key=lambda k: hashlib.sha256(k.encode()).digest())
    calibration = set(names[::2])
    return np.asarray([g in calibration for g in groups])


def calibrate(root, out):
    data = root / "data/processed/gnn0-frozen71-v2"
    ck = root / "results/gnn0-optimization-evidence-v1/encoder_evidence_seed1305-best.pt"
    extra = root / "results/logrca-frozen-evidence-v2/measurement-view.npz"
    state = torch.load(ck, weights_only=True, map_location="cpu")
    conf = state["config"]
    model = create_classifier(conf["width"], conf["hidden"], conf["heads"], conf["architecture"])
    model.load_state_dict(state["model"])
    model.eval()
    t = pq.read_table(
        data / "nodes.parquet",
        columns=["split", "feature_available", "class_id", "group_id", "entity_id"],
    )
    split = np.asarray(t["split"].to_pylist())
    ids = np.flatnonzero(split == "validation")
    available = np.asarray(t["feature_available"].to_pylist())[ids]
    y = t["class_id"].to_numpy()[ids]
    groups = np.asarray(t["group_id"].to_pylist())[ids]
    classes = state["classes"]
    pairs, _, degrees = graph_arrays(data, len(split), split)
    edges = torch.tensor(np.searchsorted(ids, pairs[split[pairs[:, 0]] == "validation"]).T)
    with np.load(data / "features.npz") as f, np.load(extra) as e:
        assert e["entity_ids"].tolist() == t["entity_id"].to_pylist()
        x = torch.from_numpy(
            np.column_stack(
                [*[f[k][ids] for k in conf["modalities"]], e["values"][ids], e["observed"][ids]]
            ).astype(np.float32)
        )
        avail_extended = available | e["observed"][ids].any(1)
        has_train = np.asarray(t["feature_available"].to_pylist()) | e["observed"].any(1)
    supported = (
        np.bincount(t["class_id"].to_numpy()[(split == "train") & has_train], minlength=71) > 0
    )
    with torch.no_grad():
        logits = model(((x - state["center"]) / state["scale"]).clamp(-10, 10), edges)
    z = logits.numpy()
    cal = partition(groups)
    fit = cal & available
    held = ~cal & available
    ty = torch.from_numpy(y[fit])
    zz = logits[fit]
    temperatures = np.geomspace(0.25, 8, 61)
    losses = [float(F.cross_entropy(zz / float(tmp), ty)) for tmp in temperatures]
    temp = float(temperatures[np.argmin(losses)])
    prob = (logits / temp).softmax(1).numpy()
    pred = z.argmax(1)
    conf_score = prob.max(1)
    eligibility = avail_extended & supported[pred]
    threshold = float(np.quantile(conf_score[fit & eligibility], 0.20))
    accepted = eligibility & (conf_score >= threshold)

    def metrics(mask):
        cm = np.bincount(y[mask] * 71 + pred[mask], minlength=71**2).reshape(71, 71)
        return summarize(cm, classes)

    def calib_stats(mask, temperature):
        p = (logits[mask] / temperature).softmax(1).numpy()
        hit = p.argmax(1) == y[mask]
        c = p.max(1)
        b = np.minimum((c * 15).astype(int), 14)
        ece = sum(
            np.sum(b == i) * abs(float(c[b == i].mean()) - float(hit[b == i].mean()))
            for i in np.unique(b)
        ) / len(c)
        return dict(
            nll=float(F.cross_entropy(logits[mask] / temperature, torch.from_numpy(y[mask]))),
            ece_15=float(ece),
        )

    dictionary = metrics(held & accepted)
    full_class = metrics(held)
    recall_rejected = {}
    for i, k in enumerate(classes):
        truth = held & (y == i)
        recall_rejected[k] = dict(
            support=int(truth.sum()),
            accepted=int((truth & accepted).sum()),
            recall_rejections_as_misses=float((truth & accepted & (pred == i)).sum() / truth.sum())
            if truth.any()
            else None,
        )
    iso = degrees[ids] == 0
    shared = sorted(set(y[available & iso]) & set(y[available & ~iso]))

    def matched(which):
        recalls = []
        fs = []
        m = metrics(available & which)
        for k in shared:
            info = m["per_class"][classes[k]]
            recalls.append(info["recall"])
            fs.append(info["f1"])
        return dict(
            nodes=int((available & which).sum()),
            shared_macro_recall=float(np.mean(recalls)),
            shared_macro_f1=float(np.mean(fs)),
        )

    with ck.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    dump(
        out / "gnn0-calibration.json",
        dict(
            checkpoint=str(ck.relative_to(root)),
            checkpoint_sha256=digest,
            config=conf,
            temperature=temp,
            threshold=threshold,
            policy="calibration confidence quantile 0.20; reject unsupported predicted classes and missing evidence",
            calibration_groups=len(set(groups[cal])),
            audit_groups=len(set(groups[~cal])),
            raw_original_50=metrics(available),
            raw_audit=full_class,
            accepted_audit=dictionary,
            coverage=float(accepted[held].mean()),
            raw_calibration_audit=calib_stats(held, 1),
            temperature_calibration_audit=calib_stats(held, temp),
            per_class_selective=recall_rejected,
            supported=[k for k, x in zip(classes, supported) if x],
            unsupported=[k for k, x in zip(classes, supported) if not x],
            matched_graph=dict(
                classes=[classes[k] for k in shared], isolated=matched(iso), connected=matched(~iso)
            ),
        ),
    )


FORECASTS = [
    dict(length=2, horizon=1, loss="mse", score="mean"),
    dict(length=4, horizon=1, loss="huber", score="max"),
    dict(length=4, horizon=2, loss="huber", score="mean"),
    dict(length=6, horizon=1, loss="mse", score="mean"),
]


def forecast_records(data, length, horizon):
    streams = defaultdict(list)
    labels = {
        (r["incident_id"], r["entity_id"], r["start_unix_seconds"]): r["phase"] == "post_injection"
        for r in rows(data, "gnn1-phase-targets")
    }
    for r in rows(data, "gnn1-temporal-windows"):
        if r["split"] in {"train", "validation"}:
            streams[(r["incident_id"], r["entity_id"])].append(r)
    records = defaultdict(list)
    for (incident, entity), windows in streams.items():
        windows.sort(key=lambda r: r["start_unix_seconds"])
        values = [measurement(w) for w in windows]
        for j in range(length + horizon - 1, len(windows)):
            start = j - length - horizon + 1
            block = windows[start : j + 1]
            if any(
                a["end_unix_seconds"] != b["start_unix_seconds"] for a, b in zip(block, block[1:])
            ):
                continue
            r = windows[j]
            key = (incident, entity, r["start_unix_seconds"])
            records[r["split"]].append(
                (
                    incident,
                    entity,
                    r["start_unix_seconds"],
                    r["end_unix_seconds"],
                    labels[key],
                    values[start : start + length],
                    values[j],
                )
            )
    return records


def fit_forecast(rec, spec, epochs):
    torch.manual_seed(1305)
    x = torch.from_numpy(np.asarray([r[5] for r in rec]))
    y = torch.from_numpy(np.asarray([r[6] for r in rec]))
    width = (y.shape[1] - 1) // 2
    target = y[:, :width]
    mask = y[:, width : 2 * width]
    center = (target * mask).sum(0) / mask.sum(0).clamp_min(1)
    scale = (
        (((target - center).square() * mask).sum(0) / mask.sum(0).clamp_min(1))
        .sqrt()
        .clamp_min(0.05)
    )
    model = PhaseModel(x.shape[-1])
    model.head = nn.Linear(24, width)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    hist = []
    for _ in range(epochs):
        model.train()
        total = 0
        for ids in torch.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            pred, _ = model(x[ids])
            tgt = (target[ids] - center) / scale
            loss = (
                (pred - tgt).square()
                if spec["loss"] == "mse"
                else F.smooth_l1_loss(pred, tgt, reduction="none")
            )
            weights = mask[ids]
            loss = (loss * weights).sum() / weights.sum().clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            total += float(loss.detach()) * len(ids)
        hist.append(total / len(x))
    return model.eval(), center, scale, hist


def predict_forecast(model, center, scale, spec, records):
    width = len(center)
    result = []
    with torch.no_grad():
        for j in range(0, len(records), 512):
            block = records[j : j + 512]
            x = torch.from_numpy(np.asarray([r[5] for r in block]))
            y = torch.from_numpy(np.asarray([r[6] for r in block]))
            pred, _ = model(x)
            mask = y[:, width : 2 * width]
            err = (pred - (y[:, :width] - center) / scale).abs() * mask
            score = (
                err.max(1).values
                if spec["score"] == "max"
                else err.sum(1) / mask.sum(1).clamp_min(1)
            )
            result.extend(score.numpy())
    return np.asarray(result)


def forecast(root, out, epochs):
    data = root / "data/processed/downstream-research-v1"
    node = rows(root / "data/processed/gnn0-frozen71-v2", "nodes", ["entity_id", "group_id"])
    groups = {r["entity_id"]: r["group_id"] for r in node}
    positive = {(r["incident_id"], r["entity_id"]) for r in rows(data, "gnn2-weak-targets")}
    onset = {}
    for r in rows(data, "gnn1-phase-targets"):
        if r["phase"] == "post_injection":
            onset[r["incident_id"]] = min(
                onset.get(r["incident_id"], math.inf), r["start_unix_seconds"]
            )
    # One common collection of scored windows for fair configuration selection.
    longest = forecast_records(data, 6, 2)["validation"]
    common = {(r[0], r[1], r[2]) for r in longest}
    group_names = sorted(
        {groups[r[1]] for r in longest}, key=lambda k: hashlib.sha256(k.encode()).digest()
    )
    cal_groups = set(group_names[::2])
    comparisons = []
    winner = None
    for spec in FORECASTS:
        rec = forecast_records(data, spec["length"], spec["horizon"])
        model, center, scale, history = fit_forecast(
            [r for r in rec["train"] if not r[4]], spec, epochs
        )
        v = rec["validation"]
        scores = predict_forecast(model, center, scale, spec, v)
        cal = np.array([groups[r[1]] in cal_groups for r in v])
        proxy = np.array([not r[4] or (r[0], r[1]) in positive for r in v])
        mask = np.array([(r[0], r[1], r[2]) in common for r in v])
        y = np.array([r[4] for r in v])
        c = cal & proxy & mask
        targets = y[c]
        values = scores[c]
        thresholds = np.unique(np.quantile(values[~targets], [0.975, 0.985, 0.99, 0.995, 0.999, 1]))
        trials = []
        for threshold in thresholds:
            m = detection_metrics(targets, values, threshold)
            trials.append(m)
        feasible = [m for m in trials if m["precision"] >= 0.9 and m["fpr"] <= 0.01]
        chosen = (
            max(feasible, key=lambda m: m["recall"])
            if feasible
            else max(trials, key=lambda m: m["f1"])
        )
        entry = dict(
            config=spec, calibration=chosen, constraints_met=bool(feasible), history=history
        )
        comparisons.append(entry)
        quality = (
            bool(feasible),
            chosen["recall"] if feasible else chosen["f1"],
            chosen["precision"],
        )
        if winner is None or quality > winner[0]:
            winner = (quality, entry, model, center, scale, v, scores, cal, proxy, mask, y)
    _, selected, model, center, scale, v, scores, cal, proxy, mask, y = winner
    threshold = selected["calibration"]["threshold"]
    audit = (~cal) & proxy & mask
    metric = detection_metrics(y[audit], scores[audit], threshold)
    rows_out = []
    for r, score, c in zip(v, scores, cal):
        rows_out.append(
            dict(
                incident_id=r[0],
                entity_id=r[1],
                start=r[2],
                end=r[3],
                score=float(score),
                alarm=bool(score >= threshold),
                group=groups[r[1]],
                subset="calibration" if c else "audit",
            )
        )
    observed = set(r[0] for r, c in zip(v, cal) if not c)
    delays = {}
    for row in rows_out:
        k = row["incident_id"]
        if k in observed and row["alarm"] and row["start"] >= onset[k]:
            delays[k] = min(delays.get(k, math.inf), row["end"] - onset[k])
    dump(
        out / "forecast-comparison.json",
        dict(
            trials=comparisons,
            selected=selected["config"],
            threshold=threshold,
            audit=metric,
            calibration_groups=sorted(cal_groups),
            audit_groups=sorted(set(group_names) - cal_groups),
            audit_proxy_incidents=len(observed),
            alarm_incidents=len(delays),
            median_delay_seconds=float(np.median(list(delays.values()))) if delays else None,
            metric_scope="group-held-out validation; pre-injection negatives versus injected-target post-injection proxy positives; same scoring windows across configs",
            inference_features="earlier measured windows only; phase and onset used for training/evaluation labels only",
        ),
    )
    save_atomic(
        out / "forecast-best.pt",
        dict(
            model=model.state_dict(),
            center=center,
            scale=scale,
            width=model.encoder.in_features,
            outputs=len(center),
            config=selected["config"],
            threshold=threshold,
            seed=1305,
        ),
    )
    pq.write_table(pa.Table.from_pylist(rows_out), out / "forecast-scores.parquet")


def run(root, out, epochs):
    torch.set_num_threads(2)
    calibrate(root, out)
    print("Da luu calibration GNN0.", flush=True)
    forecast(root, out, epochs)
    print("Da luu du bao GNN1 va diem canh bao.", flush=True)
