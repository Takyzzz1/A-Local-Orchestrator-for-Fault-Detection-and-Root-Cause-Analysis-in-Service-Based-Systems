"""Phase, proxy anomaly, and grouped ranking experiments on frozen incidents."""

from collections import defaultdict
import hashlib
import math
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump, rows
from logrca.training.gnn0_frozen import save_atomic
from logrca.training.incident_research import PhaseModel, RootRanker, measurement, load_inputs

MODES = {
    "independent": ("independent", False),
    "sequential": ("sequential", False),
    "weighted_frozen": ("weighted", False),
    "weighted_joint": ("weighted", True),
    "dense_frozen": ("dense", False),
    "dense_joint": ("dense", True),
    "hybrid_frozen": ("hybrid", False),
    "hybrid_joint": ("hybrid", True),
    "sequential_joint_loss": ("sequential", True),
    "dense_projection_joint_loss": ("projection", True),
    "projection_weighted_joint_loss": ("projection_weighted", True),
}


def examples(data):
    labels = {
        (r["entity_id"], r["start_unix_seconds"]): r["phase"]
        for r in rows(data, "gnn1-phase-targets")
    }
    streams = defaultdict(list)
    for r in rows(data, "gnn1-temporal-windows"):
        if r["split"] in {"train", "validation"}:
            streams[r["incident_id"], r["entity_id"]].append(r)
    items = defaultdict(list)
    for (incident, entity), windows in streams.items():
        windows.sort(key=lambda r: r["start_unix_seconds"])
        for i in range(2, len(windows)):
            block = windows[i - 2 : i + 1]
            if any(
                a["end_unix_seconds"] != b["start_unix_seconds"] for a, b in zip(block, block[1:])
            ):
                continue
            end = block[-1]
            label = labels[entity, end["start_unix_seconds"]] == "post_injection"
            items[end["split"]].append(
                (
                    incident,
                    entity,
                    end["start_unix_seconds"],
                    end["end_unix_seconds"],
                    int(label),
                    np.stack([measurement(r) for r in block]),
                )
            )
    return items


def tensors(records):
    return torch.tensor(np.stack([r[5] for r in records])), torch.tensor([r[4] for r in records])


def phase_fit(records, seed, epochs):
    torch.manual_seed(seed)
    x, y = tensors(records)
    model = PhaseModel(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(epochs):
        for ids in torch.randperm(len(y)).split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[ids])[0], y[ids])
            loss.backward()
            opt.step()
    return model.eval()


def detection_metrics(y, score, threshold):
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score)
    pred = score >= threshold
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    p, n = int(y.sum()), int((~y).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(p, 1)
    order = np.argsort(-score, kind="stable")
    stop = np.r_[np.flatnonzero(np.diff(score[order])), len(score) - 1]
    tps = np.r_[0, np.cumsum(y[order])[stop]]
    fps = np.r_[0, (stop + 1) - tps[1:]]
    tpr, fpr = tps / max(p, 1), fps / max(n, 1)
    return dict(
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / max(precision + recall, 1e-12),
        fpr=fp / max(n, 1),
        auroc=float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5)),
        auprc=float(np.sum(np.diff(tpr) * tps[1:] / (tps[1:] + fps[1:]))),
        positive=p,
        negative=n,
        threshold=float(threshold),
    )


def anomaly(items, positives, out):
    torch.manual_seed(1305)
    x, y = tensors(items["train"])
    normal = x[y == 0]
    # Numeric targets and genuine observation masks come from the next observed window.
    width = (x.shape[-1] - 1) // 2
    target = normal[:, -1, :width]
    mask = normal[:, -1, width : 2 * width]
    center = (target * mask).sum(0) / mask.sum(0).clamp_min(1)
    scale = (
        (((target - center).square() * mask).sum(0) / mask.sum(0).clamp_min(1))
        .sqrt()
        .clamp_min(0.05)
    )
    net = PhaseModel(x.shape[-1])
    net.head = nn.Linear(24, width)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    history = []

    def errors(data):
        prediction, _ = net(data[:, :-1])
        observed = data[:, -1, width : 2 * width]
        error = (prediction - (data[:, -1, :width] - center) / scale).square()
        return (error * observed).sum(1) / observed.sum(1).clamp_min(1)

    for _ in range(10):
        net.train()
        loss_sum = 0.0
        for ids in torch.randperm(len(normal)).split(512):
            opt.zero_grad(set_to_none=True)
            loss = errors(normal[ids]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach()) * len(ids)
        history.append(loss_sum / len(normal))
    net.eval()
    with torch.no_grad():
        threshold = float(torch.quantile(errors(normal), 0.99))
        v, _ = tensors(items["validation"])
        scores = errors(v).numpy()
    evaluated = []
    starts = {}
    alarms = {}
    for rec, score in zip(items["validation"], scores):
        incident, entity, start, end, phase, _ = rec
        if phase == 0 or (incident, entity) in positives:
            evaluated.append(
                dict(
                    incident_id=incident,
                    entity_id=entity,
                    start=start,
                    end=end,
                    proxy_positive=bool(phase),
                    score=float(score),
                    alarm=bool(score >= threshold),
                )
            )
        if phase and (incident, entity) in positives:
            starts[incident] = min(starts.get(incident, start), start)
            if score >= threshold:
                alarms[incident] = min(alarms.get(incident, end), end)
    delays = [alarms[k] - starts[k] for k in alarms]
    metrics = detection_metrics(
        [r["proxy_positive"] for r in evaluated], [r["score"] for r in evaluated], threshold
    )
    metrics.update(
        detected_incidents=len(delays),
        eligible_incidents=len(starts),
        median_delay_seconds=float(np.median(delays)) if delays else None,
        delay_clock="closure of first alarm window minus start of first labeled post-injection target window",
        supervision="proxy: pre-injection negative and labeled injected target after onset positive; other post-injection windows unscored",
    )
    save_atomic(
        out / "anomaly-best.pt",
        dict(
            model=net.state_dict(),
            center=center,
            scale=scale,
            threshold=threshold,
            width=x.shape[-1],
            outputs=width,
            seed=1305,
        ),
    )
    dump(out / "anomaly-metrics.json", metrics)
    dump(out / "anomaly-history.json", history)
    pq.write_table(pa.Table.from_pylist(evaluated), out / "anomaly-scores.parquet")


class RankFusion(nn.Module):
    def __init__(self, width, family):
        super().__init__()
        self.family = family
        self.root = RootRanker(width + int(family == "sequential"))
        self.dense = nn.Linear(48, 1)
        self.projection = nn.Sequential(nn.Linear(24, 24), nn.GELU())
        self.blend = nn.Parameter(torch.zeros(()))

    def forward(self, x, phase):
        if self.family == "independent":
            return self.root(x)[0]
        logits, h = phase
        p = logits.softmax(1)[:, 1]
        if self.family == "sequential":
            return self.root(torch.cat((x, p[:, None, None].expand(-1, x.shape[1], 1)), dim=-1))[0]
        score, node = self.root(x)
        w = self.blend.sigmoid()
        if self.family == "weighted":
            return w * score + (1 - w) * logits[:, 1]
        if self.family.startswith("projection"):
            h = self.projection(h)
        dense = self.dense(torch.cat((node, h), 1)).flatten()
        if self.family == "hybrid":
            return dense + w * score
        if self.family == "projection_weighted":
            return w * dense + (1 - w) * score
        return dense


def masked_listwise(scores, target, mask):
    if not mask[target]:
        raise ValueError("target missing from candidate mask")
    return F.cross_entropy(scores.masked_fill(~mask, -torch.inf)[None], torch.tensor([target]))


def run(root, out, epochs):
    torch.set_num_threads(2)
    data = root / "data/processed/downstream-research-v1"
    items = examples(data)
    _, cases = load_inputs(data)
    positives = {(r["incident_id"], r["entity_id"]) for r in rows(data, "gnn2-weak-targets")}
    anomaly(items, positives, out)
    print("GNN1: da luu diem bat thuong va chi so proxy.", flush=True)
    shared_start = perf_counter()
    full_phase = phase_fit(items["train"], 1305, 5)
    vx, vy = tensors(items["validation"])
    with torch.no_grad():
        phase_scores = full_phase(vx)[0].softmax(1)[:, 1].numpy()
    dump(out / "phase-metrics.json", detection_metrics(vy.numpy(), phase_scores, 0.5))
    nodes = rows(root / "data/processed/gnn0-frozen71-v2", "nodes", ["entity_id", "group_id"])
    entity_group = {r["entity_id"]: r["group_id"] for r in nodes}
    incident_groups = defaultdict(set)
    for incident, entity, *_ in items["train"]:
        incident_groups[incident].add(entity_group[entity])
    if any(len(groups) != 1 for groups in incident_groups.values()):
        raise ValueError("incident spans multiple frozen groups")
    group = {incident: next(iter(groups)) for incident, groups in incident_groups.items()}
    keys = sorted(set(group.values()), key=lambda k: hashlib.sha256(k.encode()).digest())
    group_fold = {key: i % 3 for i, key in enumerate(keys)}
    fold = {incident: group_fold[key] for incident, key in group.items()}
    cache = {}
    verification = {}
    for f in range(3):
        training = [r for r in items["train"] if fold[r[0]] != f]
        held = [case for case in cases["train"] if fold[case[0]] == f]
        train_groups = {group[r[0]] for r in training}
        held_groups = {group[r[0]] for r in held}
        assert not (train_groups & held_groups)
        model = phase_fit(training, 1305 + f, 5)
        with torch.no_grad():
            for incident, _, x, _ in held:
                cache[incident] = model(x)
        verification[f] = dict(
            train_incidents=len({r[0] for r in training}),
            oof_incidents=len(held),
            train_groups=len(train_groups),
            oof_groups=len(held_groups),
            intersection=0,
        )
    assert len(cache) == len(cases["train"])
    with torch.no_grad():
        valid_cache = {r[0]: full_phase(r[2]) for r in cases["validation"]}
    dump(out / "oof.json", verification)
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(
                    incident_id=incident,
                    entity_id=entity,
                    fold=fold[incident],
                    phase_probability=float(cache[incident][0][i].softmax(0)[1]),
                )
                for incident, entities, _, _ in cases["train"]
                for i, entity in enumerate(entities)
            ]
        ),
        out / "oof-predictions.parquet",
    )
    shared_phase_seconds = perf_counter() - shared_start
    telemetry = {}
    tx, ty = tensors(items["train"])
    total_cases = len(
        {r["incident_id"] for r in rows(data, "gnn2-candidates") if r["split"] == "validation"}
    )
    summary = {}
    for name, (family, joint) in MODES.items():
        seeds = (
            (1305, 1306, 1307)
            if name in {"independent", "sequential", "projection_weighted_joint_loss"}
            else (1305,)
        )
        for seed in seeds:
            torch.manual_seed(seed)
            ranker = RankFusion(tx.shape[-1], family)
            phase = PhaseModel(tx.shape[-1]) if joint else None
            params = list(ranker.parameters()) + (list(phase.parameters()) if joint else [])
            opt = torch.optim.AdamW(params, lr=0.001)
            started = perf_counter()
            steps = 0
            hist = []
            key = f"{name}-{seed}"
            best = -1.0
            gradient = None
            for epoch in range(1, epochs + 1):
                ranker.train()
                if joint:
                    phase.train()
                running = 0.0
                for ix in torch.randperm(len(cases["train"])):
                    incident, _, x, target = cases["train"][ix]
                    opt.zero_grad(set_to_none=True)
                    logits = ranker(x, phase(x) if joint else cache[incident])
                    loss = masked_listwise(
                        logits, target, torch.ones_like(logits, dtype=torch.bool)
                    )
                    if joint:
                        if gradient is None:
                            grads = torch.autograd.grad(
                                loss,
                                tuple(phase.parameters()),
                                allow_unused=True,
                                retain_graph=True,
                            )
                            gradient = float(sum(g.abs().sum() for g in grads if g is not None))
                            assert gradient > 0
                        sample = torch.randint(len(ty), (64,))
                        loss = loss + 0.3 * F.cross_entropy(phase(tx[sample])[0], ty[sample])
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    steps += 1
                    running += float(loss.detach())
                ranker.eval()
                if joint:
                    phase.eval()
                ranks = []
                predictions = {}
                with torch.no_grad():
                    for incident, entities, x, target in cases["validation"]:
                        scores = ranker(x, phase(x) if joint else valid_cache[incident])
                        order = scores.argsort(descending=True).tolist()
                        ranks.append(order.index(target) + 1)
                        predictions[incident] = [
                            dict(entity_id=entities[i], score=float(scores[i])) for i in order
                        ]
                a = np.asarray(ranks)
                result = dict(
                    epoch=epoch,
                    loss=running / len(cases["train"]),
                    mrr=float(np.mean(1 / a)),
                    candidate_recall=len(a) / total_cases,
                    end_to_end_mrr=float((1 / a).sum() / total_cases),
                    **{f"hit_at_{n}": float(np.mean(a <= n)) for n in (1, 3, 5)},
                    **{
                        f"end_to_end_hit_at_{n}": float((a <= n).sum() / total_cases)
                        for n in (1, 3, 5)
                    },
                )
                hist.append(result)
                if result["end_to_end_mrr"] > best:
                    best = result["end_to_end_mrr"]
                    summary[key] = dict(
                        **result,
                        seed=seed,
                        phase_rank_gradient_l1=gradient or 0,
                        phase_training="joint"
                        if joint
                        else ("unused" if family == "independent" else "group OOF, frozen"),
                        weak_label="injected target, unverified",
                    )
                    dump(out / f"{key}-ranking.json", predictions)
                    save_atomic(
                        out / f"{key}-best.pt",
                        dict(
                            rank=ranker.state_dict(),
                            phase=(phase or full_phase).state_dict(),
                            family=family,
                            seed=seed,
                            width=tx.shape[-1],
                        ),
                    )
            telemetry[key] = dict(
                seconds=perf_counter() - started,
                optimizer_steps=steps,
                best_optimizer_steps=summary[key]["epoch"] * len(cases["train"]),
                shared_phase_seconds=shared_phase_seconds,
                shared_phase_optimizer_steps=(
                    5 * math.ceil(len(items["train"]) / 512)
                    + sum(
                        5 * math.ceil(sum(fold[r[0]] != f for r in items["train"]) / 512)
                        for f in range(3)
                    )
                ),
                shared_phase_used=not joint and family != "independent",
                loss="masked listwise cross entropy + 0.3 phase cross entropy"
                if joint
                else "masked listwise cross entropy",
            )
            dump(out / "training-telemetry.json", telemetry)
            dump(out / f"{key}-history.json", hist)
            dump(out / "ranking-comparison.json", summary)
            print(f"{key}: MRR {best:.4f}", flush=True)
