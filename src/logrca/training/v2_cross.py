"""Grouped causal entity-to-forecast-to-ranking development experiments."""

from collections import defaultdict
from pathlib import Path
from time import perf_counter
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump, rows
from logrca.training.final_models import forecast_records, detection_metrics
from logrca.training.gnn0_frozen import MODALITIES, save_atomic
from logrca.training.incident_research import PhaseModel, RootRanker
from logrca.training.v2_entity import EntityModel, SEEDS, digest, read

FIELDS = ("cpu", "mem", "workload", "error", "latency-50", "latency-90")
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
    "score_only": ("score", False),
    "embedding_only": ("embedding", False),
    "without_gnn0": ("no_entity", False),
}
EMPTY = torch.empty((2, 0), dtype=torch.long)


class Forecast(nn.Module):
    def __init__(self, entity_width, kind="graph_gru"):
        super().__init__()
        self.kind = kind
        self.entity = nn.Linear(entity_width, 16) if entity_width else None
        width = 13 + (16 if self.entity else 0)
        self.core = PhaseModel(width)
        self.core.head = nn.Linear(24, 6)
        if kind != "graph_gru":
            self.core.gat = nn.Identity()
        if kind == "feature":
            self.core.gru = nn.Identity()

    def forward(self, x, context=None):
        if self.entity is not None:
            z = self.entity(context).expand(-1, x.shape[1], -1)
            x = torch.cat((x, z), -1)
        if self.kind == "graph_gru":
            return self.core(x)
        h = self.core.encoder(x)
        if self.kind == "gru":
            h = self.core.gru(h)[1][-1]
        else:
            h = h[:, -1]
        return self.core.head(h), h


def causal_entity_inputs(x, widths, names):
    """Map prefix observations to known fields. Metadata fields without evidence stay masked."""
    raw = torch.zeros(len(x), x.shape[1], sum(widths))
    layout = dict(zip(MODALITIES, np.cumsum([0] + widths[:-1])))
    for i, k in enumerate(FIELDS):
        idx = names.index(k)
        raw[:, :, layout["numeric"] + idx] = x[:, :, i]
        raw[:, :, layout["masks"] + idx] = x[:, :, i + 6]
    raw[:, :, layout["temporal"] + 2] = x[:, :, 12]
    raw[:, :, layout["masks"] + widths[4] - 2] = 1
    return raw


def entity_context(root, data, entity_run, x, service_groups):
    scope = read(entity_run / "input-scope.json")
    assert not set(scope["fit_groups"]) & set(service_groups)
    ck = entity_run / f"gnn0-{SEEDS[0]}.pt"
    state = torch.load(ck, weights_only=True, map_location="cpu")
    model = EntityModel(state["widths"])
    model.load_state_dict(state["model"])
    model.eval()
    names = read(data / "graph.json")["numeric_fields"]
    out = []
    with torch.no_grad():
        for batch in x.split(512):
            raw = causal_entity_inputs(batch, state["widths"], names)
            h = model.encode(
                ((raw - state["center"]) / state["scale"]).clamp(-10, 10).flatten(0, 1), EMPTY
            )
            p = model.head(h).softmax(1)
            entropy = -(p * p.clamp_min(1e-12).log()).sum(1, keepdim=True)
            z = torch.cat((h, p, p.max(1, keepdim=True).values, entropy), 1)
            out.append(z.reshape(len(batch), batch.shape[1], -1))
    return torch.cat(out), dict(
        checkpoint=ck.name,
        sha256=digest(ck),
        excluded_groups=len(service_groups),
        policy="fit excludes all RE1 groups; prefix-only, isolated GNN0 projection; no full-incident tensor",
    )


def forecast_errors(pred, y, center, scale):
    mask = y[:, 6:12]
    return ((pred - (y[:, :6] - center) / scale).square() * mask).sum(1) / mask.sum(1).clamp_min(1)


def fit_forecast(x, y, context, ids, kind, seed, epochs):
    torch.manual_seed(seed)
    model = Forecast(context.shape[-1] if context is not None else 0, kind)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    measured = y[ids, 6:12]
    observed = y[ids, :6]
    center = (observed * measured).sum(0) / measured.sum(0).clamp_min(1)
    scale = (
        (((observed - center).square() * measured).sum(0) / measured.sum(0).clamp_min(1))
        .sqrt()
        .clamp_min(0.05)
    )
    history = []
    steps = 0
    for _ in range(epochs):
        loss_values = []
        for ix in ids[torch.randperm(len(ids))].split(512):
            opt.zero_grad(set_to_none=True)
            pred, _ = model(x[ix], context[ix] if context is not None else None)
            loss = forecast_errors(pred, y[ix], center, scale).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
            loss_values.append(float(loss.detach()))
        history.append(float(np.mean(loss_values)))
        schedule.step()
    return model.eval(), dict(
        center=center,
        scale=scale,
        history=history,
        steps=steps,
        optimizer=opt.state_dict(),
        scheduler=schedule.state_dict(),
    )


@torch.no_grad()
def score_forecast(model, state, x, y, c, ids):
    result = []
    for ix in ids.split(512):
        pred, h = model(x[ix], c[ix] if c is not None else None)
        error = forecast_errors(pred, y[ix], state["center"], state["scale"])
        result.append(torch.cat((h, error.log1p().unsqueeze(1)), 1))
    return torch.cat(result)


class Ranker(nn.Module):
    def __init__(self, mode, entity_width, joint):
        super().__init__()
        self.mode = mode
        self.joint = joint
        self.root = RootRanker(14 if mode == "sequential" else 13)
        self.p0 = nn.Linear(entity_width, 16)
        self.p1 = nn.Linear(25, 16)
        self.graph = nn.Linear(24, 16)
        self.proj = nn.Sequential(nn.Linear(16, 16), nn.GELU())
        self.dense = nn.Linear(48, 1)
        self.weight = nn.Linear(48, 3)
        self.local = nn.Linear(16, 1)
        self.temporal = nn.Linear(16, 1)
        self.upstream = Forecast(entity_width) if joint else None

    def forward(self, sequence, entity, forecast, center, scale):
        if self.upstream is not None:
            pred, h = self.upstream(sequence[:, :2], entity)
            risk = forecast_errors(pred, sequence[:, -1], center, scale).log1p()
            forecast = torch.cat((h, risk[:, None]), 1)
        if self.mode == "independent":
            return self.root(sequence)[0]
        if self.mode == "score":
            return forecast[:, -1]
        if self.mode == "embedding":
            return self.temporal(
                self.p1(torch.cat((forecast[:, :24], torch.zeros_like(forecast[:, 24:])), 1))
            ).flatten()
        if self.mode == "sequential":
            return self.root(
                torch.cat((sequence, forecast[:, None, -1:].expand(-1, sequence.shape[1], 1)), -1)
            )[0]
        base, hg = self.root(sequence)
        h0 = self.p0(entity[:, -1])
        if self.mode == "no_entity":
            h0 = torch.zeros_like(h0)
        h1 = self.p1(forecast)
        if self.mode.startswith("projection"):
            h1 = self.proj(h1)
        joined = torch.cat((h0, h1, self.graph(hg)), 1)
        dense = self.dense(joined).flatten()
        if self.mode in {"weighted", "hybrid", "projection_weighted"}:
            weight = self.weight(joined).softmax(1)
            # Fusion here combines ranking scores, each projected to the ranking task.
            fused = (
                weight
                * torch.stack((base, self.local(h0).flatten(), self.temporal(h1).flatten()), 1)
            ).sum(1)
            return fused if self.mode == "weighted" else dense + fused
        return dense


def cohorts(records, root, data):
    down = root / "data/processed/downstream-research-v1"
    labels = {r["incident_id"]: r["entity_id"] for r in rows(down, "gnn2-weak-targets")}
    candidates = rows(down, "gnn2-candidates")
    index = {}
    for i, r in enumerate(records):
        if r[1] in index and records[index[r[1]]][3] >= r[3]:
            continue
        index[r[1]] = i
    incidents = defaultdict(list)
    scope = {}
    for r in candidates:
        k = r["incident_id"]
        scope[k] = r["split"]
        if (
            r["entity_id"] in index
            and records[index[r["entity_id"]]][3] <= r["cutoff_unix_seconds"]
        ):
            incidents[k].append((r["entity_id"], index[r["entity_id"]]))
    return {
        s: {k: (r, labels[k]) for k, r in incidents.items() if scope[k] == s and k in labels}
        for s in ("train", "validation")
    }, {
        s: {k: target for k, target in labels.items() if scope.get(k) == s}
        for s in ("train", "validation")
    }


def grouped_folds(groups):
    unique = sorted(set(groups), key=lambda k: hashlib.sha256(k.encode()).digest())
    return {g: i % 3 for i, g in enumerate(unique)}


def ranking_eval(model, cases, truth, sequence, entity, forecast, center, scale, detected):
    predictions = {}
    ranks = {}
    model.eval()
    with torch.no_grad():
        for k, (c, target) in cases.items():
            ids = torch.tensor([i for _, i in c])
            score = model(sequence[ids], entity[ids], forecast[ids], center, scale)
            # Candidates are the observed eligible subjects at the frozen cutoff.
            order = score.argsort(descending=True).tolist()
            names = [c[i][0] for i in order]
            predictions[k] = [dict(entity_id=c[i][0], score=float(score[i])) for i in order]
            ranks[k] = names.index(target) + 1 if target in names else None
    n = len(truth)

    def measure(online):
        r = [ranks.get(k) if not online or k in detected else None for k in truth]
        return dict(
            mrr=sum(1 / i for i in r if i) / n,
            **{f"hit_at_{k}": sum(i is not None and i <= k for i in r) / n for k in (1, 3, 5)},
        )

    return dict(
        oracle=measure(False),
        end_to_end=measure(True),
        candidate_recall=sum(bool(ranks.get(k)) for k in truth) / n,
        incidents=n,
        missed_detection=len(set(truth) - detected),
        ranking=predictions,
    )


def run(root, data, out, epochs, variant=None):
    torch.set_num_threads(2)
    entity_run = Path(variant).resolve() if variant else root / "results/logrca-v2/entity"
    down = root / "data/processed/downstream-research-v1"
    windows = forecast_records(down, 2, 1)
    records = windows["train"] + windows["validation"]
    x = torch.from_numpy(np.asarray([r[5] for r in records], dtype=np.float32))
    y = torch.from_numpy(np.asarray([r[6] for r in records], dtype=np.float32))
    sequence = torch.cat((x, y[:, None]), 1)
    g = {r["entity_id"]: r["group_id"] for r in rows(data, "nodes", ["entity_id", "group_id"])}
    groups = np.array([g[r[1]] for r in records])
    train = np.arange(len(records)) < len(windows["train"])
    assert not set(groups[train]) & set(groups[~train])
    normal = np.array([not r[4] for r in records])
    fit_ids = torch.tensor(np.flatnonzero(train & normal))
    eval_ids = torch.tensor(np.flatnonzero(~train))
    context, provenance = entity_context(root, data, entity_run, x, set(groups))
    oof = grouped_folds(groups[train])
    fold = np.array([oof.get(g, -1) for g in groups])
    dump(
        out / "input-scope.json",
        dict(
            **provenance,
            window_sha256=digest(down / "gnn1-temporal-windows.parquet"),
            group_folds=oof,
            validation_groups=sorted(set(groups[~train])),
            split_counts={"train": int(train.sum()), "validation": int((~train).sum())},
            entity_tensor=list(context.shape),
            forecast_tensor=list(x.shape),
            score_rule="forecast sees history; error emitted after observing next window",
            ranking_cutoff="existing frozen RE1 cutoff; no deployment-scoped dependency edges for this cohort",
            test_access="none",
        ),
    )
    cases, truth = cohorts(records, root, data)
    positives = {(r["incident_id"], r["entity_id"]) for r in rows(down, "gnn2-weak-targets")}
    onset = {}
    for r in rows(down, "gnn1-phase-targets"):
        if r["phase"] == "post_injection":
            onset[r["incident_id"]] = min(
                onset.get(r["incident_id"], float("inf")), r["start_unix_seconds"]
            )
    cutoff = {r["incident_id"]: r["cutoff_unix_seconds"] for r in rows(down, "gnn2-candidates")}

    def anomaly(metrics, ix, threshold):
        selected = [(i, score) for i, score in zip(ix.tolist(), metrics[:, -1].tolist())]
        eligible = [
            (i, score)
            for i, score in selected
            if normal[i] or (records[i][0], records[i][1]) in positives
        ]
        proxy = detection_metrics(
            [not normal[i] for i, _ in eligible], [s for _, s in eligible], threshold
        )
        event = {}
        pre = set()
        for i, score in selected:
            k, _, stamp, end, *_ = records[i]
            if score >= threshold:
                if end <= onset[k]:
                    pre.add(k)
                if stamp >= onset[k] and end <= cutoff[k]:
                    event[k] = min(event.get(k, float("inf")), end - onset[k])
        count = len(truth["validation"])
        tp = len(event)
        fp = len(pre)
        pr = tp / max(tp + fp, 1)
        rc = tp / count
        return dict(
            window=proxy,
            incident=dict(
                precision=pr,
                recall=rc,
                f1=2 * pr * rc / max(pr + rc, 1e-12),
                fpr=fp / count,
                detected=tp,
                median_delay_seconds=float(np.median(list(event.values()))) if event else None,
            ),
        ), set(event)

    results = {}
    rank_report = {}
    for seed in SEEDS:
        results[seed] = {}
        for label, kind, use_context in (
            ("feature", "feature", False),
            ("gru", "gru", False),
            ("gat_gru", "graph_gru", False),
            ("gat_gru_gnn0", "graph_gru", True),
        ):
            t0 = perf_counter()
            c = context if use_context else None
            model, st = fit_forecast(x, y, c, fit_ids, kind, seed, epochs)
            norm = score_forecast(model, st, x, y, c, fit_ids)
            threshold = float(torch.quantile(norm[:, -1], 0.99))
            valid = score_forecast(model, st, x, y, c, eval_ids)
            scored, detected = anomaly(valid, eval_ids, threshold)
            file = out / f"gnn1-{label}-{seed}.pt"
            save_atomic(
                file,
                dict(
                    model=model.state_dict(),
                    kind=kind,
                    context_dim=context.shape[-1] if use_context else 0,
                    seed=seed,
                    threshold_log1p_mse=threshold,
                    **st,
                ),
            )
            results[seed][label] = dict(
                **scored,
                steps=st["steps"],
                seconds=perf_counter() - t0,
                history=st["history"],
                checkpoint=file.name,
                params=sum(p.numel() for p in model.parameters()),
            )
        dump(out / "forecast-results.json", results)
        cross = torch.zeros(len(records), 25)
        cross[eval_ids] = valid
        seen = np.zeros(len(records), dtype=bool)
        for k in range(3):
            f_ids = torch.tensor(np.flatnonzero(train & normal & (fold != k)))
            h_ids = torch.tensor(np.flatnonzero(train & (fold == k)))
            assert not set(groups[f_ids]) & set(groups[h_ids])
            fm, fs = fit_forecast(x, y, context, f_ids, "graph_gru", seed, epochs)
            cross[h_ids] = score_forecast(fm, fs, x, y, context, h_ids)
            seen[h_ids] = True
            save_atomic(
                out / f"gnn1-oof-{seed}-{k}.pt",
                dict(
                    model=fm.state_dict(),
                    seed=seed,
                    fold=k,
                    fit_groups=sorted(set(map(str, groups[f_ids]))),
                    held_groups=sorted(set(map(str, groups[h_ids]))),
                    **fs,
                ),
            )
        assert seen[train].all()
        np.savez(
            out / f"oof-{seed}.npz",
            features=cross.numpy(),
            fold=fold,
            entity_ids=[r[1] for r in records],
            incident_ids=[r[0] for r in records],
            target_window_end=[r[3] for r in records],
        )
        for name, (mode, joint) in MODES.items():
            if seed != SEEDS[0] and name not in {
                "independent",
                "dense_frozen",
                "projection_weighted_joint_loss",
            }:
                continue
            torch.manual_seed(seed)
            rmodel = Ranker(mode, context.shape[-1], joint)
            opt = torch.optim.AdamW(rmodel.parameters(), lr=0.001)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            history = []
            steps = 0
            best = -1
            gradient = None
            started = perf_counter()
            fit_cases = [
                (torch.tensor([i for _, i in rows_]), [e for e, _ in rows_].index(target))
                for rows_, target in cases["train"].values()
                if target in [e for e, _ in rows_]
            ]
            for e in range(1, epochs + 1):
                rmodel.train()
                total = 0.0
                for j in torch.randperm(len(fit_cases)) if mode != "score" else []:
                    ix, label = fit_cases[j]
                    opt.zero_grad(set_to_none=True)
                    logits = rmodel(sequence[ix], context[ix], cross[ix], st["center"], st["scale"])
                    eligible = torch.ones(len(ix), dtype=torch.bool)
                    rank = F.cross_entropy(
                        logits.masked_fill(~eligible, -torch.inf)[None], torch.tensor([label])
                    )
                    loss = rank
                    if joint:
                        if gradient is None:
                            gradients = torch.autograd.grad(
                                rank,
                                rmodel.upstream.parameters(),
                                retain_graph=True,
                                allow_unused=True,
                            )
                            gradient = float(sum(v.abs().sum() for v in gradients if v is not None))
                            assert gradient > 0
                        sample = fit_ids[torch.randint(len(fit_ids), (32,))]
                        pred, _ = rmodel.upstream(x[sample], context[sample])
                        loss = (
                            loss
                            + 0.3
                            * forecast_errors(pred, y[sample], st["center"], st["scale"]).mean()
                        )
                    loss.backward()
                    nn.utils.clip_grad_norm_(rmodel.parameters(), 1.0)
                    opt.step()
                    steps += 1
                    total += float(loss.detach())
                if mode != "score":
                    sch.step()
                score = ranking_eval(
                    rmodel,
                    cases["validation"],
                    truth["validation"],
                    sequence,
                    context,
                    cross,
                    st["center"],
                    st["scale"],
                    detected,
                )
                m = score["end_to_end"]["mrr"]
                history.append(
                    dict(epoch=e, loss=total / len(fit_cases) if mode != "score" else None, mrr=m)
                )
                if m > best:
                    best = m
                    best_epoch = e
                    best_score = score
                    if mode != "score":
                        save_atomic(
                            out / f"gnn2-{name}-{seed}.pt",
                            dict(
                                model=rmodel.state_dict(),
                                mode=mode,
                                joint=joint,
                                width=context.shape[-1],
                                seed=seed,
                                epoch=e,
                                steps=steps,
                                optimizer=opt.state_dict(),
                                scheduler=sch.state_dict(),
                                normal_center=st["center"],
                                normal_scale=st["scale"],
                            ),
                        )
                if e - best_epoch >= 3 or mode == "score":
                    break
            rank_report[f"{name}-{seed}"] = dict(
                **best_score,
                history=history,
                steps=steps,
                seconds=perf_counter() - started,
                gradient_rank_to_forecast_l1=gradient,
                learning="ranking + 0.3 forecast (normal windows)"
                if joint
                else (
                    "no optimizer; forecast score baseline"
                    if mode == "score"
                    else "masked listwise; grouped OOF forecast frozen"
                ),
                params=sum(p.numel() for p in rmodel.parameters()) if mode != "score" else 0,
            )
            dump(out / "ranking-results.json", rank_report)
        print(f"GNN1/GNN2 {seed}: {len(rank_report)} experimental runs saved", flush=True)
    stats = {}
    for key in MODES:
        rr = [
            rank_report[f"{key}-{s}"]["end_to_end"]["mrr"]
            for s in SEEDS
            if f"{key}-{s}" in rank_report
        ]
        stats[key] = dict(
            seeds=len(rr),
            mean=float(np.mean(rr)),
            sd=float(np.std(rr, ddof=1)) if len(rr) > 1 else None,
        )
    dump(
        out / "method-summary.json",
        dict(end_to_end_mrr=stats, candidate_scope="RE1 temporal-only", new_independent_test=False),
    )
