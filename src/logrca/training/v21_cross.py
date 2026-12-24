"""Grouped causal entity-to-forecast-to-ranking development experiments."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump, rows
from logrca.training.final_models import forecast_records, detection_metrics
from logrca.training.gnn0_frozen import save_atomic
from logrca.training.v2_entity import SEEDS, digest

from logrca.training.v2_cross import (
    Forecast,
    Ranker,
    cohorts,
    entity_context,
    forecast_errors,
    grouped_folds,
    ranking_eval,
    score_forecast,
)

METHODS = {
    "independent": ("independent", False),
    "sequential": ("sequential", False),
    "weighted_frozen": ("weighted", False),
    "projection_weighted_joint_loss": ("projection_weighted", True),
}


class GatedForecast(nn.Module):
    """Residual context can be attenuated independently of the base encoder."""

    def __init__(self, width):
        super().__init__()
        self.core = Forecast(0).core
        self.context = nn.Linear(width, 24)
        self.gate = nn.Linear(3, 1)

    def forward(self, x, context):
        _, hidden = self.core(x)
        last = context[:, -1]
        quality = torch.stack(
            (last[:, -2], last[:, -1] / np.log(71), x[:, -1, 6:12].mean(1)), dim=1
        )
        alpha = self.gate(quality).sigmoid()
        hidden = hidden + alpha * self.context(last)
        return self.core.head(hidden), hidden


def fit_forecast(x, y, context, ids, kind, seed, epochs, base=None):
    torch.manual_seed(seed)
    model = (
        GatedForecast(context.shape[-1])
        if kind == "gated"
        else Forecast(context.shape[-1] if context is not None else 0, kind)
    )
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
    if base is not None:
        model.core.load_state_dict(base["model"])
        model.core.requires_grad_(False)
        center, scale = base["center"], base["scale"]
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


def run(root, data, out, epochs, variant=None, transfer=False):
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
            detected_incidents=sorted(event),
            missed_incidents=sorted(set(truth["validation"]) - set(event)),
        ), set(event)

    results = {}
    rank_report = {}
    if transfer:
        path = root / "results/logrca-incident-optimization-v3/anomaly-best.pt"
        base = torch.load(path, weights_only=True, map_location="cpu")
        if (base["width"], base["outputs"]) != (x.shape[-1], y.shape[-1] // 2):
            raise ValueError("Frozen V1 detector shape does not match causal windows")
        original = Forecast(0).eval()
        original.core.load_state_dict(base["model"])
        scored, detected = anomaly(
            score_forecast(original, base, x, y, None, eval_ids),
            eval_ids,
            float(np.log1p(base["threshold"])),
        )
        results["V1"] = dict(**scored, sha256=digest(path))
        for seed in SEEDS:
            model, state = fit_forecast(x, y, context, fit_ids, "gated", seed, epochs, base=base)
            normal_train = score_forecast(model, state, x, y, context, fit_ids)
            threshold = float(torch.quantile(normal_train[:, -1], 0.99))
            scored, detected = anomaly(
                score_forecast(model, state, x, y, context, eval_ids), eval_ids, threshold
            )
            file = out / f"gnn1-v1-residual-{seed}.pt"
            save_atomic(
                file,
                dict(
                    model=model.state_dict(),
                    kind="gated",
                    seed=seed,
                    context_dim=context.shape[-1],
                    threshold_log1p_mse=threshold,
                    base_sha256=digest(path),
                    **state,
                ),
            )
            results[str(seed)] = dict(
                **scored, checkpoint=file.name, history=state["history"], steps=state["steps"]
            )
        dump(
            out / "transfer.json",
            dict(
                results=results,
                scope="Validation only; frozen V1 core with causal residual trained on Train",
                policy="Adapter tested on held validation groups. V1 base is not used as OOF rank input.",
            ),
        )
        return
    for seed in SEEDS:
        results[seed] = {}
        detectors = (
            ("gat_gru", "graph_gru", False),
            ("gat_gru_gnn0", "graph_gru", True),
            ("residual_gated", "gated", True),
        )
        for label, kind, use_context in detectors:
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
            if kind == "gated":
                with torch.no_grad():
                    last = c[eval_ids, -1]
                    quality = torch.stack(
                        (last[:, -2], last[:, -1] / np.log(71), x[eval_ids, -1, 6:12].mean(1)), 1
                    )
                    alpha = model.gate(quality).sigmoid().flatten()
                    results[seed][label]["gate_alpha"] = {
                        str(q): float(torch.quantile(alpha, q)) for q in (0.0, 0.5, 1.0)
                    }
        dump(out / "forecast-results.json", results)
        cross = torch.zeros(len(records), 25)
        cross[eval_ids] = valid
        seen = np.zeros(len(records), dtype=bool)
        for k in range(3):
            f_ids = torch.tensor(np.flatnonzero(train & normal & (fold != k)))
            h_ids = torch.tensor(np.flatnonzero(train & (fold == k)))
            assert not set(groups[f_ids]) & set(groups[h_ids])
            fm, fs = fit_forecast(x, y, context, f_ids, "gated", seed, epochs)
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
        for name, (mode, joint) in METHODS.items():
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
                        sample = fit_ids[torch.randint(len(fit_ids), (32,))]
                        pred, _ = rmodel.upstream(x[sample], context[sample])
                        auxiliary = forecast_errors(
                            pred, y[sample], st["center"], st["scale"]
                        ).mean()
                        if gradient is None:
                            parameters = tuple(rmodel.upstream.parameters())
                            gradients = torch.autograd.grad(
                                rank, parameters, retain_graph=True, allow_unused=True
                            )
                            gradient = float(sum(v.abs().sum() for v in gradients if v is not None))
                            assert gradient > 0
                            forecast_grad = torch.autograd.grad(
                                0.3 * auxiliary, parameters, retain_graph=True, allow_unused=True
                            )
                            paired = [
                                (a.flatten(), b.flatten())
                                for a, b in zip(gradients, forecast_grad)
                                if a is not None and b is not None
                            ]
                            a, b = (torch.cat(v) for v in zip(*paired))
                            gradient_probe = dict(
                                rank_norm=float(a.norm()),
                                weighted_forecast_norm=float(b.norm()),
                                cosine=float(F.cosine_similarity(a, b, dim=0)),
                                rank_loss=float(rank.detach()),
                                weighted_forecast_loss=float(0.3 * auxiliary.detach()),
                            )
                        loss = loss + 0.3 * auxiliary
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
            rank_report[f"{name}-{seed}"]["first_step_gradient_probe"] = (
                gradient_probe if joint else None
            )
            dump(out / "ranking-results.json", rank_report)
        print(f"GNN1/GNN2 {seed}: {len(rank_report)} experimental runs saved", flush=True)
    stats = {}
    for key in METHODS:
        rr = [
            rank_report[f"{key}-{s}"]["end_to_end"]["mrr"]
            for s in SEEDS
            if f"{key}-{s}" in rank_report
        ]
        if rr:
            stats[key] = dict(
                seeds=len(rr),
                mean=float(np.mean(rr)),
                sd=float(np.std(rr, ddof=1)) if len(rr) > 1 else None,
            )
    dump(
        out / "method-summary.json",
        dict(end_to_end_mrr=stats, candidate_scope="RE1 temporal-only", new_independent_test=False),
    )
