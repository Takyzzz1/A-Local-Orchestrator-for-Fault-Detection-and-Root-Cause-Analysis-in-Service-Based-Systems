"""Compare frozen fusion with ranking gradients reaching the alert detector."""

import copy

import numpy as np
import torch
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump, rows
from logrca.training.final_models import forecast_records
from logrca.training.frozen_incident import detection_metrics
from logrca.training.gnn0_frozen import save_atomic
from logrca.training.v2_cross import (
    Forecast,
    Ranker,
    cohorts,
    entity_context,
    forecast_errors,
    ranking_eval,
    score_forecast,
)
from logrca.training.v2_entity import digest


def run(root, data, out, epochs):
    torch.set_num_threads(2)
    down = root / "data/processed/downstream-research-v1"
    windows = forecast_records(down, 2, 1)
    train = windows["train"]
    records = train + windows["validation"]
    x = torch.tensor(np.asarray([r[5] for r in records], dtype=np.float32))
    y = torch.tensor(np.asarray([r[6] for r in records], dtype=np.float32))
    seq = torch.cat((x, y[:, None]), 1)
    lookup = {r["entity_id"]: r["group_id"] for r in rows(data, "nodes", ["entity_id", "group_id"])}
    groups = np.asarray([lookup[r[1]] for r in records])
    assert not set(groups[: len(train)]) & set(groups[len(train) :])
    context, provenance = entity_context(
        root, data, root / "results/logrca-v2/entity", x, set(groups)
    )
    cases, truth = cohorts(records, root, data)
    normal = torch.tensor([i for i, r in enumerate(train) if not r[4]])
    valid = torch.arange(len(train), len(records))
    onset = {}
    for r in rows(down, "gnn1-phase-targets"):
        if r["phase"] == "post_injection":
            onset[r["incident_id"]] = min(
                onset.get(r["incident_id"], float("inf")), r["start_unix_seconds"]
            )
    cutoff = {r["incident_id"]: r["cutoff_unix_seconds"] for r in rows(down, "gnn2-candidates")}
    positives = {(r["incident_id"], r["entity_id"]) for r in rows(down, "gnn2-weak-targets")}
    window_eval = [
        j for j, i in enumerate(valid.tolist()) if not records[i][4] or records[i][:2] in positives
    ]
    rank_train = [
        (torch.tensor([i for _, i in candidates]), [e for e, _ in candidates].index(target))
        for candidates, target in cases["train"].values()
        if target in [e for e, _ in candidates]
    ]
    report = {}
    for seed in (1305, 1306, 1307):
        initial_path = root / f"results/logrca-v21/cross/gnn1-gat_gru_gnn0-{seed}.pt"
        initial = torch.load(initial_path, map_location="cpu", weights_only=True)
        oof_path = root / f"results/logrca-v2/cross/oof-{seed}.npz"
        with np.load(oof_path) as artifact:
            if (
                artifact["entity_ids"].tolist() != [r[1] for r in records]
                or not (artifact["fold"][: len(train)] >= 0).all()
            ):
                raise ValueError("OOF does not match training records")
            fold = artifact["fold"][: len(train)]
            if any(
                set(groups[: len(train)][fold == k]) & set(groups[: len(train)][fold != k])
                for k in set(fold)
            ):
                raise ValueError("OOF has overlapping groups")
            oof = torch.from_numpy(artifact["features"].copy())
        for mode in ("frozen", "ranking", "joint", "stop"):
            torch.manual_seed(seed)
            detector = Forecast(context.shape[-1])
            detector.load_state_dict(initial["model"])
            ranker = Ranker("weighted", context.shape[-1], False)
            detector.requires_grad_(mode != "frozen")
            params = [{"params": ranker.parameters(), "lr": 0.001}]
            if mode != "frozen":
                params.append({"params": detector.parameters(), "lr": 0.0003})
            optimizer = torch.optim.AdamW(params)
            assert (
                len(optimizer.param_groups) > 1
                and optimizer.param_groups[1]["params"][0] is next(detector.parameters())
            ) == (mode != "frozen")
            history = []
            norms = []
            steps = 0
            for _ in range(epochs):
                losses = []
                for j in torch.randperm(len(rank_train)):
                    ids, label = rank_train[j]
                    optimizer.zero_grad(set_to_none=True)
                    if mode == "frozen":
                        features = oof[ids]
                    else:
                        prediction, h = detector(x[ids], context[ids])
                        err = forecast_errors(
                            prediction, y[ids], initial["center"], initial["scale"]
                        )
                        features = torch.cat((h, err.log1p()[:, None]), 1)
                        if mode == "stop":
                            features = features.detach()
                    score = ranker(
                        seq[ids], context[ids], features, initial["center"], initial["scale"]
                    )
                    ranking = F.cross_entropy(score[None], torch.tensor([label]))
                    loss = ranking
                    if mode in {"joint", "stop"}:
                        fit = normal[torch.randint(len(normal), (64,))]
                        prediction, _ = detector(x[fit], context[fit])
                        aux = (
                            0.3
                            * forecast_errors(
                                prediction, y[fit], initial["center"], initial["scale"]
                            ).mean()
                        )
                        if not norms:
                            dp = tuple(detector.parameters())
                            a = torch.autograd.grad(
                                ranking, dp, retain_graph=True, allow_unused=True
                            )
                            b = torch.autograd.grad(aux, dp, retain_graph=True, allow_unused=True)
                            flatten = lambda gradients: torch.cat(
                                [
                                    z.flatten() if z is not None else torch.zeros_like(p).flatten()
                                    for p, z in zip(dp, gradients)
                                ]
                            )
                            a, b = flatten(a), flatten(b)
                            norms.append(
                                dict(
                                    ranking=float(a.norm()),
                                    forecast=float(b.norm()),
                                    cosine=float(F.cosine_similarity(a, b, dim=0)),
                                )
                            )
                        loss = loss + aux
                    loss.backward()
                    if not norms:
                        norms.append(
                            dict(
                                ranking=float(
                                    sum(
                                        p.grad.norm()
                                        for p in detector.parameters()
                                        if p.grad is not None
                                    )
                                )
                            )
                        )
                    torch.nn.utils.clip_grad_norm_(
                        [*detector.parameters(), *ranker.parameters()], 1.0
                    )
                    optimizer.step()
                    steps += 1
                    losses.append(float(loss.detach()))
                history.append(float(np.mean(losses)))
            detector.eval()
            scored = score_forecast(detector, initial, x, y, context, valid)
            threshold = float(initial["threshold_log1p_mse"])
            alarm = {}
            pre = set()
            all_scores = torch.zeros(len(records), 25)
            all_scores[valid] = scored
            for i, score in zip(valid.tolist(), scored[:, -1].tolist()):
                case, _, start, end, *_ = records[i]
                if score >= threshold and end <= onset[case]:
                    pre.add(case)
                if score >= threshold and start >= onset[case] and end <= cutoff[case]:
                    alarm[case] = min(alarm.get(case, float("inf")), end - onset[case])
            window = detection_metrics(
                [records[valid[i]][4] for i in window_eval],
                scored[window_eval, -1].numpy(),
                threshold,
            )
            tp, fp, n = len(alarm), len(pre), len(truth["validation"])
            metrics = dict(
                window=window,
                incident=dict(
                    precision=tp / max(1, tp + fp),
                    recall=tp / n,
                    f1=2 * tp / max(1, tp + fp + n),
                    fpr=fp / n,
                    missed=n - tp,
                    median_delay_s=float(np.median(list(alarm.values()))) if alarm else None,
                ),
            )
            rank = ranking_eval(
                ranker,
                cases["validation"],
                truth["validation"],
                seq,
                context,
                all_scores,
                initial["center"],
                initial["scale"],
                set(alarm),
            )
            checkpoint = out / f"{mode}-{seed}.pt"
            change = float(
                sum(
                    (value - initial["model"][key]).square().sum()
                    for key, value in detector.state_dict().items()
                ).sqrt()
            )
            save_atomic(
                checkpoint,
                dict(
                    detector=copy.deepcopy(detector.state_dict()),
                    ranker=ranker.state_dict(),
                    center=initial["center"],
                    scale=initial["scale"],
                    threshold=threshold,
                    mode=mode,
                    seed=seed,
                    epoch=epochs,
                    tensor_contract=dict(context=[2, 137], windows=[3, 13], detector_features=25),
                ),
            )
            report[f"{mode}-{seed}"] = dict(
                detection=metrics,
                ranking=rank,
                history=history,
                steps=steps,
                first_gradient=norms[0],
                detector_trainable=mode != "frozen",
                detector_weight_delta_l2=change,
                initial_sha256=digest(initial_path),
                oof_sha256=digest(oof_path) if mode == "frozen" else None,
                checkpoint=checkpoint.name,
                detected=sorted(alarm),
            )
            dump(
                out / "shared-detector.json",
                dict(
                    results=report,
                    provenance=provenance,
                    scope="RE1 development; fixed seed-specific pre-joint alert threshold; no Test",
                    definition="The trained detector instance produces the alert score and ranking representation",
                    fit_groups=sorted(set(groups[: len(train)])),
                    validation_groups=sorted(set(groups[len(train) :])),
                ),
            )
        print(f"V2.2 shared detector {seed}: complete", flush=True)
