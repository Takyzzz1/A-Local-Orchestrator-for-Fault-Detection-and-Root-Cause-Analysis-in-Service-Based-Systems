"""Masked-value and edge SSL with per-domain input stems and a shared GATv2 stack."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from evaluate_cohort_26r import sha, splits
from evaluate_cohort_gatv2 import DEFAULT, SEEDS, batch_frames, read_26r, save, scale_parameters
from initialize_cohort_26r import RUN, row_key
from logrca.training.cohort_gatv2 import GATv2SnapshotHead
from logrca.training.gnn1_dynamic_entity import EntityFrame
from repair_cohort_26r2_features import PATCH, read_repaired_26r2
from try_phase4x_features import BASE, MODES, acceptance, baseline_predictions

OUT = RUN / "phase4x/ssl"
SSL_EPOCHS = 6


def pretrain(domains, seed, mode):
    torch.manual_seed(seed)
    matrices = [batch_frames(histories, scale, mode) for histories, scale in domains]
    hidden = DEFAULT.hidden
    core = GATv2SnapshotHead(hidden, hidden, DEFAULT)
    core.input = nn.Identity()
    core.output = nn.Identity()
    st = nn.ModuleList(nn.Linear(frames[0].node_features.shape[1], hidden) for frames in matrices)
    dec = nn.ModuleList(nn.Linear(hidden, layer.in_features // 2) for layer in st)
    optimizer = torch.optim.AdamW([*core.parameters(), *st.parameters(), *dec.parameters()], lr=.005)
    for _ in range(SSL_EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        domain_losses = []
        for index, (frames, stem, decoder) in enumerate(zip(matrices, st, dec)):
            # Cycle snapshots deterministically so both domains contribute each epoch.
            frame = frames[_ % len(frames)]
            x = frame.node_features
            values, seen = x.chunk(2, dim=1)
            hidden_value = (torch.rand_like(values) < .25) & seen.bool()
            corrupt = torch.cat((values.masked_fill(hidden_value, 0), seen.masked_fill(hidden_value, 0)), dim=1)
            observed = frame.edge_index
            selected = EntityFrame(stem(corrupt), observed, torch.arange(len(x)))
            encoded = core((selected,), remove_edges=mode == "edge_free", allow_isolated_batch=True)
            reconstruct = decoder(encoded)
            losses = nn.functional.mse_loss(reconstruct[hidden_value], values[hidden_value])
            if mode != "edge_free" and observed.shape[1]:
                source, target = observed
                positive = (encoded[source] * encoded[target]).sum(1) / hidden**.5
                # Treat unobserved pairs as contrastive examples only. These never enter the DKG.
                candidate = torch.randint(len(x), (len(source),))
                existing = observed[0] * len(x) + observed[1]
                valid = (source != candidate) & ~torch.isin(source * len(x) + candidate, existing)
                negative = (encoded[source[valid]] * encoded[candidate[valid]]).sum(1) / hidden**.5
                if len(negative):
                    losses = losses + .1 * (nn.functional.softplus(-positive).mean() +
                                             nn.functional.softplus(negative).mean())
            domain_losses.append(losses)
        torch.stack(domain_losses).mean().backward()
        optimizer.step()
    return st[0].state_dict(), core.layers.state_dict()


def supervised(train, test, y, pretrained, task, width, seed, mode, *, model_only=False):
    torch.manual_seed(seed)
    model = GATv2SnapshotHead(train[0].node_features.shape[1], width, DEFAULT)
    model.input.load_state_dict(pretrained[0])
    model.layers.load_state_dict(pretrained[1])
    optim = torch.optim.AdamW(model.parameters(), lr=.005)
    labels = torch.from_numpy(y)
    for _ in range(12):
        model.train()
        optim.zero_grad(set_to_none=True)
        logits = model(train, remove_edges=mode == "edge_free", allow_isolated_batch=True)
        loss = (nn.functional.cross_entropy(logits, labels.long()) if task == "kind" else
                nn.functional.binary_cross_entropy_with_logits(logits[:, 0], labels.float()))
        loss.backward()
        optim.step()
    model.eval()
    if model_only:
        return model
    with torch.inference_mode():
        scores = model(test, remove_edges=mode == "edge_free", allow_isolated_batch=True)
        if task == "kind":
            scores[:, sorted(set(range(width)) - set(y))] = -torch.inf
        return scores.numpy()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(2)
    histories, classes, kind, fault, families, keys, rows = read_26r()
    old = baseline_predictions(rows, classes, BASE)
    external, _ = read_repaired_26r2()
    aux = [history for _, history, _ in external]
    aux_scale = scale_parameters(aux)
    pred = {task: {mode: np.empty(len(rows)) for mode in MODES} for task in ("kind", "fault")}
    for fit, held, _ in splits(families, keys):
        train_frames, test_frames = [histories[i] for i in fit], [histories[i] for i in held]
        scale = scale_parameters(train_frames)
        for mode in MODES:
            pretraining = [(train_frames, scale), (aux, aux_scale)]
            weights = [pretrain(pretraining, seed, mode) for seed in SEEDS]
            training, testing = batch_frames(train_frames, scale, mode), batch_frames(test_frames, scale, mode)
            for task, labels, width in (("kind", kind, len(classes)), ("fault", fault, 1)):
                scores = np.mean([supervised(training, testing, labels[fit], weights[i], task, width, seed, mode)
                                  for i, seed in enumerate(SEEDS)], axis=0)
                pred[task][mode][held] = scores.argmax(1) if task == "kind" else scores[:, 0]
        print("ssl", families[held[0]], flush=True)
    result = {task: acceptance(y, old[task], pred[task], families, task)
              for task, y in (("kind", kind), ("fault", fault))}
    OUT.mkdir(parents=True)
    with (OUT / "oof.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "group_id", "target_entity_id", "prediction_time", "family",
                         *(f"{mode}_{name}" for mode in MODES for name in ("kind", "fault_logit"))])
        for i, row in enumerate(rows):
            writer.writerow([*row_key(row), families[i], *(e for mode in MODES for e in
                (classes[int(pred["kind"][mode][i])], pred["fault"][mode][i]))])
    save(OUT / "metrics.json", {"graph_provenance": "26R tier-derived-from-verified-file plus tier-C auxiliary dev only",
         "auxiliary_nodes": sum(len(history[0].node_features) for history in aux), "seeds": SEEDS,
         "feature_amendment_sha256": sha(PATCH.read_bytes()), "ssl_epochs": SSL_EPOCHS,
         "metrics": result, "oof_sha256": sha((OUT/"oof.csv").read_bytes())})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
