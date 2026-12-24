"""Train incident detection and weakly supervised ranking on frozen LogRCA evidence."""

from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from logrca.preprocessing.gnn0_graph import dump, rows
from logrca.training.gnn0_frozen import Attention, SEED, save_atomic

HISTORY = 3


def chronology(batch, windows, device):
    previous = (
        torch.arange(batch * windows, device=device).reshape(batch, windows)[:, :-1].flatten()
    )
    return torch.stack((previous, previous + 1))


class PhaseModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Linear(width, 24)
        self.gat = Attention(24, 2)
        self.gru = nn.GRU(24, 24, batch_first=True)
        self.head = nn.Linear(24, 2)

    def forward(self, sequence):
        shape = sequence.shape
        encoded = self.gat(
            self.encoder(sequence.flatten(0, 1)), chronology(shape[0], shape[1], sequence.device)
        )
        state = self.gru(encoded.reshape(shape[0], shape[1], -1))[1][-1]
        return self.head(state), state


class RootRanker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Linear(width, 24)
        self.layers = nn.ModuleList([Attention(24, 2), Attention(24, 2)])
        self.head = nn.Linear(24, 1)

    def forward(self, x):
        batch, windows, _ = x.shape
        h = self.encoder(x.flatten(0, 1))
        edges = chronology(batch, windows, x.device)
        for layer in self.layers:
            h = layer(h, edges)
        at_cutoff = h.reshape(batch, windows, -1)[:, -1]
        return self.head(at_cutoff).flatten(), at_cutoff


def load_inputs(source, require_targets=True):
    phases = (
        {
            (r["entity_id"], r["start_unix_seconds"]): r["phase"]
            for r in rows(source, "gnn1-phase-targets")
        }
        if require_targets
        else {}
    )
    by_entity = defaultdict(list)
    for r in rows(source, "gnn1-temporal-windows"):
        by_entity[r["entity_id"]].append(r)
    phase_data = defaultdict(list)
    last_sequences = {}
    for entity, windows in by_entity.items():
        windows.sort(key=lambda r: r["start_unix_seconds"])
        for i in range(HISTORY - 1, len(windows)):
            block = windows[i - HISTORY + 1 : i + 1]
            if any(
                a["end_unix_seconds"] != b["start_unix_seconds"] for a, b in zip(block, block[1:])
            ):
                continue
            window = block[-1]
            stack = np.stack([measurement(r) for r in block])
            if require_targets:
                label = int(phases[entity, window["start_unix_seconds"]] == "post_injection")
                phase_data[window["split"]].append((stack, label))
            last_sequences[entity] = (stack, window["end_unix_seconds"])
    positives = (
        {(r["incident_id"], r["entity_id"]) for r in rows(source, "gnn2-weak-targets")}
        if require_targets
        else set()
    )
    incident = defaultdict(list)
    for row in rows(source, "gnn2-candidates"):
        entity = row["entity_id"]
        recent = last_sequences.get(entity)
        if recent is not None and recent[1] <= row["cutoff_unix_seconds"]:
            case = row["incident_id"]
            incident[row["split"], case].append(
                (entity, recent[0], int((case, entity) in positives))
            )
    cases = defaultdict(list)
    for (split, case), records in sorted(incident.items()):
        if (require_targets and sum(r[2] for r in records) != 1) or len(records) < 2:
            continue
        cases[split].append(
            (
                case,
                [r[0] for r in records],
                torch.tensor(np.stack([r[1] for r in records])),
                next((i for i, r in enumerate(records) if r[2]), None),
            )
        )
    data = {
        split: (
            torch.tensor(np.stack([r[0] for r in examples])),
            torch.tensor([r[1] for r in examples]),
        )
        for split, examples in phase_data.items()
    }
    return data, cases


def measurement(row):
    values = np.array([v if v is not None else 0.0 for v in row["values"]], dtype=np.float32)
    mask = np.array([v is not None for v in row["values"]], dtype=np.float32)
    return np.r_[
        np.sign(values) * np.log1p(np.abs(values)),
        mask,
        np.float32(np.log1p(row["last_observation_age_seconds"])),
    ]


def ranking_metrics(rank, cases):
    orders = []
    exported = {}
    with torch.no_grad():
        for incident, entities, x, target in cases:
            logits = rank(x)
            order = logits.argsort(descending=True).tolist()
            orders.append(order.index(target) + 1)
            exported[incident] = [
                {"entity_id": entities[i], "score": float(logits[i])} for i in order
            ]
    positions = np.asarray(orders)
    return dict(
        incidents=len(positions),
        mrr=float(np.mean(1 / positions)),
        hit_at_1=float(np.mean(positions == 1)),
        hit_at_3=float(np.mean(positions <= 3)),
    ), exported


def rank_logits(mode, ranker, phase_model, fusion, blend, x):
    if mode == "independent":
        return ranker(x)[0]
    phase_logits, phase_hidden = phase_model(x)
    fault = phase_logits.softmax(1)[:, 1]
    if mode == "sequential":
        fault_column = fault[:, None, None].expand(-1, x.shape[1], 1)
        return ranker(torch.cat((x, fault_column), dim=2))[0]
    score, rank_hidden = ranker(x)
    if mode == "weighted":
        return blend.sigmoid() * score + (1 - blend.sigmoid()) * phase_logits[:, 1]
    dense = fusion(torch.cat((rank_hidden, phase_hidden), dim=1)).flatten()
    return dense + blend.sigmoid() * score if mode == "hybrid" else dense


def train(root: Path, graph: Path, output: Path, epochs: int):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    source = root / "data/processed/downstream-research-v1"
    shutil.copyfile(graph / "adjacency.parquet", output / "kg-snapshots.parquet")
    old_events = pq.read_table(source / "kg-relation-events.parquet").to_pylist()
    split = {r["entity_id"]: r["split"] for r in rows(graph, "nodes", ["entity_id", "split"])}
    old_events = [
        dict(r, split=split[r["source_entity_id"]])
        for r in old_events
        if split.get(r["source_entity_id"]) == split.get(r["target_entity_id"])
        and r["source_entity_id"] in split
    ]
    import pyarrow as pa

    pq.write_table(pa.Table.from_pylist(old_events), output / "kg-relation-events.parquet")
    phase, cases = load_inputs(source)
    train_x, train_y = phase["train"]
    valid_x, valid_y = phase["validation"]
    width = train_x.shape[-1]
    detector = PhaseModel(width)
    phase_opt = torch.optim.AdamW(detector.parameters(), lr=0.001)
    phase_history = []
    phase_best = -1.0
    for epoch in range(1, min(epochs, 12) + 1):
        detector.train()
        loss_sum = 0.0
        for ids in torch.randperm(len(train_y)).split(1024):
            phase_opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(detector(train_x[ids])[0], train_y[ids])
            loss.backward()
            phase_opt.step()
            loss_sum += float(loss.detach()) * len(ids)
        detector.eval()
        with torch.no_grad():
            logits, _ = detector(valid_x)
            pred = logits.argmax(1)
            mat = torch.bincount(valid_y * 2 + pred, minlength=4).reshape(2, 2)
            f1 = float((2 * mat.diag() / (mat.sum(1) + mat.sum(0)).clamp_min(1)).mean())
            phase_history.append(
                dict(
                    epoch=epoch,
                    loss=loss_sum / len(train_y),
                    validation_loss=float(F.cross_entropy(logits, valid_y)),
                    macro_f1=f1,
                    confusion_matrix=mat.tolist(),
                )
            )
        if f1 > phase_best:
            phase_best = f1
            save_atomic(
                output / "gnn1-best.pt", dict(model=detector.state_dict(), width=width, seed=SEED)
            )
    detector.load_state_dict(torch.load(output / "gnn1-best.pt", weights_only=True)["model"])
    detector.eval()
    dump(output / "gnn1-history.json", phase_history)
    initial = detector.state_dict()
    configurations = ("independent", "sequential", "weighted", "dense", "hybrid", "joint")
    summaries = {}
    for mode in configurations:
        torch.manual_seed(SEED)
        phase_model = PhaseModel(width)
        if mode != "joint":
            phase_model.load_state_dict(initial)
            phase_model.eval()
            phase_model.requires_grad_(False)
        ranker = RootRanker(width + (1 if mode == "sequential" else 0))
        fusion = nn.Linear(48, 1)
        blend = nn.Parameter(torch.zeros(()))
        params = list(ranker.parameters()) + list(fusion.parameters()) + [blend]
        if mode == "joint":
            params += list(phase_model.parameters())
        optim = torch.optim.AdamW(params, lr=0.001)

        def rank(x):
            return rank_logits(mode, ranker, phase_model, fusion, blend, x)

        history = []
        best = -1.0
        for epoch in range(1, min(epochs, 12) + 1):
            ranker.train()
            if mode == "joint":
                phase_model.train()
            total = 0.0
            for j in torch.randperm(len(cases["train"])).tolist():
                _, _, sequence, target = cases["train"][j]
                optim.zero_grad(set_to_none=True)
                loss = F.cross_entropy(rank(sequence)[None, :], torch.tensor([target]))
                if mode == "joint":
                    idx = torch.randint(len(train_y), (64,))
                    loss = loss + 0.3 * F.cross_entropy(phase_model(train_x[idx])[0], train_y[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                optim.step()
                total += float(loss.detach())
            phase_model.eval()
            ranker.eval()
            evaluated, ranked = ranking_metrics(rank, cases["validation"])
            history.append(dict(epoch=epoch, loss=total / len(cases["train"]), **evaluated))
            if evaluated["mrr"] > best:
                best = evaluated["mrr"]
                summaries[mode] = dict(epoch=epoch, **evaluated)
                dump(output / f"{mode}-validation-ranking.json", ranked)
                save_atomic(
                    output / f"{mode}-best.pt",
                    dict(
                        ranker=ranker.state_dict(),
                        phase=phase_model.state_dict(),
                        fusion=fusion.state_dict(),
                        blend=blend.detach(),
                        seed=SEED,
                        mode=mode,
                        width=width,
                    ),
                )
        dump(output / f"{mode}-history.json", history)
        print(f"{mode}: MRR Validation {best:.4f}", flush=True)
    action_count = pq.ParquetFile(source / "gnn3-reference-actions.parquet").metadata.num_rows
    dump(
        output / "research.json",
        dict(
            gnn1_validation_best_macro_f1=phase_best,
            gnn2=summaries,
            phase_windows={k: len(v[1]) for k, v in phase.items()},
            ranking_incidents={k: len(v) for k, v in cases.items()},
            service_adjacency_edges=0,
            model_edges="observed adjacent windows, directed past to future",
            supervision="RCAEval RE1-SS; weak root-cause labels",
            gnn3=dict(
                reference_actions=action_count,
                status="abstain" if not action_count else "reference_available",
            ),
            kg_snapshot_edges=pq.ParquetFile(output / "kg-snapshots.parquet").metadata.num_rows,
            kg_relation_events=len(old_events),
            seed=SEED,
            test="locked",
        ),
    )
