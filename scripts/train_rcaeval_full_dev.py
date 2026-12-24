"""Full grouped development training for RCAEval GNN1 and GNN2."""
import argparse
import csv
import hashlib
import itertools
import os
import pickle
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch
from cryptography.fernet import Fernet
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import GATv2Conv, global_mean_pool
from torch_geometric.utils import softmax

import audit_rcaeval_rf as audit
from audit_rcaeval_uncapped_rule import z_by_channel
import run_rcaeval_nested_dev as pilot

GRID = ((.001, 16, .1, 60), (.003, 24, .2, 90))
PATIENCE = 10
BATCH_SIZE = 64
DEVICE = torch.device(os.environ.get("LOGRCA_DEVICE", "cpu"))
WIDTHS = (30, 15)


class ResidualRanker(nn.Module):
    def __init__(self, task, mode, n_frames, depth, hidden, dropout):
        super().__init__()
        self.task = task
        self.mode = mode
        self.dropout = dropout
        self.stem = nn.Sequential(nn.Linear(21 if mode == "hierarchical" else 7 + 14*n_frames, hidden),
                                  nn.LayerNorm(hidden), nn.GELU(),
                                  nn.Linear(hidden, hidden), nn.GELU())
        self.convs = nn.ModuleList(GATv2Conv(hidden, hidden, dropout=dropout) for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(depth))
        size = hidden*n_frames if mode == "hierarchical" else hidden
        self.head = nn.Linear(size, 1)

    def encode(self, x, edges):
        x = self.stem(x)
        for conv, norm in zip(self.convs, self.norms):
            x = x + F.dropout(F.gelu(norm(conv(x, edges))), self.dropout, self.training)
        return x

    def forward(self, d):
        if self.mode == "flat":
            h = self.encode(torch.cat([d.base, d.x.flatten(1)], dim=1), d.edge_index)
        else:
            h = torch.cat([self.encode(torch.cat([d.base, frame], dim=1), d.edge_index)
                           for frame in d.x.unbind(1)], dim=1)
        if self.task == "GNN1":
            return self.head(global_mean_pool(h, d.batch)).flatten()
        return softmax(self.head(h).flatten(), d.batch).clamp_min(1e-12).log()


def tensorize(record, condition, seed, task):
    d = pilot.as_data(record, condition, seed, task)
    d.base = d.base[:, 7:]  # retain anchor coverage, drop cross-system anchor levels
    return d


def assemble(records, condition, seed, task):
    return [tensorize(r, condition, seed + int(hashlib.sha256(r[0].encode()).hexdigest()[:7], 16), task)
            for r in records]


def minibatches(items, indices):
    for start in range(0, len(indices), BATCH_SIZE):
        yield Batch.from_data_list([items[int(i)] for i in indices[start:start+BATCH_SIZE]])


def loss_for(model, batch, task):
    scores = model(batch)
    if task == "GNN1":
        return F.binary_cross_entropy_with_logits(scores, batch.y.float())
    return -scores[batch.ptr[:-1] + batch.y].mean()


def fit_predict(fit, stop, test, task, mode, depth, seed, config, width):
    lr, hidden, dropout, max_epochs = config
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ResidualRanker(task, mode, 60//width, depth, hidden, dropout).to(DEVICE)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.001)
    best, best_epoch, state = float("inf"), -1, None
    for epoch in range(max_epochs):
        pilot.check_resources(audit.BASE)
        model.train()
        for batch in minibatches(fit, rng.permutation(len(fit))):
            optim.zero_grad(set_to_none=True)
            loss_for(model, batch.to(DEVICE), task).backward()
            optim.step()
        model.eval()
        with torch.no_grad():
            val = sum(float(loss_for(model, b.to(DEVICE), task))*b.num_graphs
                      for b in minibatches(stop, range(len(stop)))) / len(stop)
        if val < best - 1e-5:
            best, best_epoch = val, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(state)
    output = []
    with torch.no_grad():
        for batch in minibatches(test, range(len(test))):
            pred = model(batch.to(DEVICE)).cpu()
            if task == "GNN1":
                output.extend(torch.sigmoid(pred).tolist())
            else:
                output.extend(x.numpy() for x in torch.split(pred, batch.ptr.diff().tolist()))
    return output, best_epoch + 1, epoch + 1


def grouped_ci(records, predictions, task, groups, seed, threshold=.5):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    index = defaultdict(list)
    for i, r in enumerate(records):
        index[groups[r[0]]].append(i)
    members = list(index.values())
    pred = np.asarray(predictions) if task == "GNN1" else predictions
    if task == "GNN1":
        labels = np.asarray([r[1] for r in records])
        def metric(ix):
            return [roc_auc_score(labels[ix], pred[ix]), np.mean(pred[ix][labels[ix] == 0] >= threshold)]
    else:
        values = []
        for r, z in zip(records, pred):
            n_above = np.sum(z > z[r[1]])
            n_equal = np.sum(z == z[r[1]])
            values.append([np.clip((k-n_above)/n_equal, 0, 1) for k in (1,3)] +
                          [np.mean(1/np.arange(n_above+1,n_above+n_equal+1))])
        values = np.asarray(values)
        def metric(ix):
            return values[ix].mean(axis=0)
    point = metric(np.arange(len(records)))
    bootstrap = np.asarray([metric(np.asarray([i for j in rng.integers(len(members), size=len(members))
                                                for i in members[j]])) for _ in range(299)])
    interval = np.column_stack([point, np.quantile(bootstrap, .025, axis=0), np.quantile(bootstrap, .975, axis=0)])
    return interval.tolist(), np.asarray(point), bootstrap


def run(task):
    base = audit.BASE
    pilot.check_resources(base)
    audit_summary = base / "rf-leakage-audit" / "AUDIT_COMPLETE.json"
    if not audit_summary.is_file():
        raise RuntimeError("Finish the RF leakage audit before training")
    audit_result = json.loads(audit_summary.read_text(encoding="utf-8"))
    if audit_result["scope_task_inner_count"] != 140 or audit_result["results_sha256"] != pilot.common.digest(audit_summary.with_name("RESULTS.csv")):
        raise ValueError("RF audit is incomplete or changed")
    root = base / "phase1-taxonomy"
    projection = base / "colab-dev-projection"
    projected = projection.is_dir()
    if projected:
        manifest = json.loads((projection/"MANIFEST.json").read_text(encoding="utf-8"))
        for name, digest in manifest["sha256"].items():
            if pilot.common.digest(base/name) != digest:
                raise ValueError(f"Projection digest mismatch: {name}")
        meta = {case: (tuple(group),None,None) for case,group in manifest["groups"].items()}
        folds_file = root/"FOLDS.csv"
    else:
        seal = pilot.common.manifest(root)
        key = pilot.common.verified(root, seal, "scorer-key").read_bytes()
        cipher = Fernet(key)
        meta = audit.repeat_groups(base, key)
        folds_file = pilot.common.verified(root, seal, "FOLDS.csv")
    membership = defaultdict(set)
    for r in pilot.common.rows(folds_file):
        if r["partition"] == "holdout":
            membership[r["axis"], r["family"]].add(r["case"])
    assert len(membership) == 14
    groups = {c: row[0] for c, row in meta.items()}
    depths = (2, 3) if task == "GNN1" else (2, 3, 4, 6)
    out = base / f"{task.lower()}-full-dev-paired"
    out.mkdir()
    spec = {"task": task, "grid_lr_hidden_dropout_epoch_cap": GRID, "patience": PATIENCE, "batch_cases": BATCH_SIZE,
            "widths": WIDTHS, "depths": (0, *depths), "seeds": pilot.SEEDS,
            "groups": "system/fault/canonical service", "code_sha256": pilot.common.digest(Path(__file__)),
            "rf_audit_sha256": pilot.common.digest(audit_summary),
            "device": str(DEVICE),
            "projection_sha256": pilot.common.digest(projection/"MANIFEST.json") if projected else None,
            "temporal_spec_sha256": pilot.common.digest(root/"SPEC.json"),
            "dependency_sha256": {p.name: pilot.common.digest(p) for p in (Path(audit.__file__), Path(pilot.__file__), Path(__file__).with_name("audit_rcaeval_uncapped_rule.py"))},
            "uncapped_rule": "On GNN2, compare early-only uncapped max or persistent robust z with channel selected on fit only; verify capped reconstruction against sealed inputs.",
            "paired_ci": "299 shared bootstrap draws over repeat groups within each validation stratum. Score differences are model minus comparator; positive FAR differences are worse.",
            "loss": "GNN1 BCE; GNN2 per-case candidate softmax NLL",
            "selection": "All other families of same axis in each outer dev as inner LOFO; group-exclusive early stopping within each inner train; grid selected on mean inner scores. Configuration scores are dev selection estimates.",
            "normalization": "sealed per-series anchor median/MAD robust z, divided by fixed 30; masks for anchor coverage and each frame; drop raw anchor levels",
            "variants": "flat concatenation and shared per-frame hierarchical encoding; shared nodewise stem with zero message layers at L0; residual GATv2 above L0"}
    pilot.common.write_json(out / "SPEC.json", spec)
    (out / "SPEC.sha256").write_text(pilot.common.digest(out / "SPEC.json") + "\n")
    torch.set_num_threads(1)
    (out / "CHANGES.md").write_text(
        "| Cũ | Mới | Lý do |\n|---|---|---|\n"
        "| Hai epoch cố định và 24 ca | Tất cả ca dev hợp lệ qua các lượt LOFO nội bộ, dừng sớm theo nhóm | Huấn luyện đầy đủ |\n"
        "| GATv2 không residual và có mức neo tuyệt đối | Stem dùng chung, residual GATv2, bỏ mức neo tuyệt đối | Đối chứng L0 và giảm phụ thuộc thang đo |\n"
        "| GNN2 phân cấp xác suất nhóm và nút | Bộ mã hóa phân cấp theo khung, softmax chung trên các ứng viên | Cùng hàm mất mát xếp hạng theo ca |\n", encoding="utf-8")

    cache = {}
    output = out / "RESULTS.csv"
    with output.open("w", encoding="utf-8", newline="") as fp, (out/"PAIRED.csv").open("w", encoding="utf-8", newline="") as pf:
        writer = csv.writer(fp)
        paired_writer = csv.writer(pf)
        paired_writer.writerow(["axis","outer","inner","width","variant","depth","seed","grid",
                                "system","comparison","delta_value_ci95"])
        writer.writerow(["axis","outer","inner","width","variant","depth","condition","seed","grid",
                         "system","method","fit_cases","stop_cases","val_cases","best_epoch","last_epoch","metrics_value_ci95"])
        for (axis, outer), excluded in sorted(membership.items()):
            allowed = set(meta) - excluded
            for width in WIDTHS:
                pilot.WIDTH = width
                if projected:
                    allowed_scope = set(manifest["dev_scopes"][f"{axis}/{outer}"])
                    if allowed != allowed_scope or allowed & excluded:
                        raise ValueError("Projection contains an outer held case")
                    records = {}
                    for c in sorted(allowed):
                        with (projection/f"{c}.pkl").open("rb") as stream:
                            item = pickle.load(stream)
                        records[c] = item[task,width]
                        if task == "GNN2" and records[c]:
                            cache[width,c] = item["uncapped",width]
                else:
                    records = {c: pilot.load_case(root, seal, c, allowed, cipher, task) for c in sorted(allowed)}
                eligible = {c for c, r in records.items() if r}
                if task == "GNN2":
                    for c in sorted(eligible):
                        if (width, c) in cache:
                            continue
                        pilot.check_resources(base)
                        group, path, inject = meta[c]
                        uncapped = z_by_channel(path, inject, group[0], width, 0)
                        by_id = {audit.phase.opaque(key, f"{c}:{service}"): seq for service, seq in uncapped.items()}
                        sealed_input = pilot.common.read(pilot.common.verified(root, seal, f"inputs/{c}.json"))
                        frames = np.asarray([by_id.get(n["id"], np.full((60//width, 7), np.nan))
                                             for n in sealed_input["nodes"]])
                        if not np.allclose(np.minimum(frames,30), records[c][0][4], atol=1e-6, rtol=1e-6, equal_nan=True):
                            raise ValueError("Uncapped rule differs from the sealed observation features")
                        cache[width,c] = frames
                for (inner_axis, inner), val_family in sorted(membership.items()):
                    if inner_axis != axis or inner == outer:
                        continue
                    validation = sorted(eligible & val_family)
                    train = sorted(eligible - val_family)
                    assert not (set(validation) | set(train)) & excluded
                    if not validation:
                        continue
                    assert not {groups[c] for c in train} & {groups[c] for c in validation}
                    index = {g: i for i, g in enumerate(sorted({groups[c] for c in train}))}
                    val_records = [r for c in validation for r in records[c]]
                    for seed in pilot.SEEDS:
                        splitter = GroupShuffleSplit(n_splits=1, test_size=.15, random_state=seed)
                        a, b = next(splitter.split(train, groups=[index[groups[c]] for c in train]))
                        fit = [r for i in a for r in records[train[i]]]
                        stop = [r for i in b for r in records[train[i]]]
                        draws = defaultdict(dict)

                        def record(mode, depth, cond, grid, method, pred, best="", last=""):
                            for sys in ["all", *sorted({groups[c][0] for c in validation})]:
                                positions = [i for i,r in enumerate(val_records) if sys == "all" or groups[r[0]][0] == sys]
                                ci, point, boot = grouped_ci([val_records[i] for i in positions], [pred[i] for i in positions], task, groups, seed, 3.0 if task == "GNN1" and method == "simple" else .5)
                                draws[sys][mode,depth,cond,grid,method] = point, boot
                                writer.writerow([axis,outer,inner,width,mode,depth,cond,seed,grid,sys,method,
                                                 len(a),len(b),len({val_records[i][0] for i in positions}),best,last,ci])

                        rules = [(tuple(range(7)),"max"), (tuple(range(7)),"persistent")]

                        rules += [((i,),agg) for i in range(7) for agg in ("max","persistent")]
                        rule = max(rules, key=lambda x: audit.score(fit,audit.rule_predictions(fit,task,*x),task))
                        record("", "", "", "", "simple", audit.rule_predictions(val_records,task,*rule))
                        if task == "GNN2":
                            uncapped_fit = [(*r[:4],cache[width,r[0]],r[-1]) for r in fit]
                            uncapped_val = [(*r[:4],cache[width,r[0]],r[-1]) for r in val_records]
                            winner = max(rules, key=lambda x: audit.score(
                                uncapped_fit,audit.rule_predictions(uncapped_fit,task,*x),task))
                            record("", "", "", "", "simple_uncapped_all",
                                   audit.rule_predictions(uncapped_val,task,*rules[0]))
                            record("", "", "", "", "simple_uncapped_selected",
                                   audit.rule_predictions(uncapped_val,task,*winner))
                        for method in ("prior","RF","LR","MLP","BFS-candidate","BFS-oracle"):
                            record("", "", "", "", method, pilot.baseline(fit,val_records,task,method,seed))
                        for cond in pilot.CONDITIONS:
                            x, y, z = (assemble(rows,cond,seed,task) for rows in (fit,stop,val_records))
                            for mode, depth, (grid, config) in itertools.product(("flat","hierarchical"), (0,*depths), enumerate(GRID)):
                                if depth == 0 and cond != "graph":
                                    continue
                                pilot.check_resources(base)
                                pred,best,last = fit_predict(x,y,z,task,mode,depth,seed,config,width)
                                record(mode,depth,cond,grid,"L0" if depth == 0 else "GATv2",pred,best,last)
                                fp.flush()
                        simple = "simple" if task == "GNN1" else "simple_uncapped_all"
                        for sys, values in draws.items():
                            for (mode, depth, cond, grid, method), (point, boot) in values.items():
                                if method != "GATv2" or cond != "graph":
                                    continue
                                references = {
                                    "RF": ("", "", "", "", "RF"),
                                    simple: ("", "", "", "", simple),
                                    "L0": (mode, 0, "graph", grid, "L0"),
                                    "edge-free": (mode, depth, "edge-free", grid, "GATv2"),
                                    "shuffled": (mode, depth, "shuffled", grid, "GATv2"),
                                }
                                for comparator, key in references.items():
                                    ref, ref_boot = values[key]
                                    delta = np.column_stack([point-ref, np.quantile(boot-ref_boot, .025, axis=0),
                                                             np.quantile(boot-ref_boot, .975, axis=0)])
                                    paired_writer.writerow([axis,outer,inner,width,mode,depth,seed,grid,sys,comparator,delta.tolist()])
                        pf.flush()
                    print(task, axis, outer, width, inner, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["GNN1","GNN2"])
    run(parser.parse_args().task)
