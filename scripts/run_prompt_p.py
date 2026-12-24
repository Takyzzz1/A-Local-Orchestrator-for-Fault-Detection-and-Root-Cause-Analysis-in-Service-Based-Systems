"""Development-only temporal ablation with the registered Prompt A inputs."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter, process_time

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch_geometric.data import Batch

import run_rw_shared_encoder as gat
import train_base_models as base
import run_prompt_b as fusion
import run_prompt_c as calibration
from rcaeval_disk_guard import check_resources

OUT = Path("experiments/logrca-prompt-p-gru")
TASKS = ("root", "fault", "impact")
BRANCHES = ("A0", "A1", "A2", "A3", "A4")
GRID = ((16, 0.), (16, .1), (32, 0.), (32, .1))
SPLITS = gat.rw.blind.PHASE / "SPLITS.json"
SOURCE = gat.rw.blind.SOURCE


def lock():
    for name in ("PREREG.md", "PREREG.sha256", "INPUTS.sha256"):
        path = OUT / name
        stored = subprocess.check_output(["git", "show", f"HEAD:{path.as_posix()}"])
        if stored != path.read_bytes():
            raise ValueError(f"Uncommitted registration: {path}")
    if gat.digest(OUT / "PREREG.md") != (OUT / "PREREG.sha256").read_text().strip():
        raise ValueError("Registration digest differs")
    for row in (OUT / "INPUTS.sha256").read_text().splitlines():
        sha, name = row.split(maxsplit=1)
        if gat.digest(name) != sha:
            raise ValueError(f"Input changed: {name}")


def validate_clock(rows):
    expected = {(side, width) for side in ("normal", "fault") for width in (15, 30)}
    expected.add(("anchor", 0))
    if {(r["side"], int(r["width_seconds"])) for r in rows} != expected:
        raise ValueError("Missing window provenance")
    if len(rows) != len(expected):
        raise ValueError("Duplicate window provenance")
    for row in rows:
        start, end = {"normal": (-60, 0), "fault": (0, 60), "anchor": (-180, -60)}[row["side"]]
        last = float(row["last_input_relative_s"])
        if int(row["violations"]) or not start <= last < end:
            raise ValueError("Telemetry outside the registered window")


def channel_frames(values):
    z = np.asarray(values, dtype=np.float32)
    if z.ndim != 3 or z.shape[1:] != (4, 7):
        raise ValueError(f"Expected four 15-second frames and seven channels; got {z.shape}")
    present = np.isfinite(z)
    if np.isinf(z).any() or ((z[present] < 0) | (z[present] > 30)).any():
        raise ValueError("Unexpected robust z")
    return np.concatenate((np.where(present, z, 0) / 30, present), axis=2).astype(np.float32)


def read_sequences(data, cases):
    audit = defaultdict(list)
    with (SOURCE / "CUTOFF_AUDIT.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["case"] in cases:
                audit[row["case"]].append(row)
    seal = gat.rw.blind.phase.pilot.common.manifest(SOURCE)
    verified = gat.rw.blind.phase.pilot.common.verified
    out = {}
    missing = defaultdict(lambda: [0, 0])
    for case in sorted(cases):
        validate_clock(audit[case])
        ids = data[case]["ids"]
        early = json.loads(verified(SOURCE, seal, f"inputs/{case}.json").read_bytes())
        pair = json.loads(verified(SOURCE, seal, f"gnn1-inputs/{case}.json").read_bytes())
        if early["case"] != case or pair["case"] != case or [n["id"] for n in early["nodes"]] != ids:
            raise ValueError("Misaligned case or node identity")
        slots = {n["id"]: n["values"]["15"] for n in pair["nodes"]}
        if set(slots) != set(ids) or len(slots) != len(pair["nodes"]):
            raise ValueError("Paired service catalog differs")
        values = {"early": [n["frames"]["15"] for n in early["nodes"]]}
        values.update({i: [slots[n][i] for n in ids] for i in (0, 1)})
        for slot, z in values.items():
            seq = channel_frames(z)
            count = missing[str(slot)]
            count[0] += int((seq[:, :, 7:] == 0).sum())
            count[1] += seq[:, :, 7:].size
            out[case, slot] = seq
    return out, dict(cases=len(cases), frames_per_slot=4, missing=dict(missing))


def onset(seq):
    marked = (seq[:, :, :7] > .1).any(axis=2)
    first = np.where(marked, np.arange(4)[None, :], 4).min(axis=1)
    earliest = first.min()
    rank = rankdata(first, method="dense") - 1
    return np.column_stack((first/4, rank/4, (first-earliest)/4)).astype(np.float32)


def permute(seq, key, seed):
    raw = hashlib.sha256(f"{seed}/{key}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(raw[:8], "little"))
    orders = [rng.permutation(4) for _ in seq]
    for order in orders:
        if np.array_equal(order, np.arange(4)):
            order[:] = (1, 2, 3, 0)
    return seq[np.arange(len(seq))[:, None], orders]


class TemporalNet(nn.Module):
    def __init__(self, features, task, depth, branch, hidden, dropout):
        super().__init__()
        self.gru = nn.GRU(14, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        outputs = 3 if task == "impact" else 1
        self.task = task
        self.core = (base.NodeMLP(features + hidden, task, outputs) if branch == "A4" else
                     gat.WholeNetwork(features + hidden, gat.EncoderConfig(depth=depth), {task: outputs}))
        self.mlp = branch == "A4"

    def forward(self, graph):
        _, state = self.gru(graph.sequence)
        graph.x = torch.cat((graph.x, self.dropout(state[-1])), dim=1)
        return self.core(graph) if self.mlp else self.core(graph, self.task)


def prepare(task, fit, val, params, seed, sequences):
    rows = gat.rows(task, "rcaeval", fit, val, seed)
    k, alpha, depth = (params[x] for x in ("k", "alpha", "depth"))
    graphs = gat.features(rows[0][0], rows[1][0], "full", k, alpha, seed)
    seq = [[sequences[tuple(key) if task == "fault" else (key, "early")] for key in row[1]]
           for row in rows]
    if any(len(x) != len(a.x) for aa, ss in zip(graphs, seq, strict=True)
           for a,x in zip(aa,ss,strict=True)):
        raise ValueError("Temporal feature rows lost graph alignment")
    return rows, graphs, seq, depth


def metric(task, keys, predictions, truth):
    scores = gat.metrics(task, "rcaeval", keys, predictions, truth)
    if task == "fault":
        ok = defaultdict(list)
        for (case, _), logit, label in zip(keys, predictions, truth, strict=True):
            ok[case].append((logit >= 0) == label)
        scores["both_correct"] = float(np.mean([all(v) for v in ok.values()]))
    if task == "impact":
        y = np.concatenate([t[t >= 0] for t in truth])
        z = np.concatenate([v[t >= 0] for v, t in zip(predictions, truth, strict=True)])
        scores["ap_pair"] = float(average_precision_score(y, z)) if y.any() else None
    return scores


def predict(task, bundle, branch, seed, hyper):
    rows, graphs, sequences, depth = bundle
    prepared = []
    start = process_time()
    for original, seqs, row in zip(graphs, sequences, rows, strict=True):
        part = []
        for g, seq, key in zip(original, seqs, row[1], strict=True):
            item = g.clone()
            if branch == "A1":
                item.x = torch.cat((item.x, torch.from_numpy(onset(seq))), dim=1)
            elif branch in ("A2", "A3", "A4"):
                item.sequence = torch.from_numpy(permute(seq, key, seed) if branch == "A3" else seq)
            part.append(item)
        prepared.append(part)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    temporal = branch in ("A2", "A3", "A4")
    width = prepared[0][0].x.shape[1]
    if temporal:
        model = TemporalNet(width, task, depth, branch, *hyper)
    else:
        model = gat.WholeNetwork(width, gat.EncoderConfig(depth=depth), {task: 3 if task == "impact" else 1})
    def forward(g):
        return model(g) if temporal else model(g, task)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    x, v = prepared
    for _ in range(gat.EPOCHS):
        check_resources(OUT)
        for ix, graph in gat.rw.app.batches(x, rng.permutation(len(x)).tolist()):
            opt.zero_grad(set_to_none=True)
            logits = forward(graph)
            loss = gat.rw.app.loss(task, logits, [rows[0][2][i] for i in ix], graph.ptr)
            if loss is not None:
                loss.backward()
                opt.step()
    training = process_time() - start
    output = []
    with torch.inference_mode():
        model.eval()
        for _, graph in gat.rw.app.batches(v, list(range(len(v)))):
            z = forward(graph)
            output.extend(z.tolist() if task == "fault" else [a.numpy() for a in z.split(graph.ptr.diff().tolist())])
        examples = [Batch.from_data_list([g]) for g in v[:5]]
        for g in examples:
            forward(g.clone())
        start = perf_counter()
        for _ in range(3):
            for g in examples:
                forward(g.clone())
        milliseconds = (perf_counter() - start) * 1000 / (3 * len(examples))
    return output, dict(cpu_seconds=training, inference_ms_per_window=milliseconds,
                        parameters=sum(a.numel() for a in model.parameters()), config=hyper)


def select(task, fit, params, seed, sequences):
    cuts = gat.cuts(task, "rcaeval", fit, selection=True)
    if not cuts:
        return {"A2": GRID[0], "A4": GRID[0]}
    a,b = cuts[0]
    bundle = prepare(task,a,b,params,seed,sequences)
    keys, truth = bundle[0][1][1:]
    result = {}
    for branch in ("A2", "A4"):
        candidates = []
        for hyper in GRID:
            scores, cost = predict(task,bundle,branch,seed,hyper)
            val = metric(task,keys,scores,truth)
            main = val["ap_pair" if task == "impact" else "primary"]
            candidates.append((-1 if main is None else main, hyper, cost["cpu_seconds"]))
        result[branch] = max(candidates,key=lambda c:(c[0],-c[1][0],-c[1][1]))[1]
        result[branch+"_grid"] = candidates
    return result


def read(path):
    if gat.digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError(f"Bad SHA-256: {path}")
    with gzip.open(path,"rt",encoding="utf-8") as f:
        return json.load(f)


def write(path, obj):
    temp = path.with_suffix(".partial")
    with gzip.open(temp,"wt",encoding="utf-8",compresslevel=3) as f:
        json.dump(obj,f,separators=(",",":"),allow_nan=False)
    temp.replace(path)
    path.with_suffix(".sha256").write_text(gat.digest(path)+"\n",encoding="ascii")


def fit_job(path, sequences, a0_only=False):
    reference = base.report.payload(path)
    task, seed = reference["task"], reference["seed"]
    fit, val = reference["fit"], reference["val"]
    expected_fit, expected_val = base.expected_scope(reference)
    base.report.same_scope(reference, expected_fit, expected_val)
    groups = lambda ids: set(gat.groups(task, "rcaeval", ids))
    if set(fit)&set(val) or groups(fit)&groups(val):
        raise ValueError("Outer training and validation overlap")
    seen = set()
    for block in reference["oof"]:
        a, b = block["train"], block["predict"]
        if set(a)|set(b)!=set(fit) or set(a)&set(b) or groups(a)&groups(b) or seen&set(b):
            raise ValueError("Invalid Prompt A OOF training scope")
        seen.update(b)
    if seen!=set(fit):
        raise ValueError("Incomplete Prompt A OOF scope")
    if reference["node_ids"]!=gat.node_ids(task,"rcaeval",fit+val):
        raise ValueError("Prompt A node order differs")
    target = OUT / (path.stem.replace("BASE-","P-",1)+".json.gz")
    if target.exists() and not a0_only:
        read(target)
        return
    check_resources(OUT)
    bundle = prepare(task,fit,val,reference,seed,sequences)
    scores,cost = predict(task,bundle,"A0",seed,None)
    ref = reference["logits"]["GATv2_FULL"]
    drift = max(float(np.max(np.abs(np.asarray(x)-np.asarray(y)))) for x,y in zip(scores,ref,strict=True))
    keys, truth = bundle[0][1][1:]
    if json.loads(json.dumps(keys)) != reference["keys"]:
        raise ValueError("Validation rows differ from A0 reference")
    current = metric(task,keys,scores,truth)
    expected = metric(task,keys,ref,truth)
    print(path.name,"A0",current["primary"],"reference",expected["primary"],"logit drift",drift,
          "CPU",round(cost["cpu_seconds"],2),flush=True)
    measures = ("primary","hit3","mrr") if task=="root" else ("primary","both_correct") if task=="fault" else ("ap_pair",)
    if any((current[m] is None)!=(expected[m] is None) or
           current[m] is not None and abs(current[m]-expected[m])>.001 for m in measures):
        raise RuntimeError("BLOCKED: A0 did not reproduce stored Prompt A scores")
    if a0_only:
        write(OUT/"A0_SMOKE.json.gz",dict(file=path.name,current=current,reference=expected,cost=cost,drift=drift))
        return
    evidence = {"A0":dict(logits=gat.freeze_value(scores),metrics=current,cost=cost)}
    chosen = select(task,fit,reference,seed,sequences)
    cfg = {"A0":None, "A1":None, "A2":chosen["A2"], "A3":chosen["A2"], "A4":chosen["A4"]}
    for branch in BRANCHES[1:]:
        z,c = predict(task,bundle,branch,seed,cfg[branch])
        evidence[branch] = dict(logits=gat.freeze_value(z),metrics=metric(task,keys,z,truth),cost=c)
    oof=[]
    for section in reference["oof"]:
        a,b = section["train"],section["predict"]
        if set(a)&set(b) or set(gat.groups(task,"rcaeval",a))&set(gat.groups(task,"rcaeval",b)):
            raise ValueError("OOF training/prediction group overlap")
        inner = prepare(task,a,b,section,seed,sequences)
        sel = select(task,a,section,seed,sequences)
        by = {"A0":None, "A1":None, "A2":sel["A2"], "A3":sel["A2"], "A4":sel["A4"]}
        logits = {}
        costs = {}
        for branch in BRANCHES:
            raw,cost = predict(task,inner,branch,seed,by[branch])
            logits[branch] = gat.freeze_value(raw)
            costs[branch] = cost
        oof.append(dict(train=a,predict=b,keys=section["keys"],logits=logits,cost=costs))
    write(target,dict(task=task,seed=seed,axis=reference["axis"],outer=reference["outer"],fit=fit,val=val,
                      keys=reference["keys"],source=path.as_posix(),A0_max_logit_delta=drift,
                      grid=chosen,results=evidence,oof=oof))
    print("complete",target.name,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    lock()
    check_resources(OUT)
    folds=json.loads(SPLITS.read_bytes())["folds"]
    cases={c for f in folds for k in ("fit","val") for c in f[k]}
    temporal=gat.rw.temporal_data()
    gat.datasets_init(temporal,[],{})
    sequence, stats=read_sequences(temporal["data"],cases)
    if not (OUT/"SEQUENCES.json.gz").exists():
        write(OUT/"SEQUENCES.json.gz",stats)
    print(stats,flush=True)
    jobs=[base.OUT/f"BASE-rcaeval-{task}-{f['axis']}-{f['outer']}-{seed}.json"
          for task in TASKS for f in folds for seed in (1305,1306,1307)]
    if args.smoke:
        fit_job(base.OUT/"BASE-rcaeval-root-system-OB-1305.json",sequence,a0_only=True)
    else:
        for path in jobs:
            fit_job(path,sequence)


if __name__ == "__main__":
    main()
