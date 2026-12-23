"""Nested grouped CPU evaluation for the preregistered GNN-P v2 study."""
import csv
import json
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv

import replay_rcaeval_blind_dev as blind
from count_rcaeval_gnnp_v2 import OUT
from prepare_rcaeval_phase1 import canonical, opaque
from run_rcaeval_phase_b import shuffle
from train_rcaeval_full_dev import minibatches

SEEDS = (1305, 1306, 1307)
PLAY = ("oracle", "rf_top1")
CASES = {}
VALIDATION_ROOTS = {}


def read_records(path):
    with path.open(encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def prepare(labels):
    source = blind.SOURCE
    seal = blind.phase.pilot.common.manifest(source)
    key = blind.phase.pilot.common.verified(source, seal, "scorer-key").read_bytes()
    clock = defaultdict(list)
    for row in blind.rows(blind.phase.pilot.common.verified(source, seal, "CUTOFF_AUDIT.csv")):
        clock[row["case"]].append(row)
    index = blind.observation_index(key, set(labels))
    groups = {}
    for manifest in sorted(blind.BASE.glob("parquet-*/validation.json")):
        for row in blind.read(manifest)["cases"]:
            name = opaque(key, row["case_id"])
            groups[name] = (row["system"], row["fault_type"], canonical(row["system"], row["root_service"]))
    prepared = {}
    for case, observation in index.items():
        blind.phase.pilot.check_resources(blind.BASE)
        ids, early = blind.build_inputs(case, observation, key, seal, clock[case])
        n = len(ids)
        lookup = {item:i for i,item in enumerate(ids)}
        label = labels[case]
        target = np.full((n,3), -1, dtype=np.int8)
        finite = np.isfinite(early["uncapped"])
        maximum = np.max(np.where(finite, early["uncapped"], -1), axis=(1,2))
        normal = finite.any(axis=(1,2)) & (maximum < 3)
        for item in label["targets"]:
            i = lookup[item["node"]]
            assert normal[i] == item["early_normal"]
            target[i] = [-1 if y is None else y for y in item["labels"]]
        base = blind.phase.pilot.diagnostic_features(
            (case,0,early["edges"],early["anchor"],early["frames"],None),"GNN2")[0]
        rf = np.column_stack((base[:,:21],base[:,-1],early["static"]))
        x = np.column_stack((np.nan_to_num(early["anchor"],nan=0), np.isfinite(early["anchor"]),
            np.nan_to_num(early["frames"],nan=0).reshape(n,-1), np.isfinite(early["frames"]).reshape(n,-1),
            np.log1p(np.maximum(maximum,0)))).astype(np.float32)
        prepared[case] = dict(case=case, ids=ids, group=groups[case], oracle=lookup[label["oracle"]],
            target=target, normal=normal, maximum=maximum, x=x, edges=early["edges"], root_x=rf)
        if len(prepared)%100 == 0:
            print(f"Prepared {len(prepared)} cases",flush=True)
    return prepared


def grouped(ids):
    raw = [CASES[c]["group"] for c in ids]
    lookup = {g:i for i,g in enumerate(sorted(set(raw)))}
    for a,b in GroupKFold(n_splits=2).split(ids,groups=[lookup[g] for g in raw]):
        yield [ids[i] for i in a],[ids[i] for i in b]


def predict_root(train, val):
    rows = [CASES[c] for c in train]
    y = np.concatenate([np.arange(len(x["ids"]))==x["oracle"] for x in rows])
    rf = blind.phase.model().fit(np.concatenate([x["root_x"] for x in rows]),y)
    return {c:int(np.argmax(rf.predict_proba(CASES[c]["root_x"])[:,1])) for c in val}


def crossfit(ids):
    result = {}
    for train,val in grouped(ids):
        result.update(predict_root(train,val))
    return result


def features(row, root):
    n = len(row["ids"])
    edges = row["edges"]
    bfs = blind.phase.pilot.bfs
    return np.column_stack((row["x"],bfs(edges,n,root)/n,
                            bfs([(v,u) for u,v in edges],n,root)/n,
                            np.arange(n)==root)).astype(np.float32)


def data(case, root, condition, seed, with_targets=False):
    row = CASES[case]
    edges = row["edges"]
    if condition=="shuffled":
        edges = shuffle(edges,seed+int(case[:8],16))[0]
    n = len(edges)
    pairs = edges + [(v,u) for u,v in edges]
    d = Data(x=torch.from_numpy(features(row,root)),edge_index=torch.tensor(
        pairs,dtype=torch.long).reshape(-1,2).T.contiguous(),
        edge_attr=torch.from_numpy(np.repeat(np.eye(2,dtype=np.float32),n,axis=0)))
    if with_targets:
        d.y = torch.tensor(np.where(row["normal"][:,None],row["target"],-1),dtype=torch.float32)
    return d


class DirectedImpact(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(width,16),nn.LayerNorm(16),nn.GELU(),nn.Linear(16,16),nn.GELU())
        self.edges = nn.ModuleList(GATv2Conv(16,16,edge_dim=2,dropout=.1,fill_value=0.) for _ in range(depth))
        self.norms = nn.ModuleList(nn.LayerNorm(16) for _ in range(depth))
        self.head = nn.Linear(16,3)

    def forward(self,batch):
        x = self.stem(batch.x)
        for conv,norm in zip(self.edges,self.norms,strict=True):
            x = x + nn.functional.dropout(nn.functional.gelu(norm(conv(x,batch.edge_index,batch.edge_attr))),
                                            .1,self.training)
        return self.head(x)


def train_graph(train, evaluate, depth, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    selected = [x for x in train if (x.y>=0).any()]
    if not selected:
        return [[np.zeros((x.num_nodes,3)) for x in items] for items in evaluate]
    model = DirectedImpact(train[0].x.shape[1],depth)
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    batches = list(minibatches(selected,range(len(selected))))
    # The graphs are small. Reuse deterministic batches and shuffle their traversal each epoch.
    for _ in range(60):
        blind.phase.pilot.check_resources(blind.BASE)
        model.train()
        for j in rng.permutation(len(batches)):
            batch = batches[j]
            opt.zero_grad(set_to_none=True)
            good = batch.y>=0
            loss = nn.functional.binary_cross_entropy_with_logits(model(batch)[good],batch.y[good])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return [[p.numpy() for batch in minibatches(items,range(len(items)))
                 for p in model(batch).sigmoid().split(batch.ptr.diff().tolist())] for items in evaluate]


def score(ids, predictions, h, fresh):
    per_case, prevalence, y, p = [], [], [], []
    for c,scores in zip(ids,predictions,strict=True):
        r = CASES[c]
        valid = r["target"][:,h]>=0
        if fresh:
            valid &= r["normal"]
        labels = r["target"][valid,h]
        values = scores[valid,h]
        if len(labels):
            prevalence.append(float(labels.mean()))
            y.extend(labels)
            p.extend(values)
            if labels.any():
                per_case.append(float(average_precision_score(labels,values)))
    return dict(cases=len(ids),measurable_cases=len(prevalence),positive_cases=len(per_case),nodes=len(y),
        positives=int(np.count_nonzero(y)),ap_case=float(np.mean(per_case)) if per_case else None,
        ap_pooled=float(average_precision_score(y,p)) if per_case else None,
        prevalence=float(np.mean(prevalence)) if prevalence else None)


def predict_baseline(train, evaluating, train_root, evaluation_roots, kind, seed):
    x = np.concatenate([features(CASES[c],train_root[c]) for c in train])
    y = np.concatenate([np.where(CASES[c]["normal"][:,None],CASES[c]["target"],-1) for c in train])
    result = [[np.zeros((len(CASES[c]["ids"]),3)) for c in evaluating] for _ in evaluation_roots]
    for h in range(3):
        valid = y[:,h]>=0
        t = y[valid,h]
        if len(np.unique(t))<2:
            for mode in result:
                for p in mode:
                    p[:,h] = float(t.mean()) if len(t) else 0.
            continue
        estimator = (blind.phase.model().set_params(random_state=seed) if kind=="RF" else
            make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(12,),max_iter=200,random_state=seed)))
        estimator.fit(x[valid],t)
        for i,roots in enumerate(evaluation_roots):
            for j,c in enumerate(evaluating):
                result[i][j][:,h] = estimator.predict_proba(features(CASES[c],roots[c]))[:,1]
    return result


def initialize(dataset, root_predictions):
    global CASES, VALIDATION_ROOTS
    CASES, VALIDATION_ROOTS = dataset, root_predictions
    torch.set_num_threads(1)


def run_fold(fold):
    axis,outer = fold["axis"],fold["outer"]
    train,val = fold["fit"],fold["val"]
    start = perf_counter()
    nested = defaultdict(list)
    for a,b in grouped(train):
        train_root = crossfit(a)
        val_root = predict_root(a,b)
        for seed in SEEDS:
            x = [data(c,train_root[c],"real",seed,True) for c in a]
            y = [data(c,val_root[c],"real",seed) for c in b]
            for depth in (2,3):
                predictions, = train_graph(x,[y],depth,seed)
                m = [score(b,predictions,h,True)["ap_case"] for h in range(3)]
                nested[depth].extend(x for x in m if x is not None)
    means = {d:float(np.mean(nested[d])) if nested[d] else None for d in (2,3)}
    depth = 3 if means[3] is not None and (means[2] is None or means[3] > means[2]+1e-12) else 2
    train_root = crossfit(train)
    test_roots = [{c:CASES[c]["oracle"] for c in val},
                  {c:VALIDATION_ROOTS[axis,outer,c] for c in val}]
    results = []

    def emit(method, seed, modes):
        for name,predictions in zip(PLAY,modes,strict=True):
            for sys in ("all","OB","SS","TT"):
                keep = [i for i,c in enumerate(val) if sys in ("all",CASES[c]["group"][0])]
                for h in range(3):
                    for new in (False,True):
                        result = score([val[i] for i in keep],[predictions[i] for i in keep],h,new)
                        results.append(dict(axis=axis,outer=outer,system=sys,root=name,horizon=h+1,
                            subset="new" if new else "all",method=method,seed=seed,**result))

    maximum = [np.repeat(CASES[c]["maximum"][:,None],3,axis=1) for c in val]
    emit("max_z",1305,[maximum,maximum])
    for seed in SEEDS:
        for kind in ("RF","MLP"):
            emit(kind,seed,predict_baseline(train,val,train_root,test_roots,kind,seed))
        for condition in ("real","shuffled"):
            x = [data(c,train_root[c],condition,seed,True) for c in train]
            ys = [[data(c,r[c],condition,seed) for c in val] for r in test_roots]
            emit("GATv2_"+condition,seed,train_graph(x,ys,depth,seed))
    return dict(axis=axis,outer=outer,depth=depth,nested=means,seconds=perf_counter()-start),results


def main():
    gate = blind.read(OUT/"A1_GATE.json")
    if not gate["gate_pass"]:
        raise SystemExit("A1 data gate did not pass")
    path = blind.PHASE/"SPLITS.json"
    for p,digest in ((path,gate["splits_sha256"]),(OUT/"A1_TARGETS.jsonl",gate["targets_sha256"]),
                     (OUT/"PREREG.md",gate["prereg_sha256"])):
        if blind.digest(p)!=digest:
            raise ValueError(f"Changed preregistered artifact: {p}")
    if subprocess.check_output(["git","show",f"HEAD:{Path(__file__).relative_to(Path.cwd()).as_posix()}"])!=Path(__file__).read_bytes():
        raise ValueError("Commit the training runner before execution")
    label = {row["case"]:row for row in read_records(OUT/"A1_TARGETS.jsonl")}
    dataset = prepare(label)
    rf = blind.OUT/"REFIT_DEV_PREDICTIONS.jsonl"
    assert blind.digest(rf)==rf.with_suffix(".sha256").read_text().strip()
    roots = {}
    for r in read_records(rf):
        assert r["ids"]==dataset[r["case"]]["ids"]
        roots[r["axis"],r["outer"],r["case"]] = int(np.argmax(r["RF_full"]))
    folds = blind.read(path)["folds"]
    result_dir = OUT/"folds"
    result_dir.mkdir(exist_ok=True)
    pending = [f for f in folds if not (result_dir/f"{f['axis']}-{f['outer']}.json").exists()]
    with ProcessPoolExecutor(max_workers=3,initializer=initialize,initargs=(dataset,roots)) as pool:
        for future in as_completed([pool.submit(run_fold,f) for f in pending]):
            meta,rows = future.result()
            dest = result_dir/f"{meta['axis']}-{meta['outer']}.json"
            part = dest.with_suffix(".tmp")
            part.write_text(json.dumps(dict(meta=meta,rows=rows)),encoding="utf-8")
            part.rename(dest)
            print(meta,flush=True)
    files = [blind.read(result_dir/f"{f['axis']}-{f['outer']}.json") for f in folds]
    with (OUT/"A2_RESULTS.csv").open("x", newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=files[0]["rows"][0])
        writer.writeheader()
        writer.writerows(row for data in files for row in data["rows"])
    (OUT/"A2_SELECTION.json").write_text(json.dumps([x["meta"] for x in files],indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
