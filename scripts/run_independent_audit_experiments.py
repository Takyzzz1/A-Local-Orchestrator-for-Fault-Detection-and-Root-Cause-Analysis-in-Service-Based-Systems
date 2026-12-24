"""Development-only ablations and fold-local successive-halving comparisons."""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

import independent_v1_features as features
import independent_v1_train as train
from audit_gnn1_missingness_and_fold_agreement import CONTEXT_GROUPS, PRE_FEATURES
from independent_v1_data import OUT, development, disk_guard, graph_inputs
from independent_v1_runner import ensemble
from split_v2_sprint_common import RUNS, family, finish, key, read, status, write

AUDIT = RUNS / "independent-audit-v1"
MODES = {"gnn0": "gatv2", "gnn1": "full", "gnn2": "gatv2"}


@contextmanager
def experiment_lock(task,action):
    locks=AUDIT/"locks"
    locks.mkdir(parents=True,exist_ok=True)
    with (locks/f"{task}-{action}.lock").open("a+b") as stream:
        if os.name=="nt":
            import msvcrt
            if stream.tell()==0:
                stream.write(b"\0")
                stream.flush()
            while True:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                    break
                except OSError as exc:
                    if exc.errno not in (13,36):
                        raise
                    time.sleep(15)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX)
        yield


def rewire(edge, frames, rng):
    """Swap destinations within each window, preserving directed in/out degrees."""
    pairs = list(map(tuple, edge.T))
    existing = set(pairs)
    windows = np.searchsorted(np.asarray(frames), edge[0], side="right")
    for window in np.unique(windows):
        members = np.flatnonzero(windows == window)
        if len(members) < 2:
            continue
        for _ in range(8 * len(members)):
            i, j = rng.choice(members, 2, replace=False)
            a, b = pairs[i]
            c, d = pairs[j]
            left, right = (a, d), (c, b)
            if a == c or b == d or a == d or c == b or left in existing or right in existing:
                continue
            existing.difference_update((pairs[i], pairs[j]))
            existing.update((left, right))
            pairs[i], pairs[j] = left, right
    result = np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2).T
    return result

def inputs(task, rows, origin, source, include_variants=True):
    shared = graph_inputs(rows, source) if task != "gnn2" else None
    prior = features.graph_inputs
    if shared is not None:
        features.graph_inputs = lambda *_: shared
    try:
        base, classes = features.task_inputs(task, rows, origin, source, MODES[task])
    finally:
        features.graph_inputs = prior
    packed = train.Packed(base)
    variants = {}
    topology_stats = {}
    if task == "gnn0" and include_variants:
        rng = np.random.default_rng(20261204)
        rewired = [replace(r, edges=rewire(r.edges, np.cumsum([len(f.node_features) for f in h]), rng))
                   for r, h in zip(base, shared[0], strict=True)]
        topology_stats["rewired_rows"] = sum(not np.array_equal(a.edges, b.edges) for a, b in zip(base, rewired, strict=True))
        variants = {
            "topology_only": [replace(r, x=np.ones((len(r.x), 1), dtype=np.float32)) for r in base],
            "degree_preserving": rewired,
            "no_edges": [replace(r, edges=np.empty((2, 0), dtype=np.int64)) for r in base],
            "availability_only": [replace(r, x=r.x[:, 1::2]) for r in base],
        }
    if task == "gnn1" and include_variants:
        prefix = shared[3] + len(PRE_FEATURES)
        stop = prefix + sum(map(len, CONTEXT_GROUPS.values()))
        for context, names in CONTEXT_GROUPS.items():
            start, end = prefix, prefix + len(names)
            prefix = end
            variants[f"drop_{context}"] = [replace(r, x=np.delete(r.x, np.s_[start:end], axis=1)) for r in base]
            variants[f"only_{context}"] = [replace(r, x=np.delete(r.x, np.r_[shared[3]+len(PRE_FEATURES):start,end:stop], axis=1))
                                              for r in base]
    if task == "gnn2":
        packed.reference = (np.asarray([key(r["group_id"]) for r, _ in rows]),
                            np.asarray([family(r["source_bundle"]) for r, _ in rows]))
    return packed, {name:train.Packed(v) for name,v in variants.items()}, topology_stats, classes


def model_logits(task, packed, a, b, cfg, epochs, graph, seed, labels=None, scaled=None):
    x=packed.scaled(a,task)[0] if scaled is None else scaled
    m, _, _ = train.fit(task, packed, x, a, None, cfg, seed, epochs=epochs, graph=graph, labels=labels)
    return train.raw(m, packed, x, b)


def combinations(task, seed):
    rng = np.random.default_rng(seed)
    for _ in range(36):
        yield dict(lr=float(np.exp(rng.uniform(np.log(.0003),np.log(.003)))) ,
                   decay=float(np.exp(rng.uniform(np.log(.0001),np.log(.1)))),
                   hidden=int(rng.choice([24, 32, 48, 64] if task=="gnn1" else [32,48,64])),
                   depth=int(rng.choice([1,2] if task=="gnn0" else [1,2,3])),
                   heads=int(rng.choice([2,4])), dropout=float(rng.uniform(.1,.5)),
                   edge=float(rng.uniform(0,.3)) if task!="gnn1" else 0.,
                   smooth=float(rng.uniform(0,.1)))


def select_development(task, packed, graph, fit, seed):
    """All racing takes place inside this outer training set."""
    inner = train.inner_folds(packed, fit, seed)
    scaled=[packed.scaled(a,task)[0] for a,_ in inner]
    pool = [dict(config=cfg, rungs=[]) for cfg in combinations(task, seed)]
    for epochs, remaining, folds in ((1,9,1),(3,3,1),(8,1,3)):
        disk_guard()
        for trial in pool:
            scores = [train.primary(task,train.metrics(task,packed,
                model_logits(task,packed,a,b,trial["config"],epochs,graph,seed,scaled=x),b))
                      for (a,b),x in zip(inner[:folds],scaled[:folds],strict=True)]
            trial["rungs"].append({"epochs":epochs,"scores":scores,"mean":float(np.mean(scores))})
        if epochs==1:
            history=pool.copy()
        pool=sorted(pool,key=lambda p:-p["rungs"][-1]["mean"])[:remaining]
    return pool[0]["config"], history


def forest_logits(task, data, fit, hold, cfg, seed):
    forest=RandomForestClassifier(random_state=seed,n_jobs=1,**cfg)
    if task=="gnn2":
        x=np.concatenate([data.rows[i].baseline for i in fit])
        y=np.concatenate([np.arange(data.size[i])==data.y[i] for i in fit])
        forest.fit(x,y)
        p=np.full((len(hold),data.x.shape[1]),-1e6)
        predictions=forest.predict_proba(np.concatenate([data.rows[i].baseline for i in hold]))[:,1]
        for j,values in enumerate(np.split(predictions,np.cumsum(data.size[hold])[:-1])):
            p[j,:len(values)]=values
        return p
    x=np.stack([r.baseline for r in data.rows])
    forest.fit(x[fit],data.y[fit])
    p=forest.predict_proba(x[hold])
    if task=="gnn1":
        return p[:,list(forest.classes_).index(1)]
    logits=np.zeros((len(hold),26))
    logits[:,forest.classes_]=p
    return logits


def select_forest(task,data,fit,seed):
    rng=np.random.default_rng(seed)
    pool=[{"config":{"min_samples_leaf":int(rng.choice([1,2,3,5,8])),
                     "max_depth":rng.choice([None,4,8,12,20]),
                     "max_features":float(rng.uniform(.25,1.))},"rungs":[]} for _ in range(36)]
    history=pool.copy()
    inner=train.inner_folds(data,fit,seed)
    for trees,remaining,folds in ((12,9,1),(32,3,1),(80,1,3)):
        disk_guard()
        for candidate in pool:
            cfg={**candidate["config"],"n_estimators":trees}
            scores=[train.primary(task, train.metrics(task,data,forest_logits(task,data,a,b,cfg,seed),b))
                    for a,b in inner[:folds]]
            candidate["rungs"].append({"trees":trees,"scores":scores,"mean":float(np.mean(scores))})
        pool=sorted(pool,key=lambda t:-t["rungs"][-1]["mean"])[:remaining]
    return {**pool[0]["config"],"n_estimators":120}, history


def audited_pair(task,data,p,b,idx):
    result=train.paired(task,data,p,b,idx)
    adjusted={}
    for field in ("model_ci95","rf_ci95","paired_model_minus_rf_ci95"):
        for metric,(lo,hi) in result[field].items():
            point=(result["model"][metric]-result["rf"][metric] if field.startswith("paired") else
                   result[field.removesuffix("_ci95")][metric])
            if metric=="macro_f1":
                lo,hi=2*point-hi,2*point-lo
            adjusted[f"{field}/{metric}"]=not lo<=point<=hi
            lower=-1. if field.startswith("paired") else 0.
            result[field][metric]=[max(lower,min(lo,point)),min(1.,max(hi,point))]
            assert result[field][metric][0]<=point<=result[field][metric][1]
    result["point_inclusion_adjusted"]=adjusted
    return result


def tuned_fold(task,packed,a,b,seed):
    cfg,primary=select_development(task,packed,True,a,seed)
    rf,rf_trials=select_forest(task,packed,a,seed)
    predictions={"retrained":ensemble(task,packed,a,b,cfg,12,True)[1].mean(0),
                 "rf":forest_logits(task,packed,a,b,rf,seed)}
    trial={"main":primary,"rf":rf_trials,"selected_main":cfg,"selected_rf":rf}
    if task in ("gnn0","gnn2"):
        mlp,mlp_trials=select_development(task,packed,False,a,seed+61)
        predictions["mlp"]=ensemble(task,packed,a,b,mlp,12,False)[1].mean(0)
        trial.update(mlp=mlp_trials,selected_mlp=mlp)
    return predictions,trial


def init_tune_worker(task,data):
    global worker_task, worker_data
    worker_task,worker_data=task,data
    torch.set_num_threads(1)


def worker_tuned_fold(job):
    i,a,b=job
    return tuned_fold(worker_task,worker_data,a,b,2026120400+i)


def write_pending_tuned_folds(task,data,out,protocol,folds,workers):
    jobs=[(i,a,b) for i,(a,b) in enumerate(folds)
          if not (out/f"{protocol}-fold{i:02d}.npz").exists()]
    if not jobs:
        return
    with ProcessPoolExecutor(max_workers=workers,initializer=init_tune_worker,initargs=(task,data)) as pool:
        work={pool.submit(worker_tuned_fold,job):job for job in jobs}
        for result in as_completed(work):
            i,_,b=work[result]
            pred,trial=result.result()
            disk_guard()
            path=out/f"{protocol}-fold{i:02d}"
            if not path.with_suffix(".json").exists():
                write(path.with_suffix(".json"),trial)
            with path.with_suffix(".npz").open("xb") as f:
                np.savez_compressed(f,hold=b,**pred)
            print(task,"tune",protocol,f"checkpoint {i+1}/{len(folds)}",flush=True)


def run(task, action):
    out=AUDIT/f"{task}-{action}"
    if (out/"manifest.json").exists():
        return
    disk_guard()
    torch.set_num_threads(1)
    rows, origin, source = development()
    packed, variants, topology_stats, classes = inputs(task,rows,origin,source,include_variants=action=="ablate")
    out.mkdir(parents=True,exist_ok=True)
    protocols=train.outer_folds(packed)
    for protocol, folds in protocols.items():
        if action=="ablate" and protocol not in ("key-repeat-1","leave-family-out"):
            continue
        if (out/f"{protocol}.json").exists():
            continue
        workers=int(os.environ.get("LOGRCA_AUDIT_TUNE_WORKERS","1"))
        if action=="tune" and workers>1:
            write_pending_tuned_folds(task,packed,out,protocol,folds,workers)
        parts={}
        ids=[]
        for i,(a,b) in enumerate(folds):
            disk_guard()
            seed=2026120400+i
            path=out/f"{protocol}-fold{i:02d}"
            checkpoint=path.with_suffix(".npz")
            if checkpoint.exists():
                with np.load(checkpoint,allow_pickle=False) as saved:
                    if not np.array_equal(saved["hold"],b):
                        raise ValueError("Checkpoint fold identities changed")
                    pred={name:saved[name] for name in saved.files if name!="hold"}
            elif action=="ablate":
                old=read(OUT/task/f"{protocol}-fold{i:02d}.json")
                cfg,epoch=old["config"],old["epoch"]
                pred={mode:model_logits(task,data,a,b,cfg,epoch,True,seed) for mode,data in {"full_replay":packed,**variants}.items()}
                if task=="gnn0":
                    rng=np.random.default_rng(seed)
                    y=packed.y.copy()
                    for k in sorted(set(packed.keys[a])):
                        at=a[packed.keys[a]==k]
                        y[at]=rng.permutation(y[at])
                    pred["within_key_permuted"]=model_logits(task,packed,a,b,cfg,epoch,True,seed,y)
                    topology_stats[path.name+"_permuted_labels"]=int((packed.y[a]!=y[a]).sum())
            else:
                pred,trial=tuned_fold(task,packed,a,b,seed)
                if not path.with_suffix(".json").exists():
                    write(path.with_suffix(".json"),trial)
            if not checkpoint.exists():
                disk_guard()
                np.savez_compressed(checkpoint,hold=b,**pred)
            ids.extend(b)
            for mode,z in pred.items():
                parts.setdefault(mode,[]).append(z)
            print(task,action,protocol,i+1,len(folds),flush=True)
        idx=np.asarray(ids)
        pred={mode:np.concatenate(seq) for mode,seq in parts.items()}
        reference=pred["rf"] if action=="tune" else pred["full_replay"]
        report={"support":train.n_support(packed,idx),"paired_against":"rf" if action=="tune" else "full_replay",
                "metrics":{mode:audited_pair(task,packed,z,reference,idx)
                 for mode,z in pred.items()},"topology_and_permutation":topology_stats}
        if action=="ablate" and task=="gnn0":
            from calibrate_independent_v1 import grid_resolver
            masked=np.asarray([r.x[r.target,1::2].flatten() for r in packed.rows])
            resolved=grid_resolver(rows,classes,source)
            subset=resolved[idx]<0
            avail=[]
            for a,b in folds:
                rf=RandomForestClassifier(n_estimators=120,min_samples_leaf=3,n_jobs=1,random_state=20261204)
                avail.extend(rf.fit(masked[a],packed.y[a]).predict(masked[b]).tolist())
            pred_avail=np.asarray(avail)
            report["abstain"]={"availability_only_accuracy":float((pred_avail[subset]==packed.y[idx][subset]).mean()),
                "permuted_accuracy":float((pred["within_key_permuted"][subset].argmax(1)==packed.y[idx][subset]).mean()),
                "n":int(subset.sum())}
            report["metrics"]["availability_with_topology"]=report["metrics"].pop("availability_only")
            report["metrics"]["drop_relation_type"]=report["metrics"]["full_replay"]
            report["metrics"]["drop_explicit_neighbor_class"]=report["metrics"]["full_replay"]
            report["reason_aliases"]="Original entity tensor has untyped endpoint index and telemetry only."
        if action=="tune":
            reference=pred.get("mlp")
            if reference is not None:
                report["gatv2_vs_mlp"]=audited_pair(task,packed,pred["retrained"],reference,idx)
        np.savez_compressed(out/f"{protocol}-oof.npz",indices=idx,**pred)
        write(out/f"{protocol}.json",report)
        status(f"Independent audit {task} {action} {protocol} complete ({len(idx)} rows).")
    if action=="tune":
        all_rows=np.arange(len(packed.rows))
        cfg,trials=select_development(task,packed,True,all_rows,2026120488)
        models,_,curves,scalar=ensemble(task,packed,all_rows,all_rows,cfg,12,True)
        disk_guard()
        torch.save({"config":cfg,"models":[m.state_dict() for m in models],"scalar":scalar,"classes":classes},out/"checkpoint.pt")
        write(out/"selection.json",{"config":cfg,"trials":trials,"seeds":list(train.SEEDS),"fit_loss":curves})
    finish(out)
    status(f"Independent audit {task} {action} complete.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=tuple(MODES))
    parser.add_argument("action",choices=("ablate","tune"))
    options=parser.parse_args()
    with experiment_lock(options.task,options.action):
        run(options.task,options.action)
