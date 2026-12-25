"""Run one independent task and publish frozen models plus lineage-bound OOF logits."""
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import datetime

import numpy as np
import torch
from scipy.special import expit, softmax

import independent_v1_train as train
from independent_v1_data import OUT, SEEDS, development, disk_guard
from independent_v1_features import task_inputs
from split_v2_sprint_common import TZ, family, finish, key, status, write


def probability(task,p):
    return expit(p) if task=="gnn1" else softmax(p,axis=1)


def align(s,other):
    if [train.index_record(r) for r in s.rows]!=[train.index_record(r) for r in other.rows]:
        raise ValueError("Ablation and primary rows do not align")


def trial_budget(task,s):
    fit,hold=next(iter(train.outer_folds(s).values()))[0]
    x,_=s.scaled(fit,task)
    start=time.monotonic()
    train.fit(task,s,x,fit,hold,train.configs(733)[0],SEEDS[0],epochs=2)
    seconds=time.monotonic()-start
    # Budget the primary search at no more than roughly 45 minutes of CPU work.
    estimates=(len(set(s.families)),sum(len(v) for v in train.outer_folds(s).values()))
    nominal=seconds/2*train.MAX_EPOCH*estimates[1]*train.INNER*(30+5*4)
    if nominal>2700:
        train.TRIALS=4 if nominal<18000 else 3
        train.SHORTLIST=2 if nominal<28000 else 1
    else:
        train.TRIALS=30
        train.SHORTLIST=5
    return {"two_epoch_measured_seconds":seconds,"projection_30_trials_seconds":nominal,
            "actual_trials_per_outer":train.TRIALS,"actual_shortlist":train.SHORTLIST,
            "outer_folds":estimates[1],"distinct_families":estimates[0],
            "decision":"Reduce random-search width based on pilot wall time; preserve inner and outer folds, repeat splits, and five-seed refit."}


def ensemble(task,s,fit,hold,cfg,epoch,graph):
    sx,scalar=s.scaled(fit,task)
    models=[]; predictions=[]; curves=[]
    for seed in SEEDS:
        m,curve,_=train.fit(task,s,sx,fit,None,cfg,seed,epochs=epoch,graph=graph)
        models.append(m)
        predictions.append(train.raw(m,s,sx,hold))
        curves.append(curve)
    return models,np.asarray(predictions),curves,scalar


def diagnostics(task,s,cfg,epoch):
    fit,hold=train.inner_folds(s,np.arange(len(s.rows)),1441)[0]
    curves={}
    rng=np.random.default_rng(1441)
    groups=np.unique(s.keys[fit])
    groups=rng.permutation(groups)
    for fraction in (.33,.66,1.):
        ids=fit[np.isin(s.keys[fit],groups[:max(1,round(fraction*len(groups)))])]
        x,_=s.scaled(ids,task)
        m,curve,_=train.fit(task,s,x,ids,hold,cfg,SEEDS[0],epochs=max(4,min(epoch,10)))
        curves[str(fraction)]={"fit_rows":len(ids),"fit_keys":len(set(s.keys[ids])),"curve":curve,
                     "held":train.metrics(task,s,train.raw(m,s,x,hold),hold)}
    x,_=s.scaled(fit,task)
    labels=s.y.copy()
    if task=="gnn2":
        labels[fit]=np.array([rng.integers(s.size[i]) for i in fit])
    else:
        for key in groups:
            ids=fit[s.keys[fit]==key]
            labels[ids]=rng.permutation(labels[ids])
    m,curve,_=train.fit(task,s,x,fit,None,cfg,SEEDS[0],epochs=8,labels=labels)
    test=train.metrics(task,s,train.raw(m,s,x,hold),hold)
    tiny=fit[:min(24,len(fit))]
    _,overfit,_=train.fit(task,s,x,tiny,None,cfg,SEEDS[0],epochs=48)
    return {"learning_curve":curves,"label_permutation":{"changed":int((labels[fit]!=s.y[fit]).sum()),
            "fit_rows":len(fit),"held":test,"curve":curve,
            "warning":"Within-key shuffling does not break pure keys or between-key label/template correlations."},
            "overfit_one_batch":overfit}


def fit_fold(task,data,opts,job):
    a,b,seed,saved=job
    s=data[opts[0]]
    disk_guard()
    if set(s.keys[a])&set(s.keys[b]):
        raise ValueError("Outer group leakage")
    if saved:
        cfg,epoch,trials,cut=(saved[name] for name in ("config","epoch","trials","one_se_floor"))
    else:
        cfg,epoch,trials,cut=train.choose(task,s,a,seed)
    report={"fit":train.n_support(s,a),"hold":train.n_support(s,b),
            "held_families":sorted(set(s.families[b])),
            "config":cfg,"epoch":epoch,"trials":trials,"one_se_floor":cut}
    scores={}
    for mode in opts:
        _,scores[mode],_,_=ensemble(task,data[mode],a,b,cfg,epoch,mode not in ("mlp","no_graph"))
    return report,scores,train.rf(task,s,a,b,SEEDS[0])


def checkpoint_fold(path,report,scores,baseline):
    prediction_path=path.with_suffix(".npz")
    disk_guard()
    if not path.exists():
        write(path,report)
    if not prediction_path.exists():
        with prediction_path.open("xb") as stream:
            np.savez_compressed(stream,rf=baseline,**scores)


def read_or_fit_fold(task,data,opts,path,job):
    prediction_path=path.with_suffix(".npz")
    if job[-1] is not None and prediction_path.exists():
        with np.load(prediction_path,allow_pickle=False) as saved:
            return job[-1],{mode:saved[mode] for mode in opts},saved["rf"]
    report,scores,baseline=fit_fold(task,data,opts,job)
    checkpoint_fold(path,report,scores,baseline)
    return report,scores,baseline


def initialize_worker(task,data,opts,budget):
    global worker_inputs
    worker_inputs=(task,data,opts)
    torch.set_num_threads(1)
    train.TRIALS=budget["actual_trials_per_outer"]
    train.SHORTLIST=budget["actual_shortlist"]


def worker_fit(job):
    return fit_fold(*worker_inputs,job)


def completed_folds(task,data,opts,paths,jobs,executor):
    pending={}
    for i,(path,job) in enumerate(zip(paths,jobs,strict=True)):
        if executor is None or (job[-1] is not None and path.with_suffix(".npz").exists()):
            yield i,read_or_fit_fold(task,data,opts,path,job)
        else:
            pending[executor.submit(worker_fit,job)]=i
    for future in as_completed(pending):
        i=pending[future]
        report,scores,baseline=future.result()
        checkpoint_fold(paths[i],report,scores,baseline)
        yield i,(report,scores,baseline)


def outer_evidence(task,data,opts,out,executor):
    s=data[opts[0]]
    folds=train.outer_folds(s)
    evidence={}
    for protocol,outer in folds.items():
        summary_path=out/f"{protocol}-summary.json"
        if summary_path.exists() and (out/f"{protocol}-oof.npz").exists():
            evidence[protocol]=json.loads(summary_path.read_text(encoding="utf-8"))
            continue
        aggregate={k:np.zeros((len(SEEDS),len(s.rows)) if task=="gnn1" else
                     (len(SEEDS),len(s.rows),26 if task=="gnn0" else s.x.shape[1])) for k in opts}
        base=np.zeros_like(aggregate[opts[0]][0])
        held_rows=[]
        paths=[out/f"{protocol}-fold{i:02d}.json" for i in range(len(outer))]
        jobs=[]
        for i,((a,b),path) in enumerate(zip(outer,paths,strict=True)):
            saved=json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            jobs.append((a,b,2026120600+i+100*len(evidence),saved))
        for i,(report,scores,baseline) in completed_folds(task,data,opts,paths,jobs,executor):
            _,b=outer[i]
            for mode in opts:
                aggregate[mode][:,b]=scores[mode]
            base[b]=baseline
            held_rows.extend(b.tolist())
            print(task,protocol,i+1,"/",len(outer),report["epoch"],flush=True)
        idx=np.array(sorted(held_rows))
        if len(set(idx))!=len(idx):
            raise ValueError("Outer holdout duplicates")
        comparisons={}
        for mode in opts:
            z=aggregate[mode][:,idx]
            record=train.paired(task,s,z.mean(0),base[idx],idx)
            seed_pm=[train.metrics(task,s,q,idx) for q in z]
            record["by_seed"]=dict(zip(SEEDS,seed_pm))
            record["seed_sd"]={k:float(np.std([r[k] for r in seed_pm],ddof=1)) for k in seed_pm[0]}
            comparisons[mode]=record
        arrays={k:aggregate[k][:,idx] for k in opts}
        disk_guard()
        np.savez_compressed(out/f"{protocol}-oof.npz",indices=idx,rf=base[idx],**arrays)
        evidence[protocol]={"support":train.n_support(s,idx),"results":comparisons}
        write(summary_path,evidence[protocol])
        status(f"Independent-v1 {task} · {protocol} hoàn tất {len(idx)} mẫu OOF.")
    return evidence


def main(task):
    disk_guard()
    out=OUT/task
    if (out/"manifest.json").exists():
        raise FileExistsError(out/"manifest.json")
    rows,split,source=development()
    opts={"gnn0":("gatv2","mlp"),"gnn1":("full","no_context","telemetry_only"),"gnn2":("gatv2","no_graph")}[task]
    data={}
    if task=="gnn1":
        # Cache only the normalized tensor inputs within this task. No labels become features.
        import independent_v1_features as feature_module
        materialized=feature_module.graph_inputs(rows,source)
        feature_module.graph_inputs=lambda rows,source:materialized
    for mode in opts:
        prepared,classes=task_inputs(task,rows,split,source,mode)
        data[mode]=train.Packed(prepared)
    s=data[opts[0]]
    if task=="gnn2":
        s.reference=(np.asarray([key(row["group_id"]) for row,_ in rows]),
                     np.asarray([family(row["source_bundle"]) for row,_ in rows]))
    for term in opts[1:]:
        align(s,data[term])
    torch.set_num_threads(1)
    budget_path=out/"budget.json"
    if budget_path.exists():
        budget=json.loads(budget_path.read_text(encoding="utf-8"))
    else:
        budget=trial_budget(task,s)
        out.mkdir(exist_ok=True)
        write(budget_path,budget)
    train.TRIALS=budget["actual_trials_per_outer"]
    train.SHORTLIST=budget["actual_shortlist"]
    workers=int(os.environ.get("LOGRCA_INDEPENDENT_FOLD_WORKERS","1"))
    pool=ProcessPoolExecutor(max_workers=workers,initializer=initialize_worker,
                             initargs=(task,data,opts,budget)) if workers>1 else nullcontext()
    with pool as executor:
        evidence=outer_evidence(task,data,opts,out,executor)
    ids=np.arange(len(s.rows))
    cfg,epoch,trials,cut=train.choose(task,s,ids,20261209)
    final={}
    for mode in opts:
        model,z,curves,scalar=ensemble(task,data[mode],ids,ids,cfg,epoch,mode not in ("mlp","no_graph"))
        final[mode]={"weights":[m.state_dict() for m in model],"scalar":scalar}
        write(out/f"{mode}-final-loss.json",curves)
    disk_guard()
    torch.save({"config":cfg,"epoch":epoch,"task":task,"models":final,"classes":classes},out/"checkpoint.pt")
    write(out/"lineage.json",{"entries":[train.index_record(r) for r in s.rows],"target":s.y.tolist(),
                             "target_candidate_count":s.size.tolist() if task=="gnn2" else None})
    write(out/"diagnostics.json",diagnostics(task,s,cfg,epoch))
    write(out/"report.json",{"status":"RAN","scope":"development proxy","task":task,"seeds":SEEDS,
             "budget":budget,"final_selection":{"config":cfg,"epoch":epoch,"one_se_floor":cut,"trials":trials},
             "protocol":"3 repeat × 3 grouped outer folds; inner 3 grouped folds; exact LOFO with held keys removed from fit.",
             "selection":"One standard error over inner-fold means, pick depth, width, heads in that order.",
             "comparisons":evidence,"ablations":opts,
             "baselines":"RF fold-local with fixed configuration; GNN1 RF uses nonsemantic timing/count/value summaries.",
             "dependencies":"No learned input from other layers; source DKG scoped at cutoff.",
             "training":{"gradient_clip":1.0,"epoch_cap":train.MAX_EPOCH,"patience":train.PATIENCE,"batch":train.BATCH}})
    finish(out)
    status(f"Independent-v1 {task} RAN · CV lồng, LOFO, nhãn development proxy, năm seed; khóa checkpoint.")

