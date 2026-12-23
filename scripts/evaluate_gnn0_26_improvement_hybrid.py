"""Run targeted hybrid LOFO only for a preregistered GNN0 improvement."""
import hashlib
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier

import independent_v1_train as core
from calibrate_independent_v1 import grid_resolver,temp,choose_abstain,confidence_scores,cp
from independent_v1_data import development
from run_gnn0_26_improvement import ROOT,SEQUENCE,SEEDS,guard,load_data,records,inner_folds,predict,save_json
from run_relation_type_v1 import crossfit
from run_dec04_gnn0_resolver import cluster_draws
from report_gnn0_26_improvement import HARD
from split_v2_sprint_common import RUNS

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def development_resolver(rows, phases, classes, source):
    """Reuse the historical resolver ledger for the 36 original bundles."""
    split_path=RUNS/"split-v2/splits.csv"
    ledger_path=RUNS/"dec04-gnn0-resolver-v1/predictions.csv"
    expansion_path=RUNS/"data-expansion-v3-eval-v1/splits.csv"
    fresh2_path=RUNS/"independent-test-fresh-2-v1/report.json"
    def roster_id(bundle,group,entity,timestamp):
        return bundle,group,entity,float(timestamp)
    with split_path.open(encoding="utf-8-sig",newline="") as f:
        origin={}
        original_bundles=set()
        for index,row in enumerate(csv.DictReader(f)):
            original_bundles.add(row["source_bundle"])
            if row["split_v2"] in ("train","validation"):
                key=roster_id(row["source_bundle"],row["original_group"],row["target_entity_id"],row["prediction_time"])
                assert key not in origin
                origin[key]=index
    permitted=set(origin.values())
    with ledger_path.open(encoding="utf-8-sig",newline="") as f:
        ledger={int(row["row"]):row for row in csv.DictReader(f)
                if row["protocol"]=="leave_family_out" and int(row["row"]) in permitted}
    assert len(ledger)==len(origin)==1273
    output=np.full(len(rows),-1,dtype=int)
    pending=[]
    for i,((row,_),phase) in enumerate(zip(rows,phases,strict=True)):
        bundle,group=row["source_bundle"],row["group_id"]
        if phase=="validation-new":
            assert bundle not in original_bundles
            pending.append(i)
            continue
        idx=origin[roster_id(bundle,group,row["target_entity_id"],row["prediction_time"])]
        item=ledger[idx]
        assert (item["bundle"],item["group"],item["label"])==(bundle,group,row["target_entity_class"])
        if item["union_resolver_only"]:
            output[i]=classes.index(item["union_resolver_only"])
    with expansion_path.open(encoding="utf-8-sig",newline="") as f:
        extra=list(csv.DictReader(f))
    train_bundles={r["bundle"] for r in extra if r["evaluation_split"]=="validation-new"}
    sealed_bundles={r["bundle"] for r in extra if r["evaluation_split"]!="validation-new"}
    sealed_bundles.update(row["name"] for row in read(fresh2_path)["bundles"])
    assert train_bundles.isdisjoint(sealed_bundles)
    assert len(pending)==235 and {rows[i][0]["source_bundle"] for i in pending}<=train_bundles
    output[pending]=grid_resolver([rows[i] for i in pending],classes,source)
    return output,{p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (split_path,ledger_path,expansion_path,fresh2_path)}

def prepare(pack,a,b,mode,seed):
    if mode=="B6":
        extra=crossfit(pack,a,b,seed)
        data=core.Packed([replace(r,x=np.column_stack((r.x,extra.get(i,np.zeros((len(r.x),27),np.float32)))))
                          for i,r in enumerate(pack.rows)])
        data.families=pack.families
        pack=data
    return pack,pack.scaled(a,"gnn0")[0]

def fold_oof(pack,fit,mode,cfg,seed):
    ids=[];pred=[]
    for a,b in inner_folds(pack,fit,"leave-family-out",seed):
        view,x=prepare(pack,a,b,mode,seed)
        pred.append(np.stack([predict(view,x,a,b,cfg,12,mode,s,None) for s in SEEDS]).mean(0))
        ids.extend(b)
    return np.asarray(ids),np.concatenate(pred)

def evaluate(t, fallback, truth, accept):
    covered=t>=0
    correct=fallback.argmax(1)==truth
    overall=np.where(covered,t==truth,accept&correct)
    return covered,correct,overall

def main():
    controls=read(ROOT/"B8-controls-report.json")
    gate=read(ROOT/"B7-report.json")["gate"]
    selected=controls["selected_for_hybrid"]
    eligible=[selected] if selected else []
    if not eligible:
        save_json(ROOT/"C-hybrid.json",dict(status="NOT RUN",reason="No candidate passed all LOFO and matched control gates",gate=gate))
        return
    guard()
    torch.set_num_threads(1)
    d=load_data()
    folds=read(ROOT/"splits.json")["folds"]["leave-family-out"]
    raw,phases,source=development()
    classes=d["labels"].tolist()
    resolver,paths=development_resolver(raw,phases,classes,source)
    truth=d["y"]
    assert np.array_equal(truth,[classes.index(row["target_entity_class"]) for row,_ in raw])
    restricted=[classes.index(name) for name in HARD]
    base=records(d,"base")
    availability=np.array([r.x[r.target,1::2].flatten() for r in base.rows])
    legacy_root=RUNS/"relation-type-v1/hybrid-lofo"
    results={}
    for m in eligible:
        block=next(b for b,ms in SEQUENCE.items() if m in ms)
        base_path=ROOT/block/m
        pack=records(d,m)
        gathered=[]
        for i,f in enumerate(folds):
            guard()
            a,b=np.asarray(f["fit"]),np.asarray(f["hold"])
            stem=base_path/f"leave-family-out-{i:02d}"
            diag=read(stem.with_suffix(".json"))
            cfg=diag["trials"][diag["selected"]]["config"]
            seed=2026120400+i
            ix,oof=fold_oof(pack,a,m,cfg,seed)
            T,_,_=temp(oof,truth[ix])
            mask=(resolver[ix]<0)&~np.isin(oof.argmax(1),restricted)
            method,curves=choose_abstain(truth[ix][mask],softmax(oof[mask]/T,axis=1),d["keys"][ix][mask])
            with np.load(stem.with_suffix(".npz"),allow_pickle=False) as z:
                assert np.array_equal(z["held"],b)
                fallback=z["logits"].mean(0)
            threshold=curves[method]["selected"]
            accept=confidence_scores(softmax(fallback/T,axis=1))[method]>=threshold["threshold"] if threshold else np.zeros(len(b),bool)
            accept &= ~np.isin(fallback.argmax(1),restricted)
            covered,correct,right=evaluate(resolver[b],fallback,truth[b],accept)
            forest=RandomForestClassifier(n_estimators=120,min_samples_leaf=3,n_jobs=1,random_state=seed)
            avail=forest.fit(availability[a],truth[a]).predict(availability[b])==truth[b]
            yperm=truth.copy()
            missing=a[resolver[a]<0]
            rng=np.random.default_rng(seed)
            for k in sorted(set(d["keys"][missing])):
                p=missing[d["keys"][missing]==k]
                yperm[p]=rng.permutation(yperm[p])
            standard=read(ROOT/"B1/base"/f"leave-family-out-{i:02d}.json")
            pcfg=standard["trials"][standard["selected"]]["config"]
            x=base.scaled(a,"gnn0")[0]
            net,_,_=core.fit("gnn0",base,x,a,None,pcfg,SEEDS[0],epochs=12,labels=yperm)
            perm=core.raw(net,base,x,b).argmax(1)==truth[b]
            old_path=legacy_root/f"fold{i:02d}.npz"
            roster_path=legacy_root.parent/"leave-family-out"/old_path.name
            with np.load(roster_path,allow_pickle=False) as historical:
                assert np.array_equal(historical["hold"],b),roster_path
            with np.load(old_path,allow_pickle=False) as historical:
                old=historical["legacy"][0]
            assert len(old)==len(b)
            gathered.append((b,covered,accept,correct,right,avail,perm,old))
            paths[old_path.as_posix()]=hashlib.sha256(old_path.read_bytes()).hexdigest()
            paths[roster_path.as_posix()]=hashlib.sha256(roster_path.read_bytes()).hexdigest()
            print(f"{m} hybrid LOFO {i+1}/{len(folds)}",flush=True)
        b,covered,accept,correct,right,avail,perm,old=map(np.concatenate,zip(*gathered,strict=True))
        miss=~covered
        sample=cluster_draws(d["keys"][b],1000)
        def estimate(v,take=None):
            if take is None:take=np.ones(len(v),bool)
            subset=[ix[take[ix]] for ix in sample if take[ix].any()]
            point=float(v[take].mean()) if take.any() else None
            if point is None:return dict(n=0,point=None,ci=None)
            lo,hi=np.quantile([float(v[ix].mean()) for ix in subset],[.025,.975])
            return dict(n=int(take.sum()),point=point,ci=[min(point,float(lo)),max(point,float(hi))])
        delta=estimate(right.astype(float)-old.astype(float))
        table={}
        for c in (False,True):
            for f in (False,True):
                s=(covered==c)&(accept==f)
                table[f"resolver_{c}_fallback_{f}"]={"policy_accuracy":estimate(right,s),"model_only":estimate(correct,s)}
        assert round(float(old.mean()),3)==.808
        results[m]=dict(hybrid=estimate(right),coverage=float((covered|accept).mean()),table_2x2=table,
            resolver=cp(int(right[covered].sum()),int(covered.sum())),model_only_abstain=estimate(correct,miss),
            availability=estimate(avail,miss),label_permuted=estimate(perm,miss),legacy=estimate(old),
            paired_delta=delta,recommend_replacement=delta["ci"][0]>=0 and float(right.mean())>=.808,
            resolver_only_classes=list(HARD))
        file=ROOT/f"C-{m}-rows.npz"
        with file.open("xb") as f:
            np.savez_compressed(f,held=b,resolver=covered,fallback=accept,correct=right,legacy=old)
        paths[file.as_posix()]=hashlib.sha256(file.read_bytes()).hexdigest()
    save_json(ROOT/"C-hybrid.json",dict(status="RAN",scope="COHORT-26 development LOFO only",results=results,sha256=paths))
if __name__=="__main__":
    main()
