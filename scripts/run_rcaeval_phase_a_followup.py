"""Run the pre-injection placebo and GNN2 diagnostics on the locked Phase A splits."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

import audit_rcaeval_phase_a as phasea
from audit_rcaeval_rf import CHANNELS, repeat_groups
from audit_rcaeval_uncapped_rule import z_by_channel
import run_rcaeval_nested_dev as pilot
import train_rcaeval_full_dev as full

BASE,SRC,OUT=phasea.BASE,phasea.SRC,phasea.OUT
SEED=phasea.SEED
PROTOCOLS=("HTTP","gRPC","AMQP","MongoDB","MySQL","unknown")
DYNAMIC=[*(f"z_f{i}_{c}" for i in (1,2) for c in CHANNELS),
         *(f"anchor_{c}" for c in CHANNELS),"coverage"]
STATIC=["degree_in","degree_out","distance_from_entry",
        *(f"{direction}_{p}" for direction in ("in","out") for p in PROTOCOLS)]


def model():
    return RandomForestClassifier(n_estimators=48,max_depth=5,n_jobs=1,random_state=SEED)


def write(name,rows):
    phasea.csv_out(name,rows)


def scope(s):
    assert not set(s["fit"]) & set(s["val"])
    return set(s["fit"])|set(s["val"])


def within(case,allowed):
    if case not in allowed:
        raise ValueError("Case outside the scoped development split")


def summarize(rows,fields,name):
    output=[]
    for method,sys in sorted({(r["method"],r["system"]) for r in rows}):
        group=[r for r in rows if (r["method"],r["system"])==(method,sys)]
        item=dict(method=method,system=sys,folds=len(group))
        for field in fields:
            v=[x[field] for x in group]
            item[field+"_mean"]=float(np.mean(v))
            item[field+"_sd"]=float(np.std(v,ddof=1)) if len(v)>1 else 0.0
        output.append(item)
    write(name,output)


def setup():
    pilot.check_resources(BASE)
    assert pilot.common.digest(OUT/"SPLITS.json")== (OUT/"SPLITS.sha256").read_text().strip()
    split=pilot.common.read(OUT/"SPLITS.json")
    assert len(split["folds"])==14 and split["seed"]==SEED
    seal=pilot.common.manifest(SRC)
    key=pilot.common.verified(SRC,seal,"scorer-key").read_bytes()
    meta=repeat_groups(BASE,key)
    all_cases=set(meta)
    membership=defaultdict(set)
    for r in pilot.common.rows(pilot.common.verified(SRC,seal,"FOLDS.csv")):
        if r["partition"]=="holdout":
            membership[r["axis"],r["family"]].add(r["case"])
    for s in split["folds"]:
        assert scope(s)==all_cases-membership[s["axis"],s["outer"]]
        assert not {meta[c][0] for c in s["fit"]}&{meta[c][0] for c in s["val"]}
    aliases=defaultdict(set)
    for r in pilot.common.rows(pilot.common.verified(SRC,seal,"ALIASES.csv")):
        aliases[r["system"]].add(r["canonical"])
    for r in pilot.common.rows(pilot.common.verified(SRC,seal,"ROLES.csv")):
        aliases[r["system"]].add(r["service"])
    for r in pilot.common.rows(BASE/"documented-edges.csv"):
        aliases[r["system"]].update((r["src"],r["dst"]))
    return split["folds"],seal,key,meta,aliases


def ids_for(case,key,names):
    return {pilot.common.opaque(key,f"{case}:{name}"):name for name in names}


def gnn1_placebo(splits,seal,key,meta,aliases):
    timing={r["case"]:r for r in pilot.common.rows(pilot.common.verified(SRC,seal,"TIMING_METADATA.csv"))}
    clock=defaultdict(list)
    for r in pilot.common.rows(pilot.common.verified(SRC,seal,"CUTOFF_AUDIT.csv")):
        clock[r["case"]].append(r)
    real,placebo={},{}
    scores=[]
    for s in splits:
        allowed=scope(s)
        for case in sorted(allowed):
            if case not in real:
                real[case]=phasea.features(SRC,seal,key,case,allowed,timing,clock)
        for case in s["val"]:
            within(case,allowed)
            if case in placebo:
                continue
            pilot.check_resources(BASE)
            assert float(timing[case]["first_metric_relative_s"])<=-300
            (_,path,inj)=meta[case]
            sys=timing[case]["system"]
            graph=pilot.common.read(pilot.common.verified(SRC,seal,f"graphs/{case}.json"))
            view=pilot.common.read(pilot.common.verified(SRC,seal,f"gnn1-inputs/{case}.json"))
            nodes=[n["id"] for n in view["nodes"]]
            lookup={node:i for i,node in enumerate(nodes)}
            edges=sorted({(lookup[a],lookup[b]) for a,b,*_ in graph["edges"] if a in lookup and b in lookup})
            names=ids_for(case,key,aliases[sys])
            records=[]
            for y,side in ((0,-60),(1,0)):
                # Shift the entire temporal design by -120 s. Anchor [-300,-180),
                # then windows [-180,-120) and [-120,-60), relative to real injection.
                by_name=z_by_channel(path,inj-120,sys,30,side)
                frames=np.asarray([by_name.get(names.get(n),np.full((2,7),np.nan)) for n in nodes])
                frames=np.minimum(frames,30)
                assert np.isfinite(frames).any(axis=(0,2)).all()
                r=(case,y,edges,np.empty((len(nodes),7)),frames,None)
                records.append((case,y,sys,pilot.diagnostic_features(r,"GNN1")[0][0]))
            placebo[case]=records
        train=[r for case in s["fit"] for r in real[case]]
        rf=model().fit([r[-1] for r in train],[r[1] for r in train])
        for sys in ("all",*sorted({timing[c]["system"] for c in s["val"]})):
            selected=[c for c in s["val"] if sys=="all" or timing[c]["system"]==sys]
            for name,pool in (("real",real),("placebo",placebo)):
                r=[x for c in selected for x in pool[c]]
                q=np.asarray([x[1] for x in r])
                p=rf.predict_proba([x[-1] for x in r])[:,1]
                scores.append(dict(axis=s["axis"],outer=s["outer"],system=sys,method=name,n_cases=len(selected),
                                   auc=float(roc_auc_score(q,p)),far=float(np.mean(p>=.5) if name=="placebo" else np.mean(p[q==0]>=.5)),
                                   early_positive=float(np.mean(p[q==0]>=.5)),late_positive=float(np.mean(p[q==1]>=.5))))
        print("GNN1 placebo",s["axis"],s["outer"],flush=True)
    write("GNN1_PLACEBO.csv",scores)
    summarize(scores,("auc","far","early_positive","late_positive"),"GNN1_PLACEBO_AGGREGATE.csv")


def gnn2_case(case,allowed,seal,key,meta,aliases,clock):
    within(case,allowed)
    pilot.check_resources(BASE)
    phasea.assert_cutoff(clock[case])
    group,path,inj=meta[case]
    system,_,root=group
    graph=pilot.common.read(pilot.common.verified(SRC,seal,f"graphs/{case}.json"))
    view=pilot.common.read(pilot.common.verified(SRC,seal,f"inputs/{case}.json"))
    assert set(view)=={"case","graph","nodes"} and all(set(n)=={"id","anchor","frames"} for n in view["nodes"])
    nodes=[n["id"] for n in view["nodes"]]
    lookup={n:i for i,n in enumerate(nodes)}
    target=lookup[pilot.common.opaque(key,f"{case}:{root}")]
    names=ids_for(case,key,aliases[system]|{root})
    edges=sorted({(lookup[a],lookup[b]) for a,b,*_ in graph["edges"] if a in lookup and b in lookup})
    frames=np.asarray([n["frames"]["30"] for n in view["nodes"]],dtype=float)
    anchor=np.asarray([n["anchor"] for n in view["nodes"]],dtype=float)
    uncapped=z_by_channel(path,inj,system,30,0)
    raw=np.asarray([uncapped.get(names.get(n),np.full((2,7),np.nan)) for n in nodes])
    assert np.allclose(np.minimum(raw,30),frames,atol=1e-6,rtol=1e-6,equal_nan=True)
    record=(case,target,edges,anchor,frames,target)
    base=pilot.diagnostic_features(record,"GNN2")[0]
    dyn=np.column_stack((base[:,:21],base[:,-1]))
    degrees=base[:,21:23]
    entries=np.flatnonzero((degrees[:,0]==0)&(degrees[:,1]>0))
    dist=np.min([pilot.bfs(edges,len(nodes),int(i)) for i in entries],axis=0) if len(entries) else np.full(len(nodes),len(nodes)+1)
    prot=np.zeros((len(nodes),2*len(PROTOCOLS)))
    for a,b,_,p,*_ in graph["edges"]:
        if a in lookup and b in lookup:
            j=PROTOCOLS.index(p) if p in PROTOCOLS else len(PROTOCOLS)-1
            prot[lookup[b],j]=1
            prot[lookup[a],j+len(PROTOCOLS)]=1
    static=np.column_stack((degrees,dist,prot))
    identities=[(system,names[n]) if n in names else None for n in nodes]
    assert identities[target]==(system,root)
    return dict(record=record,system=system,root=root,ids=identities,dynamic=dyn,static=static,
                z=np.max(np.where(np.isfinite(raw),raw,-1),axis=(1,2)))


def ranks(x,target):
    a=int(np.sum(x>x[target]))
    n=int(np.sum(x==x[target]))
    return [np.clip((k-a)/n,0,1) for k in (1,3)]+[np.mean(1/np.arange(a+1,a+n+1))]


def gnn2(splits,seal,key,meta,aliases):
    torch.set_num_threads(1)
    assert str(full.DEVICE)=="cpu"
    timing=defaultdict(list)
    for r in pilot.common.rows(pilot.common.verified(SRC,seal,"CUTOFF_AUDIT.csv")):
        timing[r["case"]].append(r)
    cache={}
    output=[]
    importance=[]
    root_counts=[]
    timed=None
    for s in splits:
        allow=scope(s)
        for case in sorted(allow):
            if case not in cache:
                cache[case]=gnn2_case(case,allow,seal,key,meta,aliases,timing)
        fit=[cache[c] for c in s["fit"]]
        val=[cache[c] for c in s["val"]]
        def design(rows,key):
            return np.concatenate([x[key] for x in rows])
        ds,dt=design(fit,"dynamic"),design(val,"dynamic")
        ss,st=design(fit,"static"),design(val,"static")
        count=[len(x["ids"]) for x in val]
        boundary=np.cumsum(count)[:-1]
        y=np.concatenate([np.arange(len(x["ids"]))==x["record"][1] for x in fit])
        fitted={
            "RF_full":model().fit(np.column_stack((ds,ss)),y),
            "RF_static_only":model().fit(ss,y),
            "MLP_edge_free":make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(12,),
                         max_iter=200,random_state=SEED)).fit(ds,y),
        }
        pred={name:np.split(clf.predict_proba(x)[:,1],boundary) for (name,clf),x in
              zip(fitted.items(),(np.column_stack((dt,st)),st,dt))}
        for name,names in (("RF_full",DYNAMIC+STATIC),("RF_static_only",STATIC)):
            importance.extend(dict(axis=s["axis"],outer=s["outer"],method=name,feature=k,importance=float(v))
                              for k,v in zip(names,fitted[name].feature_importances_))
        counts=Counter((x["system"],x["root"]) for x in fit)
        for sys in sorted({x["system"] for x in fit+val}):
            root_counts.append(dict(axis=s["axis"],outer=s["outer"],system=sys,
                                    distinct_roots_fit=len({x["root"] for x in fit if x["system"]==sys}),
                                    distinct_roots_val=len({x["root"] for x in val if x["system"]==sys})))
        pred.update({
            "random_expected":[np.zeros(n) for n in count],
            "max_robust_z_uncapped":[x["z"] for x in val],
            "degree_in":[x["static"][:,0] for x in val],
            "degree_out":[x["static"][:,1] for x in val],
            "degree_total":[x["static"][:,:2].sum(axis=1) for x in val],
            "root_frequency":[np.asarray([counts[k] for k in x["ids"]]) for x in val],
        })
        if (s["axis"],s["outer"])==("system","OB"):
            groups=[meta[c][0] for c in s["fit"]]
            group_index={g:i for i,g in enumerate(sorted(set(groups)))}
            a,b=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=SEED).split(fit,groups=[group_index[g] for g in groups]))
            start=perf_counter()
            batches=[full.assemble([r["record"] for r in items],"graph",SEED,"GNN2")
                     for items in ([fit[i] for i in a],[fit[i] for i in b],val)]
            packed=perf_counter()
            p,best,epochs=full.fit_predict(*batches,"GNN2","flat",2,SEED,full.GRID[0],30)
            end=perf_counter()
            pred["GATv2_timing_only"]=p
            timed=dict(axis=s["axis"],outer=s["outer"],device="cpu",depth=2,mode="flat",width_s=30,
                       config=list(full.GRID[0]),fit_cases=len(a),early_stop_cases=len(b),validation_cases=len(val),
                       best_epoch=best,epochs=epochs,tensorize_s=packed-start,fit_plus_inference_s=end-packed,total_s=end-start)
        for sys in ("all",*sorted({x["system"] for x in val})):
            selected=[i for i,x in enumerate(val) if sys=="all" or x["system"]==sys]
            for method,p in pred.items():
                scores=np.asarray([ranks(p[i],val[i]["record"][1]) for i in selected])
                output.append(dict(axis=s["axis"],outer=s["outer"],system=sys,method=method,fit_cases=len(fit),
                                   n_cases=len(selected),mean_candidates=float(np.mean([count[i] for i in selected])),
                                   hit_at_1=float(scores[:,0].mean()),hit_at_3=float(scores[:,1].mean()),mrr=float(scores[:,2].mean())))
        print("GNN2",s["axis"],s["outer"],len(fit),len(val),flush=True)
    write("GNN2_BASELINES.csv",output)
    summarize(output,("hit_at_1","hit_at_3","mrr","mean_candidates"),"GNN2_BASELINES_AGGREGATE.csv")
    write("GNN2_ROOT_COUNTS.csv",root_counts)
    write("GNN2_RF_IMPORTANCE_BY_FOLD.csv",importance)
    agg=defaultdict(list)
    for r in importance:
        agg[r["method"],r["feature"]].append(r["importance"])
    write("GNN2_RF_IMPORTANCE.csv",[dict(method=m,feature=f,mean_importance=float(np.mean(x))) for (m,f),x in
          sorted(agg.items(),key=lambda pair:(pair[0][0],-np.mean(pair[1]),pair[0][1]))])
    union=defaultdict(set)
    for x in cache.values():
        union[x["system"]].add(x["root"])
    write("GNN2_DISTINCT_ROOTS.csv",[dict(system=k,distinct_injected_services=len(v)) for k,v in sorted(union.items())])
    phasea.put(OUT/"GNN2_GATV2_TIMING.json",timed)


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=("placebo","gnn2"))
    args=ap.parse_args()
    common=setup()
    if args.task=="placebo":
        gnn1_placebo(*common)
    else:
        gnn2(*common)
