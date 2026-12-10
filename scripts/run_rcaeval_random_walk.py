"""Preregistered development-only random walk benchmarks."""
import argparse
import csv
import itertools
import json
import os
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache

for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler

import gnn0_rcaeval_ladder as ladder
import replay_rcaeval_blind_dev as blind
import train_rcaeval_gnnp_v2 as propagation
from prepare_rcaeval_phase1 import canonical, opaque
from run_rcaeval_phase_b import shuffle

BASE = blind.BASE
OUT = BASE / "rw-baselines"
SEEDS = (1305, 1306, 1307)
WALK = tuple(itertools.product(((1.,1.),(.5,2.),(2.,.5)), (4,8)))
PR2 = tuple(itertools.product((.55,.75,.90),(.10,.20)))
PRP = tuple(itertools.product((.55,.75,.90),(.5,1.)))


def save(name, records):
    with (OUT/name).open("x",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def verify():
    p = OUT/"PREREG_RW.md"
    if subprocess.check_output(["git","show",f"HEAD:{p.as_posix()}"]) != p.read_bytes():
        raise ValueError("Commit preregistration before running")
    paths = {
        "LADDER_SPEC.json": "gnn0-teacher-dev/LADDER_SPEC.json",
        "CLEAN_IDENTITIES.csv": "gnn0-clean-dev/CLEAN_IDENTITIES.csv",
        "L2_COARSE_MAP.csv": "gnn0-teacher-dev/L2_COARSE_MAP.csv",
        "SPLITS.json": "gnn12-phaseA/SPLITS.json",
        "A1_TARGETS.jsonl": "gnnp-v2/A1_TARGETS.jsonl",
        "REFIT_DEV_PREDICTIONS.jsonl": "holdout-final/REFIT_DEV_PREDICTIONS.jsonl",
    }
    body = p.read_text(encoding="utf-8")
    for key,relative in paths.items():
        candidates = [line for line in body.splitlines() if line.startswith("|") and key in line]
        assert len(candidates)==1 and blind.digest(BASE/relative) in candidates[0], key


@lru_cache(maxsize=None)
def contexts(edges,n,p,q,seed):
    neighbors=[[] for _ in range(n)]
    incoming=np.zeros(n,dtype=int)
    for u,v in edges:
        neighbors[u].append(v)
        incoming[v]+=1
    undirected=[set() for _ in range(n)]
    for u,v in edges:
        undirected[u].add(v)
        undirected[v].add(u)
    out_degree=np.array([len(x) for x in neighbors])
    token=4*np.digitize(incoming,[1,2,4])+np.digitize(out_degree,[1,2,4])
    rng=np.random.default_rng(seed)
    counts=np.zeros((n,96))
    transitions={}
    for start in range(n):
        for _ in range(48):
            walk=[start]
            for _ in range(12):
                at=walk[-1]
                choices=neighbors[at]
                if not choices:break
                if len(walk)==1:
                    selected=choices[rng.integers(len(choices))]
                else:
                    before=walk[-2]
                    key=(before,at)
                    if key not in transitions:
                        weights=[1/p if dest==before else 1 if dest in undirected[before] else 1/q for dest in choices]
                        cdf=np.cumsum(weights,dtype=float)
                        transitions[key]=cdf/cdf[-1]
                    selected=choices[np.searchsorted(transitions[key],rng.random(),side="right")]
                walk.append(selected)
            a=np.asarray(walk)
            for i,j in enumerate((-3,-2,-1,1,2,3)):
                if abs(j)>=len(a):continue
                s,t=(a[-j:],a[:j]) if j<0 else (a[:-j],a[j:])
                np.add.at(counts,(s,16*i+token[t]),1)
    total=counts.sum(axis=1,keepdims=True)
    return np.sqrt(np.divide(counts,total,out=np.zeros_like(counts),where=total>0))


def gnn0():
    src=BASE/"phase1-taxonomy"
    seal=ladder.old.manifest(src)
    key=ladder.old.verified(src,seal,"scorer-key").read_bytes()
    timing=ladder.old.rows(ladder.old.verified(src,seal,"TIMING_METADATA.csv"))
    identities=list(blind.rows(BASE/"gnn0-clean-dev/CLEAN_IDENTITIES.csv"))
    decisions={(r["system"],r["raw"]):r["canonical"] for r in blind.rows(BASE/"gnn0-clean-dev/IDENTITY_AUDIT.csv")}
    roster=defaultdict(lambda:("unknown","unknown"))
    systems=list(ladder.old.SYSTEMS)
    frames={}
    for system in systems:
        names,x,edges,_=ladder.features.build_features(src,seal,BASE,system,systems,timing,roster,decisions,key)
        assert set(names)=={r["canonical"] for r in identities if r["system"]==system}
        frames[system]=(names,np.nan_to_num(x[:,ladder.STRICT],nan=0),tuple(sorted(edges)))
    taxonomy={r["L2"]:r["L2_COARSE"] for r in blind.rows(BASE/"gnn0-teacher-dev/L2_COARSE_MAP.csv")}
    target={(r["system"],r["canonical"]):(r["L1"],taxonomy[r["L2"]]) for r in identities}
    parent={l2:l1 for l1,l2 in target.values()}

    def evaluate(systems_fit, test, seed, cfg=None, shuffled=False):
        def data(s):
            names,x,e=frames[s]
            if cfg is None:return x
            (p,q),_=cfg
            if shuffled:e=tuple(sorted(shuffle(e,seed+10000)[0]))
            return contexts(e,len(names),p,q,seed)
        fit_y=[target[s,n][1] for s in systems_fit for n in frames[s][0]]
        a,b=np.concatenate([data(s) for s in systems_fit]),data(test)
        if cfg is not None:
            _,_,vh=np.linalg.svd(a,full_matrices=False)
            basis=vh[:cfg[1]].T
            a=np.column_stack((np.concatenate([frames[s][1] for s in systems_fit]),a@basis))
            b=np.column_stack((frames[test][1],b@basis))
        scaler=StandardScaler().fit(a)
        model=RandomForestClassifier(n_estimators=48,max_depth=5,random_state=seed,n_jobs=1)
        model.fit(scaler.transform(a),fit_y)
        return model.predict(scaler.transform(b)),fit_y

    def metrics(test,pred):
        y1,y2=zip(*(target[test,n] for n in frames[test][0]))
        return [float(f1_score(y,z,labels=sorted(set(y)),average="macro",zero_division=0))
                for y,z in ((y1,[parent[p] for p in pred]),(y2,pred))]

    rows=[]
    for ix,system in enumerate(systems):
        fit=[s for s in systems if s!=system]
        tuning=[np.mean([metrics(b,evaluate([a],b,seed,cfg)[0])[0] for a,b in (fit,fit[::-1])
                         for seed in ladder.SEEDS]) for cfg in WALK]
        cfg=WALK[int(np.argmax(tuning))]
        def add(method,seed,values,low=None,high=None):
            rows.append(dict(system=system,method=method,seed=seed,n=len(frames[system][0]),
                config=json.dumps(cfg) if method.startswith("rw_") else "",L1=values[0],L2_COARSE=values[1],
                L1_low=low[0] if low is not None else None,L1_high=high[0] if high is not None else None,
                L2_low=low[1] if low is not None else None,L2_high=high[1] if high is not None else None))
        for seed in ladder.SEEDS:
            for method,cfg_method,shuffled in (("RF_STRICT",None,False),("rw_real",cfg,False),("rw_shuffled",cfg,True)):
                pred,y_fit=evaluate(fit,system,seed,cfg_method,shuffled)
                add(method,seed,metrics(system,pred))
        counts=Counter(y_fit)
        labels=sorted(counts)
        probability=np.array([counts[c]/len(y_fit) for c in labels])
        n=len(frames[system][0])
        add("majority",0,metrics(system,[labels[np.argmax(probability)]]*n))
        rng=np.random.default_rng(2541+ix)
        samples=np.array([metrics(system,p) for p in rng.choice(labels,size=(1000,n),p=probability)])
        add("frequency_random",0,samples.mean(axis=0),*np.quantile(samples,[.025,.975],axis=0))
        print("GNN0",system,cfg,flush=True)
    save("GNN0.csv",rows)


def prepare_early(cases):
    seal=blind.phase.pilot.common.manifest(blind.SOURCE)
    key=blind.phase.pilot.common.verified(blind.SOURCE,seal,"scorer-key").read_bytes()
    observed=blind.observation_index(key,cases)
    clock=defaultdict(list)
    for row in blind.rows(blind.phase.pilot.common.verified(blind.SOURCE,seal,"CUTOFF_AUDIT.csv")):
        clock[row["case"]].append(row)
    result={}
    for case, observation in observed.items():
        blind.phase.pilot.check_resources(BASE)
        ids,early=blind.build_inputs(case,observation,key,seal,clock[case])
        maximum=np.max(np.where(np.isfinite(early["uncapped"]),early["uncapped"],-1),axis=(1,2))
        base=blind.phase.pilot.diagnostic_features(
            (case,0,early["edges"],early["anchor"],early["frames"],None),"GNN2")[0]
        result[case]=dict(ids=ids,edges=early["edges"],z=maximum,system=observation.system,
                         root_x=np.column_stack((base[:,:21],base[:,-1],early["static"])))
        if len(result)%150==0:print("early features",len(result),flush=True)
    return result,key


def diffusion(z,edges,alpha,weight,root):
    n=len(z)
    z=np.maximum(z,0)
    if root is None:
        prior=z/z.sum() if z.sum()>0 else np.full(n,1/n)
        pairs=[(v,u,1.) for u,v in edges]+[(u,v,weight) for u,v in edges]
    else:
        prior=np.eye(1,n,root)[0]
        pairs=[(u,v,1.) for u,v in edges]
    if not pairs:return prior.copy()
    u=np.array([a for a,_,_ in pairs])
    v=np.array([b for _,b,_ in pairs])
    values=np.array([w for _,_,w in pairs])*(1+np.log1p(z[v]))**(1 if root is None else weight)
    denom=np.bincount(u,weights=values,minlength=n)
    values/=denom[u]
    sink=denom==0
    p=prior.copy()
    for _ in range(100):
        new=alpha*np.bincount(v,weights=values*p[u],minlength=n)+(1-alpha+alpha*p[sink].sum())*prior
        if np.abs(new-p).sum()<=1e-12:return new
        p=new
    return p


def temporal():
    folds=blind.read(blind.PHASE/"SPLITS.json")["folds"]
    cases={c for f in folds for p in ("fit","val") for c in f[p]}
    early,key=prepare_early(cases)
    labels={r["case"]:r for r in propagation.read_records(BASE/"gnnp-v2/A1_TARGETS.jsonl")}
    groups={}
    for file in sorted(BASE.glob("parquet-*/validation.json")):
        for row in blind.read(file)["cases"]:
            groups[opaque(key,row["case_id"])]=(row["system"],row["fault_type"],canonical(row["system"],row["root_service"]))
    valroots={}
    for row in propagation.read_records(BASE/"holdout-final/REFIT_DEV_PREDICTIONS.jsonl"):
        assert early[row["case"]]["ids"]==row["ids"]
        valroots[row["axis"],row["outer"],row["case"]]=int(np.argmax(row["RF_full"]))
    score_data={}
    for case,source in labels.items():
        row=early[case]
        ids={value:i for i,value in enumerate(row["ids"])}
        oracle=ids[source["oracle"]]
        y=np.full((len(ids),3),-1,dtype=np.int8)
        normal=np.zeros(len(ids),dtype=bool)
        for label in source["targets"]:
            i=ids[label["node"]]
            normal[i]=label["early_normal"]
            y[i]=[v if v is not None else -1 for v in label["labels"]]
        score_data[case]=dict(group=groups[case],oracle=oracle,target=y,normal=normal,**row)
    propagation.CASES=score_data

    @lru_cache(maxsize=90000)
    def predict(case, cfg, root=None, seed=None):
        row=early[case]
        edges=row["edges"]
        if seed is not None:
            edges=shuffle(edges,seed+int(case[:8],16))[0]
        return diffusion(row["z"],edges,*cfg,root)

    def root_metrics(ids, vectors):
        v=[blind.phase.ranks(p,score_data[c]["oracle"]) for c,p in zip(ids,vectors,strict=True)]
        return np.mean(v,axis=0)

    rows2,rowsp,selections=[],[],[]
    for f in folds:
        blind.phase.pilot.check_resources(BASE)
        axis,outer=f["axis"],f["outer"]
        fit,val=f["fit"],f["val"]
        measurable=[c for c in fit if (score_data[c]["target"]>=0).any()]
        roots_fit=propagation.crossfit(fit)
        hits=[root_metrics(fit,[predict(c,cfg) for c in fit])[0] for cfg in PR2]
        cfg2=PR2[int(np.argmax(hits))]
        def impact_choice(cfg):
            scores=[np.repeat(predict(c,cfg,roots_fit[c])[:,None],3,axis=1) for c in measurable]
            stats=[propagation.score(measurable,scores,h,True)["ap_case"] for h in range(3)]
            available=[v for v in stats if v is not None]
            return float(np.mean(available)) if available else -1
        fit_ap=[impact_choice(cfg) for cfg in PRP]
        cfgp=PRP[int(np.argmax(fit_ap))]
        selections.append(dict(axis=axis,outer=outer,gnn2_alpha=cfg2[0],beta=cfg2[1],
            gnn2_fit_hit1=max(hits),gnnp_alpha=cfgp[0],gamma=cfgp[1],gnnp_fit_ap=max(fit_ap)))
        systems=("all",*sorted({early[c]["system"] for c in val}))
        subsets={s:[c for c in val if s in ("all",early[c]["system"])] for s in systems}
        for method,seed in (("ppr_real",0),("max_z",0),*(("ppr_shuffled",s) for s in SEEDS)):
            predictions={c:early[c]["z"] if method=="max_z" else predict(c,cfg2,seed=seed or None) for c in val}
            for system,ids in subsets.items():
                a,b,r=root_metrics(ids,[predictions[c] for c in ids])
                rows2.append(dict(axis=axis,outer=outer,system=system,method=method,seed=seed,n=len(ids),
                                  hit_at_1=a,hit_at_3=b,mrr=r))
        for mode in ("oracle","rf_top1"):
            roots={c:score_data[c]["oracle"] if mode=="oracle" else valroots[axis,outer,c] for c in val}
            for method,seed in (("ppr_real",0),("BFS",0),*(("ppr_shuffled",s) for s in SEEDS)):
                predictions={}
                for c in val:
                    p=(-blind.phase.pilot.bfs(early[c]["edges"],len(early[c]["ids"]),roots[c])
                       if method=="BFS" else predict(c,cfgp,root=roots[c],seed=seed or None))
                    predictions[c]=np.repeat(p[:,None],3,axis=1)
                for system,ids in subsets.items():
                    for h,new in itertools.product(range(3),(False,True)):
                        stats=propagation.score(ids,[predictions[c] for c in ids],h,new)
                        rowsp.append(dict(axis=axis,outer=outer,system=system,root=mode,horizon=h+1,
                                          subset="new" if new else "all",method=method,seed=seed,**stats))
        print("GNN2/GNN-P",axis,outer,cfg2,cfgp,flush=True)
    save("GNN2.csv",rows2)
    save("GNNP.csv",rowsp)
    save("SELECTED.csv",selections)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("gnn0","temporal"))
    task=p.parse_args().task
    verify()
    gnn0() if task=="gnn0" else temporal()
