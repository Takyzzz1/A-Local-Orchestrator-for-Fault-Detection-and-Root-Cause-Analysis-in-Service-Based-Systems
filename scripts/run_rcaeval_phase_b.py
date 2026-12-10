"""CPU GNN2 graph controls on the existing Phase A development split."""
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import csv
import json

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
import torch

import run_rcaeval_phase_a_followup as a

OUT=a.OUT
GNN_SEEDS=(1305,1306,1307)
SHUFFLE_SEEDS=(1305,1306,1307,1308,1309)
TIMING_KEYS=("axis","outer","model","condition","seed","fit_cases","stop_cases","val_cases","epochs","seconds")


def degrees(edges):
    return Counter(x for x,_ in edges),Counter(y for _,y in edges)


def shuffle(edges,seed):
    """Swap two destinations within a case, retaining directed simple degrees."""
    original=set(edges)
    assert len(original)==len(edges)
    mutable=[e for e in edges if e[0]!=e[1]]
    if len(mutable)<2:
        return list(edges),0
    present=set(original)
    rng=np.random.default_rng(seed)
    tests=rng.integers(0,len(mutable),(12*len(mutable),2))
    swaps=0
    for i,j in tests:
        a1,b1=mutable[i]
        a2,b2=mutable[j]
        if a1==a2 or b1==b2 or a1==b2 or a2==b1 or (a1,b2) in present or (a2,b1) in present:
            continue
        present.remove((a1,b1))
        present.remove((a2,b2))
        mutable[i],mutable[j]=(a1,b2),(a2,b1)
        present.add(mutable[i])
        present.add(mutable[j])
        swaps+=1
    assert len(present)==len(original)
    assert degrees(present)==degrees(original)
    assert {e for e in original if e[0]==e[1]}=={e for e in present if e[0]==e[1]}
    return sorted(present),swaps


def neighbor(record,edges):
    z=record["record"][4].reshape(len(record["ids"]),-1)
    adjacency=[[[] for _ in z] for _ in range(2)]
    for caller,callee in edges:
        if caller!=callee:
            adjacency[0][callee].append(caller)
            adjacency[1][caller].append(callee)
    values=np.zeros((len(z),len(adjacency)*4*z.shape[1]))
    for d,adj in enumerate(adjacency):
        start=d*4*z.shape[1]
        for i,neighbors in enumerate(adj):
            if not neighbors:
                continue
            matrix=z[neighbors]
            valid=np.isfinite(matrix)
            n=valid.sum(axis=0)
            avg=np.divide(np.where(valid,matrix,0).sum(axis=0),n,out=np.zeros(z.shape[1]),where=n>0)
            mx=np.where(n>0,np.where(valid,matrix,-np.inf).max(axis=0),0)
            compare=(n>0)&np.isfinite(z[i])
            values[i,start:start+4*z.shape[1]]=np.r_[avg,mx,np.where(compare,z[i]-avg,0),np.where(compare,z[i]-mx,0)]
    return values


def main():
    torch.set_num_threads(1)
    assert str(a.full.DEVICE)=="cpu"
    splits,seal,key,meta,aliases=a.setup()
    cutoff=defaultdict(list)
    for r in a.pilot.common.rows(a.pilot.common.verified(a.SRC,seal,"CUTOFF_AUDIT.csv")):
        cutoff[r["case"]].append(r)
    cached={}
    phase_a=a.pilot.common.rows(OUT/"GNN2_BASELINES.csv")
    baseline=[r for r in phase_a if r["method"] in ("RF_full","MLP_edge_free")]
    output=[dict(**r,seed=1305,source="phase_a_saved") for r in baseline]
    timings=[]
    graphs=[]
    a.phasesha=a.pilot.common.digest(OUT/"SPLITS.json")
    a.phasea.put(OUT/"GNN2_PHASEB_SPEC.json",{
        "split_sha256":a.phasesha,"implementation_sha256":a.pilot.common.digest(Path(__file__)),
        "gnn_seeds":GNN_SEEDS,"rf_shuffled_graph_seeds":SHUFFLE_SEEDS,
        "rf_seed":1305,"gnn_default":a.full.GRID[0],"depth":2,"width":30,"device":"cpu",
        "rf_full_reused":True,"early_stop":".15 group-exclusive subset of fit only",
        "graph_shuffle":"Directed simple destination swaps, preserve all degrees and existing self-edges; independently per case",
        "primary_gate":"Hit@1 paired by fold; real edges must beat RF_full and shuffled in majority and each mean delta must exceed seed SD.",
        "training_failure_gate":"GATv2 graph Hit@1 below 0.776 triggers training-failure interpretation.",
    })
    shuffled_cache={}
    def edge_view(case,seed):
        if (case,seed) not in shuffled_cache:
            salt=int(case[:8],16)
            shuffled_cache[case,seed]=shuffle(cached[case]["record"][2],seed+salt)
        return shuffled_cache[case,seed][0]
    def neighbor_x(case,seed=None):
        record=cached[case]
        edges=record["record"][2] if seed is None else edge_view(case,seed)
        return np.column_stack([record["dynamic"],record["static"],neighbor(record,edges)])
    def emit(s,method,seed,va,p):
        for system in ("all",*sorted({x["system"] for x in va})):
            idx=[i for i,x in enumerate(va) if system=="all" or x["system"]==system]
            scores=np.asarray([a.ranks(p[i],va[i]["record"][1]) for i in idx]).mean(axis=0)
            output.append(dict(axis=s["axis"],outer=s["outer"],system=system,method=method,fit_cases=len(s["fit"]),
                               n_cases=len(idx),mean_candidates=float(np.mean([len(va[i]["ids"]) for i in idx])),
                               hit_at_1=float(scores[0]),hit_at_3=float(scores[1]),mrr=float(scores[2]),seed=seed,source="phase_b"))
    for s in splits:
        a.pilot.check_resources(a.BASE)
        allow=a.scope(s)
        for case in sorted(allow):
            if case not in cached:
                cached[case]=a.gnn2_case(case,allow,seal,key,meta,aliases,cutoff)
        fit=[cached[case] for case in s["fit"]]
        va=[cached[case] for case in s["val"]]
        bounds=np.cumsum([len(x["ids"]) for x in va])[:-1]
        target=np.concatenate([np.arange(len(x["ids"]))==x["record"][1] for x in fit])
        for seed in (None,*SHUFFLE_SEEDS):
            method="RF_neighbor_real" if seed is None else "RF_neighbor_shuffled"
            train=np.concatenate([neighbor_x(case,seed) for case in s["fit"]])
            test=np.concatenate([neighbor_x(case,seed) for case in s["val"]])
            rf=a.model().fit(train,target)
            emit(s,method,1305 if seed is None else seed,va,np.split(rf.predict_proba(test)[:,1],bounds))
        groups=[meta[c][0] for c in s["fit"]]
        index={g:i for i,g in enumerate(sorted(set(groups)))}
        for seed in GNN_SEEDS:
            fir,stop=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=seed).split(fit,groups=[index[g] for g in groups]))
            groups_cases=([s["fit"][i] for i in fir],[s["fit"][i] for i in stop],s["val"])
            for condition in ("real","edge_free","shuffled"):
                begin=perf_counter()
                views=[]
                for cases in groups_cases:
                    records=[]
                    for case in cases:
                        original=cached[case]["record"]
                        edge=edge_view(case,seed) if condition=="shuffled" else original[2]
                        records.append((*original[:2],edge,*original[3:]))
                    views.append(a.full.assemble(records,"edge-free" if condition=="edge_free" else "graph",seed,"GNN2"))
                p,_,epochs=a.full.fit_predict(*views,"GNN2","flat",2,seed,a.full.GRID[0],30)
                timings.append(dict(axis=s["axis"],outer=s["outer"],model="GATv2",condition=condition,seed=seed,
                                    fit_cases=len(fir),stop_cases=len(stop),val_cases=len(va),epochs=epochs,seconds=perf_counter()-begin))
                emit(s,"GATv2_"+condition,seed,va,p)
        for seed in SHUFFLE_SEEDS:
            changed=events=total_edges=0
            for case in allow:
                original=set(cached[case]["record"][2])
                alternate=shuffled_cache[case,seed][0]
                different=len(original-set(alternate))
                changed+=different
                events+=int(different>0)
                total_edges+=len(original)
            graphs.append(dict(axis=s["axis"],outer=s["outer"],shuffle_seed=seed,cases=len(allow),
                               changed_cases=events,edges=total_edges,changed_edges=changed))
        print("Phase B",s["axis"],s["outer"],len(s["fit"]),len(s["val"]),flush=True)
        progress=OUT/"GNN2_PHASEB_PROGRESS.csv"
        with progress.open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=output[0])
            writer.writeheader()
            writer.writerows(output)
        with (OUT/"GNN2_PHASEB_TIMING_PROGRESS.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=TIMING_KEYS)
            writer.writeheader()
            writer.writerows(timings)
    a.write("GNN2_PHASEB.csv",output)
    a.write("GNN2_PHASEB_TIMING.csv",timings)
    a.write("GNN2_PHASEB_SHUFFLES.csv",graphs)


if __name__=="__main__":
    main()
