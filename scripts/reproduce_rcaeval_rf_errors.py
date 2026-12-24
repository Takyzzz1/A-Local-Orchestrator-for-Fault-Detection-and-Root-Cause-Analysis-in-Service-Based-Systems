"""Reproduce the saved full RF baseline and audit its per-case ranking errors."""
from collections import Counter, defaultdict
from statistics import mean
import csv

import numpy as np

import run_rcaeval_phase_a_followup as a


def relationship(edges,top,root):
    calls=set(edges)
    if top==root:
        return "same_root"
    if (top,root) in calls and (root,top) in calls:
        return "direct_bidirectional"
    if (top,root) in calls:
        return "direct_top_calls_root"
    if (root,top) in calls:
        return "direct_root_calls_top"
    undirected=defaultdict(set)
    for x,y in calls:
        undirected[x].add(y)
        undirected[y].add(x)
    return "two_hops_undirected" if undirected[top]&undirected[root] else "farther_or_disconnected"


def main():
    splits,seal,key,meta,aliases=a.setup()
    clock=defaultdict(list)
    for r in a.pilot.common.rows(a.pilot.common.verified(a.SRC,seal,"CUTOFF_AUDIT.csv")):
        clock[r["case"]].append(r)
    cache={}
    all_ranks=[]
    errors=[]
    scores=[]
    for s in splits:
        allow=a.scope(s)
        for c in sorted(allow):
            if c not in cache:
                cache[c]=a.gnn2_case(c,allow,seal,key,meta,aliases,clock)
        fit=[cache[c] for c in s["fit"]]
        val=[cache[c] for c in s["val"]]
        def design(rows):
            return np.concatenate([np.column_stack((r["dynamic"],r["static"])) for r in rows])
        target=np.concatenate([np.arange(len(r["ids"]))==r["record"][1] for r in fit])
        rf=a.model().fit(design(fit),target)
        p=rf.predict_proba(design(val))[:,1]
        pred=np.split(p,np.cumsum([len(r["ids"]) for r in val])[:-1])
        hits=[]
        for r,scores_ in zip(val,pred):
            case,root,edges,*_=r["record"]
            system,fault,_=meta[case][0]
            order=np.argsort(-scores_,kind="stable")
            root_min=1+int(np.sum(scores_>scores_[root]))
            root_max=root_min+int(np.sum(scores_==scores_[root]))-1
            hit=float(a.ranks(scores_,root)[0])
            hits.append(hit)
            header=dict(axis=s["axis"],outer=s["outer"],system=system,case=case,fault_type=fault)
            def name(i):
                return r["ids"][i][1] if r["ids"][i] else f"masked-node-{i}"
            for rank,i in enumerate(order,1):
                lo=1+int(np.sum(scores_>scores_[i]))
                hi=lo+int(np.sum(scores_==scores_[i]))-1
                all_ranks.append(dict(header,candidate=name(i),node_index=int(i),score=float(scores_[i]),
                                      rank=rank,rank_min=lo,rank_max=hi,is_root=int(i==root)))
            if hit<1:
                tied=[int(i) for i in order if scores_[i]==scores_[order[0]]]
                top=next(i for i in tied if i!=root)
                assert top!=root
                errors.append(dict(header,root=name(root),top1_nonroot=name(top),representative_top1=name(order[0]),
                                   relation=relationship(edges,top,root),root_rank_min=root_min,root_rank_max=root_max,
                                   root_rank_expected=(root_min+root_max)/2,top1_tie_size=len(tied),
                                   root_in_top1_tie=int(root_min==1),expected_hit1=hit))
        fold=dict(axis=s["axis"],outer=s["outer"],cases=len(hits),hit_at_1=mean(hits))
        scores.append(fold)
        print(fold,flush=True)
    expected=mean(r["hit_at_1"] for r in scores)
    a.phasea.put(a.OUT/"RF_REPRODUCTION.json",dict(hit_at_1=expected,target=.8392,tolerance=.001,folds=scores))
    if abs(expected-.8392)>.001:
        raise RuntimeError("RF reproduction gate failed")
    a.write("RF_RANKINGS.csv",all_ranks)
    a.write("RF_ERRORS.csv",errors)
    print("passed",expected,"error rows",len(errors),"candidate ranks",len(all_ranks),flush=True)


if __name__=="__main__":
    main()
