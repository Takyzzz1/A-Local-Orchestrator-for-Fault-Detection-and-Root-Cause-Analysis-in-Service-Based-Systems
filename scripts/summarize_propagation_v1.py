"""Audit paired held-family GNN-P predictions and apply preregistered gate."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT=Path("runs/propagation-v1")
BASE=("P0","P1","P2","P3","P4")
LEARN=("L1","L2","L2_shuffle","L2_no_edge","L2_distance")

def main():
    paths={m:ROOT/f"{m}-predictions.json" for m in (*BASE,*LEARN)}
    missing=[m for m,p in paths.items() if not p.exists()]
    if missing:
        raise RuntimeError(f"Incomplete controls: {missing}")
    rows={m:{r["id"]:r for r in json.loads(p.read_text())} for m,p in paths.items()}
    ids=sorted(rows["P0"])
    reference=rows["P0"]
    for m,d in rows.items():
        assert set(ids)==set(d)
        assert all(reference[k]["y"]==d[k]["y"] and reference[k]["family"]==d[k]["family"] for k in ids)
    counts=[len(reference[k]["y"]) for k in ids]
    offsets=np.r_[0,np.cumsum(counts)]
    indexes=[np.arange(offsets[i],offsets[i+1]) for i in range(len(ids))]
    y=np.concatenate([reference[i]["y"] for i in ids])
    scores={m:np.concatenate([d[i]["scores"] for i in ids]) for m,d in rows.items()}
    fam=defaultdict(list)
    for i,k in enumerate(ids):
        fam[reference[k]["family"]].append(i)
    def ap(m,ii):
        return float(average_precision_score(y[ii],scores[m][ii])) if y[ii].any() else 0.
    point={m:ap(m,np.arange(len(y))) for m in scores}
    best=max(BASE,key=point.get)
    family_scores={m:{f:ap(m,np.concatenate([indexes[j] for j in ii])) for f,ii in fam.items()} for m in scores}
    draws={}
    rng=np.random.default_rng(417)
    for scope,groups in (("incident",[[i] for i in range(len(ids))]),("family",list(fam.values()))):
        samples={m:[] for m in scores}
        for _ in range(500):
            take=rng.integers(len(groups),size=len(groups))
            ii=np.concatenate([indexes[j] for k in take for j in groups[k]])
            for m in scores:samples[m].append(ap(m,ii))
        draws[scope]=samples
    def interval(p,values,lo,hi):
        q=np.quantile(values,[.975,.025])
        a,b=(2*p-q).tolist()
        return dict(ci=[max(lo,min(a,p)),min(hi,max(b,p))],raw_basic=[a,b],inclusion_adjusted=not a<=p<=b)
    result={}
    for m,p in point.items():
        delta=p-point[best]
        result[m]=dict(ap=p,delta=delta,worst_family=min(family_scores[m].values()),
                       CI={s:interval(p,z[m],0,1) for s,z in draws.items()},
                       paired_delta_CI={s:interval(delta,np.subtract(z[m],z[best]),-1,1) for s,z in draws.items()})
    gain=result["L2"]["delta"]
    shuffled=result["L2_shuffle"]["delta"]
    qualifies=gain>0 and result["L2"]["paired_delta_CI"]["incident"]["ci"][0]>0 and shuffled<=gain*.5 and result["L2"]["worst_family"]>=result[best]["worst_family"]
    report=dict(scope="COHORT-26; development-only phase proxy roots and measured nonroot deterioration",
               n_incidents=len(ids),n_nodes=len(y),positive=int(y.sum()),prevalence=float(y.mean()),best_baseline=best,
               seed=417,results=result,gate="eligible" if qualifies else "inconclusive or failed preregistered gate",
               predicted_root="NOT ESTIMABLE; exact GNN2 OOF predictions postdate graph cutoff",
               inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()})
    with (ROOT/"paired-summary.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    with (ROOT/"STATUS.md").open("a",encoding="utf-8") as f:
        f.write(f"\n- Paired evaluation: {best} AP {point[best]:.3f}, L1 {point['L1']:.3f}, L2 {point['L2']:.3f}. {report['gate']}.\n")
    print({**point,"baseline":best,"gate":report["gate"]},flush=True)
if __name__=="__main__":
    main()
