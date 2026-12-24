"""Summarize complete outer predictions and run paired GNN0 gates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp,softmax
from sklearn.metrics import confusion_matrix

from run_gnn0_26_improvement import ROOT,SEQUENCE,FIXED,load_data,macro,save_json

SHUFFLE={"B1":"B1_shuffle","B2":"B2_shuffle","B3":"B3_shuffle","B4":"B4_shuffle","B6":"B6_shuffle"}
HARD=("Certificate","Application","Task","Job","Container","CronJob")

def files(block,mode,protocol,n):
    p=ROOT/block/mode
    paths=[p/f"{protocol}-{i:02d}.npz" for i in range(n)]
    return paths if all(f.exists() and f.with_suffix(".json").exists() for f in paths) else []

def predictions(paths,n):
    pred=np.empty(n,dtype=int)
    assigned=np.zeros(n,dtype=int)
    for p in paths:
        with np.load(p,allow_pickle=False) as z:
            ix=z["held"]
            assigned[ix]+=1
            pred[ix]=z["logits"].mean(0).argmax(1)
    assert np.all(assigned==1)
    return pred

def weighted_f1(m):
    denom=m.sum(-1)+m.sum(-2)
    diagonal=np.diagonal(m,axis1=-1,axis2=-2)
    return np.divide(2*diagonal,denom,out=np.zeros_like(diagonal,dtype=float),where=denom>0).mean(-1)

def ci(point,draw,clip=(-1.,1.)):
    low,high=2*point-np.quantile(draw,[.975,.025])
    return dict(interval=[max(clip[0],min(float(low),point)),min(clip[1],max(float(high),point))],
                raw_basic=[float(low),float(high)],point_inclusion_adjusted=not low<=point<=high)

def report(data,p,base,seed=417):
    y=data["y"]
    family=data["families"]
    by={v:macro(y[family==v],p[family==v],np.unique(y[family==v])) for v in sorted(set(family))}
    point=macro(y,p)
    accuracy=float((y==p).mean())
    bootstrap={}
    for kind,g in (("key",data["keys"]),("family",family)):
        inds=[np.flatnonzero(g==k) for k in sorted(set(g))]
        matrices=np.array([confusion_matrix(y[i],p[i],labels=FIXED) for i in inds])
        other=np.array([confusion_matrix(y[i],base[i],labels=FIXED) for i in inds]) if base is not None else None
        counts=np.random.default_rng(seed).multinomial(len(inds),np.ones(len(inds))/len(inds),size=800)
        m=(counts@matrices.reshape(len(inds),-1)).reshape(-1,26,26)
        samples=weighted_f1(m)
        entry={"macro_f1":ci(point,samples,(0.,1.)),
               "accuracy":ci(accuracy,np.trace(m,axis1=1,axis2=2)/m.sum((1,2)),(0.,1.))}
        if other is not None:
            other_res=(counts@other.reshape(len(inds),-1)).reshape(-1,26,26)
            entry["paired_macro_f1"]=ci(point-macro(y,base),samples-weighted_f1(other_res))
        bootstrap[kind]=entry
    mat=confusion_matrix(y,p,labels=FIXED)
    denom=mat.sum(0)+mat.sum(1)
    fs=np.divide(2*mat.diagonal(),denom,out=np.zeros(26),where=denom>0)
    hard=[list(data["labels"]).index(n) for n in HARD]
    keep=[i for i in FIXED if i not in hard]
    collapsed={v:i for i,v in enumerate(keep)}
    collapsed.update({i:20 for i in hard})
    ym=[collapsed[i] for i in y]
    pm=[collapsed[i] for i in p]
    exploratory=confusion_matrix(ym,pm,labels=range(21))
    return dict(accuracy=accuracy,macro_f1=point,worst_family=min(by.values()),family_macro_f1=by,bootstrap=bootstrap,
                per_class_f1=dict(zip(data["labels"].tolist(),fs.tolist())),
                six_class_order=HARD,six_class_confusion=mat[np.ix_(hard,hard)].tolist(),
                six_class_errors_to_outside=(mat[hard].sum(1)-mat[np.ix_(hard,hard)].sum(1)).tolist(),
                exploratory_collapsed_macro_f1=float(np.divide(2*exploratory.diagonal(),exploratory.sum(0)+exploratory.sum(1),
                    out=np.zeros(21),where=(exploratory.sum(0)+exploratory.sum(1))>0).mean()))

def produce_ensemble(data,splits):
    for protocol,folds in splits.items():
        candidates = {
            mode: files(block, mode, protocol, len(folds))
            for block, modes in SEQUENCE.items() if block != "B8"
            for mode in modes
            if mode.startswith("B") and not mode.endswith(("_shuffle", "_lgb"))
        }
        if not all(candidates.values()):
            continue
        folder=ROOT/"B7"/"B7"
        folder.mkdir(parents=True,exist_ok=True)
        for i in range(len(folds)):
            path=folder/f"{protocol}-{i:02d}.npz"
            if path.exists():
                continue
            ranked=sorted(candidates,key=lambda k:-json.loads(candidates[k][i].with_suffix(".json").read_text())["inner_score"])[:2]
            cal=[]; logits=[]; ix=None; held=None
            for mode in ranked:
                with np.load(candidates[mode][i],allow_pickle=False) as z:
                    if ix is not None:
                        assert np.array_equal(ix,z["cal_ids"])
                        assert np.array_equal(held,z["held"])
                    ix=z["cal_ids"]
                    held=z["held"]
                    cal.append(z["cal"])
                    logits.append(z["logits"])
            logits=np.concatenate(logits)
            z=np.mean(cal,axis=0)
            y=data["y"][ix]
            def objective(t):
                x=z/np.exp(t)
                return (logsumexp(x,axis=1)-x[np.arange(len(y)),y]).mean()
            T=float(np.exp(minimize_scalar(objective,bounds=(-2.3,2.3),method="bounded").x))
            conf=softmax(z/T,axis=1).max(1)
            thresholds=np.quantile(conf,[0,.1,.2,.3,.4,.5]).tolist()
            with path.open("xb") as f:
                np.savez_compressed(f,held=held,logits=logits/T,cal_ids=ix,cal=z/T)
            save_json(path.with_suffix(".json"),dict(selected_modes=ranked,temperature=T,thresholds=thresholds))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("block",choices=(*SEQUENCE,"B7"))
    args=parser.parse_args()
    data=load_data()
    folds=json.loads((ROOT/"splits.json").read_text())["folds"]
    if args.block=="B7":
        produce_ensemble(data,folds)
    active=(*SEQUENCE,"B7") if args.block=="B7" else (args.block,)
    ans={}
    for protocol,ff in folds.items():
        n=len(ff)
        exact=files("B1","base",protocol,n)
        if not exact:
            ans[protocol]={"status":"NOT RUN: same-budget comparator incomplete"}
            continue
        base=predictions(exact,len(data["y"]))
        results={}
        for block in active:
            for mode in SEQUENCE.get(block,("B7",)):
                ffmode=files(block,mode,protocol,n)
                if not ffmode:
                    results[mode]={"status":"NOT RUN: missing outer predictions"}
                    continue
                results[mode]=report(data,predictions(ffmode,len(base)),base)
                results[mode]["fold_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ffmode}
                if mode=="B7":
                    passes=[];correct=[]
                    for p in ffmode:
                        with np.load(p,allow_pickle=False) as z:
                            conf=softmax(z["logits"].mean(0),axis=1).max(1)
                            decisions=conf[:,None]>=json.loads(p.with_suffix(".json").read_text())["thresholds"]
                            passes.append(decisions)
                            correct.append(z["logits"].mean(0).argmax(1)==data["y"][z["held"]])
                    a=np.vstack(passes)
                    ok=np.concatenate(correct)
                    results[mode]["risk_coverage"]=[dict(coverage=float(mask.mean()),
                       risk=float(1-ok[mask].mean()) if mask.any() else None) for mask in a.T]
        ans[protocol]=results
    gates = SHUFFLE if args.block == "B7" else {m: s for m, s in SHUFFLE.items() if m == args.block}
    if gates:
        lo=ans["leave-family-out"]
        bykey=ans["key-repeat-1"]
        verdict={}
        if args.block != "B7":
            # Block reports compare against the completed B1 baseline.
            for protocol, group in (("leave-family-out", lo), ("key-repeat-1", bykey)):
                baseline_paths = files("B1", "base", protocol, len(folds[protocol]))
                if baseline_paths and "base" not in group:
                    group["base"] = report(data, predictions(baseline_paths, len(data["y"])), None)
        for mode,control in gates.items():
            if any("macro_f1" not in lo.get(x,{}) for x in (mode,control,"base")):
                verdict[mode]="NOT RUN: missing matched outer comparison"
                continue
            x=lo[mode]
            diff=x["macro_f1"]-lo["base"]["macro_f1"]
            shuffled=lo[control]["macro_f1"]-lo["base"]["macro_f1"]
            low,high=x["bootstrap"]["key"]["paired_macro_f1"]["interval"]
            if diff<=0 and bykey.get(mode,{}).get("macro_f1",-1)>bykey.get("base",{}).get("macro_f1",1):
                verdict[mode]="key-only gain: family memory"
            elif low<=0<=high:
                verdict[mode]="inconclusive"
            elif diff>0 and low>0 and shuffled<=.5*diff and x["worst_family"]>=lo["base"]["worst_family"]:
                verdict[mode]="eligible"
            else:
                verdict[mode]="failed improvement gate"
        ans["gate"]=verdict
    path=ROOT/f"{args.block}-report.json"
    if not path.exists():save_json(path,ans)
    with (ROOT/"STATUS.md").open("a",encoding="utf-8") as f:
        f.write(f"\n- {args.block} aggregation attempted: {path.name}; missing cells marked explicitly.\n")
if __name__=="__main__":
    main()
