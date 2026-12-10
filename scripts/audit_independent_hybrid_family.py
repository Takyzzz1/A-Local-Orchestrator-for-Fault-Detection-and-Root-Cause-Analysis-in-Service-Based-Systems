"""Strict family-held hybrid with fold-local cross-fitted calibration."""
import numpy as np
import torch
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier

import independent_v1_train as train
from audit_independent_saved import block, hybrid
from calibrate_independent_v1 import choose_abstain, grid_resolver, temp
from independent_v1_data import OUT, development, disk_guard
from run_independent_audit_experiments import AUDIT, inputs, model_logits
from split_v2_sprint_common import finish, read, status, write


def main():
    torch.set_num_threads(1)
    disk_guard()
    rows,origin,source=development()
    data,_,_,classes=inputs("gnn0",rows,origin,source,include_variants=False)
    resolver=grid_resolver(rows,classes,source)
    out=AUDIT/"strict-family-hybrid"
    if (out/"manifest.json").exists():
        return
    out.mkdir(parents=True,exist_ok=True)
    protocols=train.outer_folds(data)
    for name in ("key-repeat-1","leave-family-out"):
        summary=out/f"{name}.json"
        if summary.exists():
            continue
        selected=[]
        masks=np.asarray([r.x[r.target,1::2].flatten() for r in data.rows])
        for i,(fit,hold) in enumerate(protocols[name]):
            disk_guard()
            file=out/f"{name}-fold{i:02d}.json"
            if file.exists():
                selected.append(read(file))
                continue
            cfg=read(OUT/"gnn0"/f"{name}-fold{i:02d}.json")["config"]
            seed=2026120490+i
            fixed_epoch=8
            dev=np.empty((len(data.rows),26),dtype=np.float32)
            for a,b in train.inner_folds(data,fit,seed):
                dev[b]=model_logits("gnn0",data,a,b,cfg,fixed_epoch,True,seed)
            t,_,_=temp(dev[fit],data.y[fit])
            unknown=fit[resolver[fit]<0]
            method,curves=choose_abstain(data.y[unknown],softmax(dev[unknown]/t,axis=1),data.keys[unknown])
            cut=curves[method]["selected"]
            pred=model_logits("gnn0",data,fit,hold,cfg,fixed_epoch,True,seed)
            cal={"gnn0":{"temperature":t,"fallback":cut},"chosen_gnn0_fallback":method}
            table=hybrid(pred,origin[hold],data.y[hold],resolver[hold],classes,cal)["all"]
            available=RandomForestClassifier(n_estimators=120,min_samples_leaf=3,n_jobs=1,random_state=seed)
            availability=available.fit(masks[fit],data.y[fit]).predict(masks[hold])
            labels=data.y.copy()
            rng=np.random.default_rng(seed)
            for group in sorted(set(data.keys[unknown])):
                ids=unknown[data.keys[unknown]==group]
                labels[ids]=rng.permutation(labels[ids])
            permuted=model_logits("gnn0",data,fit,hold,cfg,fixed_epoch,True,seed,labels)
            missing=resolver[hold]<0
            row={"hybrid":table,"method":method,"threshold":cut,"temperature":t,
                 "availability_only_on_abstain":block(missing,availability==data.y[hold]),
                 "permuted_on_abstain":block(missing,permuted.argmax(1)==data.y[hold]),
                 "training_permuted_labels":int((labels[fit]!=data.y[fit]).sum())}
            disk_guard()
            write(file,row)
            selected.append(row)
            print(name,i+1,len(protocols[name]),flush=True)
        def aggregate(values):
            n=sum(v["n"] for v in values)
            return {"n":n,"accuracy":sum(v["n"]*(v["accuracy"] or 0.) for v in values)/n if n else None}
        points={k:aggregate([r["hybrid"][k] for r in selected]) for k in ("hybrid","model_on_cover","model_on_abstain")}
        for k in ("availability_only_on_abstain","permuted_on_abstain"):
            points[k]=aggregate([r[k] for r in selected])
        cells={k:aggregate([r["hybrid"]["cells"][k] for r in selected]) for k in selected[0]["hybrid"]["cells"]}
        write(summary,{"metrics":points,"cells":cells,"folds":len(selected),
                       "scope":"development proxy; family-held outer fit and calibration; one fixed 8-epoch seed per fold"})
        status(f"Independent audit strict hybrid {name} complete.")
    finish(out)


if __name__=="__main__":
    main()
    if not (AUDIT/"gnn2-priors"/"manifest.json").exists():
        from audit_independent_gnn2_priors import main as audit_priors
        audit_priors()
