"""Conditional LOFO hybrid follow-up. Reads no Test inputs."""
import argparse

import numpy as np
import torch
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier

import independent_v1_train as train
from audit_independent_saved import block
from calibrate_independent_v1 import choose_abstain, confidence_scores, grid_resolver, temp
from independent_v1_data import OUT, development, disk_guard
from independent_v1_runner import ensemble
from package_relation_type_v1 import conclusions
from relation_type_v1_data import RUN, replay
from run_dec04_gnn0_resolver import cluster_draws
from run_independent_audit_experiments import AUDIT, model_logits
from run_relation_type_v1 import crossfit, incident_features, make_set
from split_v2_sprint_common import finish, read, status, write


def decisions(z,types,y,t,detector,threshold):
    p=softmax(z/t,axis=1)
    a=confidence_scores(p)[detector]>=threshold["threshold"] if threshold else np.zeros(len(z),bool)
    cover=types>=0
    correct=z.argmax(1)==y
    return np.where(cover,types==y,a&correct),correct,cover|a


def main(shard=None,aggregate_only=False):
    key=read(RUN/"key-repeat-1/report.json")["results"]
    family=read(RUN/"leave-family-out/report.json")["results"]
    eligible=[m for m,v in conclusions(key,family).items() if v["verdict"]=="cải thiện hợp lệ"]
    if not eligible:
        status("Relation-type v1 gate did not qualify a variant; hybrid follow-up not triggered.")
        return
    torch.set_num_threads(1)
    disk_guard()
    records,meta,classes,_,_=replay()
    base=train.Packed(records)
    records0,_,source=development()
    types=grid_resolver(records0,classes,source)
    a_types=sorted(t for t,g in read(RUN/"provenance.json")["categories"].items() if g=="A")
    out=RUN/"hybrid-lofo"
    out.mkdir(exist_ok=True)
    parts={m:[] for m in [*eligible,"legacy","availability","permuted"]}
    idx=[]
    mask=np.asarray([r.x[r.target,1::2].flatten() for r in records])
    for i,(fit,held) in enumerate(train.outer_folds(base)["leave-family-out"]):
        if shard and i%shard[1]!=shard[0]:
            continue
        disk_guard()
        path=out/f"fold{i:02d}.npz"
        if not path.exists():
            if aggregate_only:
                raise ValueError(f"Missing hybrid checkpoint {path.name}")
            logits=RUN/"leave-family-out"/f"fold{i:02d}.npz"
            tuning=read(logits.with_suffix(".json"))
            old=read(AUDIT/"strict-family-hybrid"/f"leave-family-out-fold{i:02d}.json")
            old_cfg=read(OUT/"gnn0"/f"leave-family-out-fold{i:02d}.json")["config"]
            legacy=model_logits("gnn0",base,fit,held,old_cfg,8,True,2026120490+i)
            buffers={"legacy":np.stack(decisions(legacy,types[held],base.y[held],old["temperature"],old["method"],old["threshold"]))}
            if abs(buffers["legacy"][0].mean()-old["hybrid"]["hybrid"]["accuracy"])>1e-12:
                raise ValueError("Legacy hybrid replay disagrees with logged fold")
            forest=RandomForestClassifier(n_estimators=120,min_samples_leaf=3,n_jobs=1,random_state=2026120490+i)
            p=forest.fit(mask[fit],base.y[fit]).predict(mask[held])
            buffers["availability"]=p==base.y[held]
            labels=base.y.copy()
            rng=np.random.default_rng(2026120490+i)
            abstain=fit[types[fit]<0]
            for k in sorted(set(base.keys[abstain])):
                a=abstain[base.keys[abstain]==k]
                labels[a]=rng.permutation(labels[a])
            perm=model_logits("gnn0",base,fit,held,old_cfg,8,True,2026120490+i,labels)
            buffers["permuted"]=perm.argmax(1)==base.y[held]
            for mode in eligible:
                selected=tuning[mode]
                cfg=selected["configurations"][selected["selected"]]
                oof=np.empty((len(records),26),np.float32)
                seed=2026120500+i
                for j,(a,b) in enumerate(train.inner_folds(base,fit,seed)):
                    extra=(incident_features(records,meta,a_types,(a,b),seed+j+1) if mode=="V1"
                           else crossfit(base,a,b,seed+j+1))
                    packed=make_set(records,extra,np.r_[a,b])
                    oof[b]=ensemble("gnn0",packed,a,b,cfg,6,True)[1].mean(0)
                t,_,_=temp(oof[fit],base.y[fit])
                method,curves=choose_abstain(base.y[abstain],softmax(oof[abstain]/t,axis=1),base.keys[abstain])
                with np.load(logits,allow_pickle=False) as saved:
                    z=saved[mode].mean(0)
                buffers[mode]=np.stack(decisions(z,types[held],base.y[held],t,method,curves[method]["selected"]))
            with path.open("xb") as stream:
                np.savez_compressed(stream,**buffers)
        with np.load(path,allow_pickle=False) as saved:
            for name in parts:
                parts[name].append(saved[name])
        idx.extend(held)
        print("Hybrid",i+1,flush=True)
    if shard:
        return
    idx=np.asarray(idx)
    missing=types[idx]<0
    draws=cluster_draws(base.keys[idx],1000)
    missing_draws=[sample[missing[sample]] for sample in draws if missing[sample].any()]
    result={}
    for name,values in parts.items():
        p=np.concatenate(values,axis=-1)
        if p.ndim==1:
            result[name]={**block(missing,p),"key_ci95":np.quantile([p[j].mean() for j in missing_draws],[.025,.975]).tolist()}
            continue
        ci=np.quantile([p[0,j].mean() for j in draws],[.025,.975]).tolist()
        abstain={**block(missing,p[1]),
                 "key_ci95":np.quantile([p[1,j].mean() for j in missing_draws],[.025,.975]).tolist()}
        result[name]={"hybrid_accuracy":float(p[0].mean()),"key_ci95":ci,
                      "fallback_model_only_on_abstain":abstain,"coverage":float(p[2].mean())}
    legacy=np.concatenate(parts["legacy"],axis=-1)[0].astype(float)
    for mode in eligible:
        delta=np.concatenate(parts[mode],axis=-1)[0]-legacy
        result[mode]["paired_vs_legacy"]={"delta":float(delta.mean()),
            "key_ci95":np.quantile([delta[j].mean() for j in draws],[.025,.975]).tolist()}
    write(out/"report.json",{"development_proxy":True,"eligible":eligible,"results":result})
    finish(out)
    status("Relation-type v1 strict LOFO hybrid and legacy key bootstrap completed.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--shard",nargs=2,type=int)
    parser.add_argument("--aggregate-only",action="store_true")
    args=parser.parse_args()
    main(args.shard,args.aggregate_only)
