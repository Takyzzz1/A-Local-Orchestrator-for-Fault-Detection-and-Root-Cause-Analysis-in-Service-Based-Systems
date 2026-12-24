"""Fit and calibrate GNN1 on split-v2 Train keys without loading the carved Test."""
from collections import defaultdict
import json

import joblib
import numpy as np
import torch
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from run_dec04_gnn1_nested import (CONTEXT_GROUPS, DynamicEntityAnomalyModel, PRE_FEATURES,
    RATES, SEEDS, boot_binary, features, prepare, prepare_fold, raw, temperature, threshold)
from run_dec04_gnn0_resolver import cluster_draws
from split_v2_sprint_common import DATASET, RUNS, SCOPE, check_deadline, counts, csv_write, finish, key, load_split, read, status, write
from train_gnn1_dynamic_reviewed import materialize
from train_gnn2_dkg_26_proxy import TELEMETRY

OUT=RUNS/"split-v2-gnn1-v1"
MODES=("full","no_context","telemetry_only")


def inputs(records):
    source=read(DATASET/"report.json")
    data=materialize(records,source,**TELEMETRY)
    offset=defaultdict(int)
    histories=[]
    truth=[]
    for r,a in records:
        s=r["split"]
        history,label,group=data[s][offset[s]]
        offset[s]+=1
        assert group==r["group_id"] and int(label)==int(a["proposed_label"]=="fault")
        histories.append(history)
        truth.append(int(label))
    base=len(source["model_feature_columns"])
    starts=(base+len(PRE_FEATURES)+np.cumsum([0]+[len(c) for c in CONTEXT_GROUPS.values()]))[:-1]
    observed=np.array([any(bool((f.node_features[f.target_rows[0],starts]<.5).any()) for f in h) for h in histories])
    return histories,np.array(truth),observed,base


def rf_features(rows):
    # The historical reference used prediction time minus cutoff. That delay can overlap the witness.
    return np.asarray([features(r)[1:] for r in rows])


def rf_scores(fits,x):
    pred=np.mean([m.predict_proba(x)[:,1] for m in fits],axis=0)
    p=np.clip(pred,1e-7,1-1e-7)
    return np.log(p/(1-p))


def score_report(records,y,context,p,cuts):
    ids=np.arange(len(y))
    groups=np.array([key(r["group_id"]) for r,_ in records])
    pred=p[:,None]>=cuts
    state=np.where(pred[:,0],1,np.where(pred[:,1],-1,0))
    names=("ap","auc","recall_1pct","recall_2_5pct","far_1pct","far_2_5pct")
    result={}
    for name,ix in (("all",ids),("has_context",ids[context]),("no_context",ids[~context])):
        if not len(ix):
            result[name]={"counts":counts([]),"status":"NOT ESTIMABLE"}
            continue
        result[name]={"counts":counts([records[i] for i in ix])}
        if len(np.unique(y[ix]))==2:
            m,ci=boot_binary(y,p,pred,ix,groups)
            result[name].update(metrics=dict(zip(names,m)),group_ci95=dict(zip(names,ci)))
        decided=state[ix]>=0
        point=float((state[ix][decided]==y[ix][decided]).mean()) if decided.any() else None
        draws=cluster_draws(groups[ix],350)
        sampled=[]
        for draw in draws:
            sub=ix[draw]
            known=state[sub]>=0
            if known.any():
                sampled.append(float((state[sub][known]==y[sub][known]).mean()))
        result[name]["three_state"]={"coverage":float(decided.mean()),"accuracy":point,
            "coverage_group_ci95":np.quantile([decided[i].mean() for i in draws],[.025,.975]).tolist(),
            "accuracy_group_ci95":np.quantile(sampled,[.025,.975]).tolist() if sampled else None,
            "normal":int((state[ix]==0).sum()),"fault":int((state[ix]==1).sum()),
            "uncertain":int((state[ix]==-1).sum()),
            "false_negatives_at_far_1pct":int(((y[ix]==1)&~pred[ix,0]).sum())}
    return result


def infer_neural(records,histories,base,state,mode):
    rows=[r for r,_ in records]
    ids=np.arange(len(rows))
    logits=[]
    for final in state["outer"]:
        local={i:prepare(histories[i],rows[i],base,final["floor"],mode) for i in ids}
        model=DynamicEntityAnomalyModel(local[0][0].node_features.shape[1],hidden=state["config"]["hidden"])
        model.load_state_dict(final["state"])
        logits.append(raw(model,local,ids))
    z=np.mean(logits,axis=0)
    return z,expit(z/state["temperature"])


def main():
    check_deadline()
    assert (RUNS/"split-v2-gnn0-v1/manifest.json").is_file()
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    train,val=(load_split(s) for s in ("train","validation"))
    records=train+val
    rows=[r for r,_ in records]
    n=len(train)
    fit,hold=np.arange(n),np.arange(n,len(rows))
    histories,y,context,base=inputs(records)
    group=np.array([key(r["group_id"]) for r in rows])
    inner=list(GroupKFold(3).split(fit,y[fit],group[fit]))
    OUT.mkdir()
    reports={}
    logits={}
    for mode in MODES:
        check_deadline()
        path=OUT/f"{mode}.pt"
        p,cuts,metadata=prepare_fold(rows,histories,y,mode,base,fit,hold,inner,path)
        saved=torch.load(path,weights_only=True)
        z_tr,z_va=saved["oof_raw"].numpy(),saved["outer_raw"].numpy()
        score_tr=expit(z_tr/saved["temperature"])
        reports[mode]={"selection":metadata,"thresholds":cuts,
                       "train_cv":score_report(train,y[fit],context[fit],score_tr,cuts),
                       "validation":score_report(val,y[hold],context[hold],p,cuts)}
        logits[mode]=(np.r_[z_tr,z_va],np.r_[score_tr,p])
        print(mode,metadata["epoch"],flush=True)
    x=rf_features(rows)
    def fit_models(ix):
        return [RandomForestClassifier(250,min_samples_leaf=3,random_state=s,n_jobs=1).fit(x[ix],y[ix]) for s in SEEDS]
    oof=np.zeros(n)
    for a,b in inner:
        oof[b]=rf_scores(fit_models(a),x[b])
    rf=fit_models(fit)
    z=rf_scores(rf,x[hold])
    t=temperature(y[fit],oof)
    p0,p1=expit(oof/t),expit(z/t)
    cuts=[threshold(y[fit],p0,rate) for rate in RATES]
    joblib.dump({"models":rf,"temperature":t,"thresholds":cuts},OUT/"nonsemantic_rf.joblib")
    reports["nonsemantic_rf"]={"temperature":t,"thresholds":cuts,
                               "train_cv":score_report(train,y[fit],context[fit],p0,cuts),
                               "validation":score_report(val,y[hold],context[hold],p1,cuts)}
    logits["nonsemantic_rf"]=(np.r_[oof,z],np.r_[p0,p1])
    csv_write(OUT/"logits.csv",[{"split_v2":"train_oof" if i<n else "validation","group":r["group_id"],
        "target":r["target_entity_id"],"cutoff":r["prediction_time"],"bundle":r["source_bundle"],
        "key":group[i],"label":int(y[i]),"has_context":bool(context[i]),
        **{k:v for mode,(zs,ps) in logits.items() for k,v in ((mode+"_logit",zs[i]),(mode+"_probability",ps[i]))}}
        for i,r in enumerate(rows)])
    csv_write(OUT/"validation-fn.csv",[
        {"mode":m,"group":rows[i]["group_id"],"target":rows[i]["target_entity_id"],"bundle":rows[i]["source_bundle"],
         "cutoff":rows[i]["prediction_time"],"has_context":bool(context[i]),"score":p[i]}
        for m,(_,p) in logits.items() for i in hold if y[i] and p[i]<reports[m]["thresholds"][0]])
    write(OUT/"report.json",{"status":"RAN","scope":SCOPE,"seeds":SEEDS,"protocol":"Three-fold Train normalized-key CV; Validation v2 report-only. Early stopping and temperature/FAR thresholds use Train only.",
          "early_stopping":"Hyperparameters evaluated via Train OOF for seed 1305; ensemble refit across three seeds. Curves in each model selection block.",
          "features":"Full includes six context blocks and earlier periodic probe telemetry; no_context removes six, telemetry_only uses measurement channels and causal delta/slope/z-score. All exclude class, locator and phase.",
          "rf_baseline":"Cutoff gaps, counts, measured value summaries, observation lag; prediction-time minus last cutoff omitted to avoid witness scheduling. It is a diagnostic, not a telemetry detector.",
          "three_state":"Fault at strict FAR cap 1%; uncertain between the 2.5% and 1% thresholds; normal below the permissive cut.",
          "models":reports})
    finish(OUT)
    status("C3 RAN · GNN1 và RF, FAR/uncertain, logits OOF đã khóa; chuyển GNN2.")


if __name__=="__main__":
    main()
