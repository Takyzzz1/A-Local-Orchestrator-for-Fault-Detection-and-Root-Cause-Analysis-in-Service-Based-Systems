"""Calibrate independent model outputs using only nested OOF development logits."""
import csv

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit, logsumexp, softmax
from scipy.stats import binomtest
from sklearn.model_selection import GroupKFold

from evaluate_fresh_frozen_v2 import type_score
from independent_v1_data import OUT, development, disk_guard
from run_dec04_gnn0_resolver import cluster_draws, exact_kinds, row_locator
from independent_v1_train import REPEATS, OUTER
from build_split_v2 import read_csv
from split_v2_sprint_common import DATASET, RUNS, counts, finish, key, read, status, write
import json


def oof(task, mode):
    p=OUT/task
    result=[]
    for i in range(1,4):
        with np.load(p/f"key-repeat-{i}-oof.npz",allow_pickle=False) as f:
            idx=f["indices"]
            if not np.array_equal(idx,np.arange(len(idx))):
                raise ValueError("OOF logits do not cover full task")
            values=f[mode]
        result.append(logit(np.clip(values,1e-7,1-1e-7)) if mode=="rf" else values.mean(0))
    return np.asarray(result)


def temp(z,y):
    def fun(logt):
        a=z/np.exp(logt)
        if a.ndim==1:
            return float(np.mean(np.logaddexp(0,a)-y*a))
        return float(np.mean(logsumexp(a,axis=1)-a[np.arange(len(y)),y]))
    f=minimize_scalar(fun,bounds=(-3,4),method="bounded")
    return float(np.exp(f.x)),fun(0),fun(f.x)


def ece(p,y):
    if p.ndim==1:
        pred=p>=.5
        confidence=np.maximum(p,1-p)
    else:
        pred=p.argmax(1)
        confidence=p.max(1)
    correct=pred==y
    bins=np.minimum((confidence*15).astype(int),14)
    return float(sum(m.mean()*abs(correct[m].mean()-confidence[m].mean())
                     for i in range(15) if (m:=bins==i).any()))


def cp(k,n):
    if not n:
        return None
    v=binomtest(int(k),int(n)).proportion_ci(method="exact")
    return [v.low,v.high]


def confidence_scores(p):
    sorted_p=np.sort(p,axis=1)
    return {"max_probability":sorted_p[:,-1],
            "margin":sorted_p[:,-1]-sorted_p[:,-2],
            "negative_entropy":(p*np.log(np.maximum(p,1e-20))).sum(1)}


def choose_abstain(y,p,keys):
    correct=p.argmax(1)==y
    result={}
    for name,score in confidence_scores(p).items():
        order=np.argsort(-score,kind="stable")
        risk=1-np.cumsum(correct[order])/np.arange(1,len(order)+1)
        best=None
        curve=[]
        for n,i in enumerate(order,1):
            if n<len(order) and score[order[n]]==score[i]:
                continue
            chosen=order[:n]
            kw=np.unique(keys[chosen])
            yes=sum(bool(correct[chosen][keys[chosen]==k].all()) for k in kw)
            ci=cp(yes,len(kw))
            point={"threshold":float(score[i]),"coverage":n/len(order),"accuracy":float(correct[chosen].mean()),
                   "accepted_rows":n,"accepted_keys":len(kw),"accuracy_cp95_rows":cp(correct[chosen].sum(),n),
                   "all_correct_cp95_keys":ci}
            curve.append(point)
            if ci[0]>=.80:
                best=point
        result[name]={"aurc":float(risk.mean()),"selected":best,"risk_coverage":curve}
    best=min(result,key=lambda name:result[name]["aurc"])
    return best,result


def conformal(scores,truth,alpha):
    neg=np.sort(scores[truth==0])
    rank=int(np.ceil((len(neg)+1)*(1-alpha)))
    return float(np.nextafter(neg[rank-1],np.inf)) if 1<=rank<=len(neg) else float(np.nextafter(1.,np.inf))


def grid_resolver(rows,classes,source):
    k=exact_kinds([r for r,_ in rows],DATASET,source)
    a=[row_locator(r) for r,_ in rows]
    both=np.array([x in classes and z in classes and x!=z for x,z in zip(k,a,strict=True)])
    out=np.array([classes.index(x if x in classes else z) if x in classes or z in classes else -1
                  for x,z in zip(k,a,strict=True)])
    out[both]=-1
    return out


def main():
    disk_guard()
    output=OUT/"calibration-artifacts-v1"
    if output.exists() or (OUT/"calibration.json").exists():
        raise FileExistsError("Calibration already started")
    rows,origin,source=development()
    idx=origin=="train-v2"
    keys=np.array([key(r["group_id"]) for r,_ in rows])
    classes=read(OUT/"gnn0/lineage.json")
    y=np.array(classes["target"])
    names=sorted(source["classes"])
    z=oof("gnn0","gatv2").mean(0)
    g0t,before,after=temp(z[idx],y[idx])
    calibrated=softmax(z/g0t,axis=1)
    resolved=grid_resolver(rows,names,source)
    missing=(resolved<0)&idx
    best,aud=choose_abstain(y[missing],calibrated[missing],keys[missing])
    selected=aud[best]["selected"]
    standalone,stand=choose_abstain(y[idx],calibrated[idx],keys[idx])
    support={side:counts([row for row,part in zip(rows,origin,strict=True) if part==side])
             for side in ("train-v2","validation-v2","validation-new")}
    results={"status":"RAN","scope":"development proxy; Train-origin nested OOF calibration","support":support,
             "chosen_gnn0_fallback":best,"gnn0":{},"gnn1":{}}
    for side in ("train-v2","validation-v2","validation-new"):
        take=origin==side
        covered=(resolved>=0)&take
        groups=np.unique(keys[covered])
        success=resolved==y
        x=int(success[covered].sum())
        f=(resolved<0)&take
        accepted=f&(confidence_scores(calibrated)[best]>=selected["threshold"]) if selected is not None else np.zeros(len(y),bool)
        results["gnn0"][side]={"n":int(take.sum()),"resolver_rows":int(covered.sum()),
                               "resolver_accuracy":x/int(covered.sum()) if covered.any() else None,
                               "resolver_exact_ci_by_all_correct_keys":cp(sum(bool(success[covered&(keys==k)].all()) for k in groups),len(groups)),
                               "resolver_exact_ci_rows":cp(x,covered.sum()),
                               "model_only_on_abstain":float((z[f].argmax(1)==y[f]).mean()) if f.any() else None,
                               "model_only_accuracy":float((z[take].argmax(1)==y[take]).mean()),
                               "hybrid_coverage":float((covered|accepted).sum()/take.sum()),
                               "hybrid_accuracy_abstain_wrong":float((x+(z[accepted].argmax(1)==y[accepted]).sum())/take.sum())}
    old=read(RUNS/"split-v2-gnn0-v1/report.json")
    old_rows=[r for r in read_csv(RUNS/"split-v2-gnn0-v1/logits.csv") if r["split_v2"]=="train_oof"]
    old_z=np.array([json.loads(r["raw_logits"]) for r in old_rows])
    old_y=np.array([old["classes"].index(r["class_label"]) for r in old_rows])
    _,old_before,old_after=temp(old_z,old_y)
    only_v2=origin!="validation-new"
    type_labels=np.array([r["target_entity_class"] for r,_ in rows])
    v2_evidence={}
    for name in names:
        a=only_v2&(type_labels==name)
        v2_evidence[name]={"rows":int(a.sum()),"resolved":int((a&(resolved>=0)).sum()),
                           "unresolved":int((a&(resolved<0)).sum())}
    results["gnn0"].update(temperature=g0t,nll_before=before,nll_after=after,
                           ece_before=ece(softmax(z[idx],axis=1),y[idx]),ece_after=ece(calibrated[idx],y[idx]),
                           fallback=selected,standalone_detector=standalone,standalone_threshold=stand[standalone]["selected"],
                           old_temperature_investigation={"old_T":old["temperature"],
                              "old_train_oof_nll_before":old_before,"old_train_oof_nll_after_refit":old_after,
                              "old_ece_before":ece(softmax(old_z,axis=1),old_y),
                              "old_ece_after":ece(softmax(old_z/old["temperature"],axis=1),old_y),
                              "old_median_abs_logit":float(np.median(np.abs(old_z))),
                              "new_median_abs_logit":float(np.median(np.abs(z[idx]))),
                              "old_settings":"Feature transform asinh; fit spec vocab within Train; AdamW default weight decay=.01, fixed 14 epochs. Label sparsity and proxy ambiguity can inflate weighted logits.",
                              "assessment":"A large optimal T is evidence of excessive logit magnitude relative to correctness. Input scaling, regularization and selected epoch all change in new nested model; their causal contributions have not been isolated.",
                              "new_T_outside_target":not .5<=g0t<=5},
                           resolver_evidence_train_validation_v2_only=v2_evidence,
                           resolver_coverage_note="Resolver uses exact kind or recognized target API path. Train-v2 and Validation-v2 indicate lower coverage where source evidence lacks exact target/spec/API mapping (six telemetry-shared classes); no Test or fresh errors used to design this policy.")
    output.mkdir()
    np.savez_compressed(output/"gnn0-probabilities.npz",raw_logits=z,calibrated=calibrated)
    write(output/"risk-coverage.json",{"unresolved":aud,"standalone":stand})
    yl=np.array(read(OUT/"gnn1/lineage.json")["target"])
    for name in ("full","no_context","telemetry_only","rf"):
        z=oof("gnn1",name)
        zp=z.mean(0)
        temperature,bl,al=temp(zp[idx],yl[idx])
        p=expit(zp/temperature)
        cuts=[conformal(p[idx],yl[idx],a) for a in (.01,.025)]
        repeat_cuts=[[conformal(expit(q[idx]/temperature),yl[idx],a) for a in (.01,.025)] for q in z]
        folds_out=[]
        for rep,seed in enumerate(REPEATS):
            for fold,(_,held) in enumerate(GroupKFold(OUTER,shuffle=True,random_state=seed).split(yl,groups=keys)):
                held=held[idx[held]]
                folds_out.append({"repeat":rep+1,"fold":fold+1,"n_negative":int((yl[held]==0).sum()),
                                  "thresholds":[conformal(expit(z[rep,held]/temperature),yl[held],a) for a in (.01,.025)]})
        disk_guard()
        np.savez_compressed(output/f"gnn1-{name}-probability.npz",raw_logits=zp,calibrated=p)
        blocks={}
        for side in ("train-v2","validation-v2","validation-new"):
            sm=origin==side
            state=np.where(p[sm]>=cuts[0],1,np.where(p[sm]>=cuts[1],-1,0))
            decided=state>=0
            by={}
            for alpha,t in zip((.01,.025),cuts):
                invalid=yl[sm]==0
                fault=~invalid
                draws=cluster_draws(keys[sm],300)
                hit=p[sm]>=t
                rr=[hit[ix][fault[ix]].mean() for ix in draws if fault[ix].any()]
                ff=[hit[ix][invalid[ix]].mean() for ix in draws if invalid[ix].any()]
                by[str(alpha)]={"recall":float(hit[fault].mean()),"far":float(hit[invalid].mean()),
                                "recall_key_ci95":np.quantile(rr,[.025,.975]).tolist() if rr else None,
                                "far_key_ci95":np.quantile(ff,[.025,.975]).tolist() if ff else None}
            blocks[side]={"n":int(sm.sum()),"coverage":float(decided.mean()),
                          "conditional_accuracy":float((state[decided]==yl[sm][decided]).mean()),"operating":by}
        results["gnn1"][name]={"temperature":temperature,"thresholds":cuts,"thresholds_by_repeat":repeat_cuts,
                              "thresholds_by_outer_fold":folds_out,
                              "nll_before":bl,"nll_after":al,"ece_before":ece(expit(zp[idx]),yl[idx]),
                              "ece_after":ece(p[idx],yl[idx]),"operating":blocks}
    z2=oof("gnn2","gatv2").mean(0)
    np.savez_compressed(output/"gnn2-probabilities.npz",raw_logits=z2,calibrated=softmax(z2,axis=1))
    results["cost"]={"fault":1,"normal_for_fault_cost":5,"false_alarm_cost":1,"uncertain_manual_review_cost":.5,
                     "notes":"Illustrative costs, not optimized against Validation. Thresholds are only constrained by Train-OOF FAR."}
    write(OUT/"calibration.json",results)
    p=OUT/"validation-looks.csv"
    with p.open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["layer","look","partition","purpose","selected_parameters"])
        for task in ("gnn0","gnn1","gnn2"):
            w.writerow([task,1,"Validation-v2 + Validation-new","Report-only origin slices from nested OOF; no separate training/selection on a standalone validation metric.","none"])
    finish(output)
    status("Independent-v1 4 RAN · Train OOF T/ECE, ngưỡng exact + conformal FAR; ghi một lượt Validation report-only.")


if __name__=="__main__":
    main()
