"""Summarize saved external-2 predictions without loading any classifier."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

BASE=Path("runs/rcaeval-v2/name-rule-external-2")
LABELS=("edge-api","security","business","data","messaging","support")
MODELS=("name_rule_v1","v2-rule")
REPS=10000
SEED=67129


def wilson(k,n,z):
    p=k/n
    d=1+z*z/n
    center=(p+z*z/(2*n))/d
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return np.clip([center-half,center+half],0,1)


def class_counts(matrix):
    tp=np.diagonal(matrix[...,:len(LABELS)],axis1=-2,axis2=-1)
    ref=matrix.sum(axis=-1)
    pred=matrix.sum(axis=-2)[...,:len(LABELS)]
    return tp,ref,pred


def metrics(matrix):
    tp,ref,pred=class_counts(matrix)
    f1=np.divide(2*tp,ref+pred,out=np.zeros_like(tp,dtype=float),where=ref+pred>0)
    macro=(f1*(ref>0)).sum(axis=-1)/(ref>0).sum(axis=-1)
    assigned=pred.sum(axis=-1)
    selected=np.divide(tp.sum(axis=-1),assigned,out=np.full_like(assigned,np.nan,dtype=float),where=assigned>0)
    return dict(accuracy=tp.sum(axis=-1)/ref.sum(axis=-1),assigned_accuracy=selected,macro_f1=macro)


def service_intervals(matrix):
    tp,ref,pred=class_counts(matrix)
    z=NormalDist().inv_cdf(.975)
    joint_z=NormalDist().inv_cdf(1-.05/(2*(ref>0).sum()))
    jaccard=np.array([wilson(t,a+b-t,joint_z) for t,a,b in zip(tp,ref,pred) if a>0])
    return dict(accuracy=wilson(tp.sum(),ref.sum(),z),
                assigned_accuracy=wilson(tp.sum(),pred.sum(),z),
                macro_f1=np.mean(2*jaccard/(1+jaccard),axis=0))


def percentile(values):
    return np.nanquantile(values,[.025,.975]).tolist()


def main():
    with (BASE/"PREDICTIONS_v2.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    logged=[json.loads(x) for x in (BASE/"EVALUATION_v2_JOURNAL.jsonl").read_text().splitlines()]
    assert len(rows)==len(logged)==210
    key=lambda r:(r["model"],r["system"],r["service"],r["label"],r["tier"])
    assert len(set(map(key,rows)))==210 and set(map(key,rows))==set(map(key,logged))
    systems=sorted({r["system"] for r in rows})
    assert len(systems)==5
    counts=np.random.default_rng(SEED).multinomial(len(systems),[1/len(systems)]*len(systems),size=REPS)
    prediction=(*LABELS,"unknown")
    out={"systems":systems,"replicates":REPS,"seed":SEED,"methods":{}}
    boot={}
    for model in MODELS:
        m=np.zeros((len(systems),len(LABELS),len(prediction)),dtype=int)
        for r in rows:
            if r["model"]==model:
                m[systems.index(r["system"]),LABELS.index(r["truth"]),prediction.index(r["label"])]+=1
        pooled=m.sum(axis=0)
        assert pooled.sum()==70
        boot[model]=metrics(np.einsum("bs,sij->bij",counts,m))
        point=metrics(pooled)
        service=service_intervals(pooled)
        out["methods"][model]={k:dict(point=float(v),wilson=list(service[k]),
                                     bootstrap=percentile(boot[model][k])) for k,v in point.items()}
    out["paired_v2_minus_v1"]={
        k:dict(point=out["methods"]["v2-rule"][k]["point"]-out["methods"]["name_rule_v1"][k]["point"],
               bootstrap=percentile(boot["v2-rule"][k]-boot["name_rule_v1"][k])) for k in boot["v2-rule"]}
    rule=[r for r in rows if r["model"]=="v2-rule"]
    out["tiers"]={}
    for group,subset in (("T1-T3",[r for r in rule if r["tier"]!="T4"]),("T4",[r for r in rule if r["tier"]=="T4"])):
        wrong=[{k:r[k] for k in ("system","service","truth","label")} for r in subset if r["label"]!=r["truth"]]
        out["tiers"][group]={"n":len(subset),"correct":len(subset)-len(wrong),"errors":wrong}
    llm_unknown=[r for r in logged if r["model"]=="v2-llm" and r["label"]=="unknown"]
    assert len(llm_unknown)==60
    out["llm_unknown"]={"validated_model_unknown":len(llm_unknown),"parse_or_format_error":0,"other":0,
                       "reported_tiers":dict(Counter(r["tier"] for r in llm_unknown))}
    (BASE/"POST_EVAL_STATISTICS.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
