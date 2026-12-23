"""Summarize completed Prompt P folds and run its registered late-fusion comparison."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

import run_prompt_p as p


def paired(rows, metric, left, right):
    groups = defaultdict(list)
    for row in rows:
        a,b = [row["results"][k]["metrics"][metric] for k in (left,right)]
        if a is not None and b is not None:
            groups[row["outer"]].append(a-b)
    d = np.asarray([mean(v) for v in groups.values()])
    if not len(d):
        return None
    rng = np.random.default_rng(1305)
    b = rng.choice(d, size=(10000,len(d)),replace=True).mean(1)
    return [float(d.mean()),*np.quantile(b,[.025,.975]).tolist()]


def p1(row, branch):
    reference, train, val = p.fusion.load(Path(row["source"]))
    for dest,keys,logits in [(val,row["keys"],row["results"][branch]["logits"]),
                             *((train,b["keys"],b["logits"][branch]) for b in row["oof"])]:
        for k,z in zip(keys,logits,strict=True):
            dest[k]["GATv2_FULL"] = np.asarray(z)
    ka,y = p.base.report.truth("root","rcaeval",row["fit"])
    kb,truth = p.base.report.truth("root","rcaeval",row["val"])
    x,z,names = p.fusion.p1_data("root","rcaeval",train,val,ka,kb,"real")
    w = p.fusion.p1_fit("root",x,y)
    fit_logits, _ = p.calibration.oof_p1(reference,train,ka,y)
    t = p.calibration.temperature("root",fit_logits,y)
    fit_cases, *_ = p.calibration.units("root",ka,fit_logits,y,t)
    cutoff = p.calibration.threshold(fit_cases.values())
    out = [s@w for s in z]
    val_cases, *_ = p.calibration.units("root",kb,out,truth,t)
    cfg = dict(weight=w.tolist(),sources=names,temperature=t,threshold=cutoff,
               selective=p.calibration.coverage(val_cases,cutoff))
    return cfg, out, truth


def p1_comparison(rows):
    ranked = {branch:mean(r["results"][branch]["metrics"]["primary"] for r in rows
                          if r["axis"]=="fault_type") for branch in ("A1","A2")}
    branch = "A2" if ranked["A2"]>ranked["A1"] else "A1"
    result = []
    for row in rows:
        path = p.fusion.OUT / Path(row["source"]).name.replace("BASE-","FUSION-",1)
        original = p.base.report.payload(path)
        if original["keys"] != row["keys"]:
            raise ValueError("Misaligned P1 baseline")
        cfg,z,y = p1(row,branch)
        metrics = {name:dict(metrics=p.metric("root",row["keys"],pred,y)) for name,pred in
                   (("new",z),("old",original["logits"]["P1/real"]))}
        metrics["new"]["logits"] = p.gat.freeze_value(z)
        result.append(dict(axis=row["axis"],outer=row["outer"],seed=row["seed"],keys=row["keys"],
                           source=row["source"],config=cfg,results=metrics))
    return dict(branch=branch,selection_scores=ranked,folds=result,paired={
        axis:paired([r for r in result if r["axis"]==axis],"primary","new","old")
        for axis in ("fault_type","system")})


def main():
    p.lock()
    rows=[p.read(x) for x in sorted(p.OUT.glob("P-rcaeval-*.json.gz"))]
    if len(rows)!=126:
        raise SystemExit(f"Not ready for reporting: {len(rows)}/126 jobs")
    data=p.gat.rw.temporal_data()
    p.gat.datasets_init(data,[],{})
    summary={}
    for task in p.TASKS:
        task_metrics={"root":("primary","hit3","mrr"),"fault":("primary","both_correct"),
                      "impact":("ap_pair",)}[task]
        for axis in ("system","fault_type"):
            current=[r for r in rows if r["task"]==task and r["axis"]==axis]
            out=dict(metrics={},costs={})
            for k in task_metrics:
                out["metrics"][k]={}
                for branch in p.BRANCHES:
                    values=[r["results"][branch]["metrics"][k] for r in current]
                    by_seed=[mean([r["results"][branch]["metrics"][k] for r in current
                                  if r["seed"]==s and r["results"][branch]["metrics"][k] is not None])
                             for s in (1305,1306,1307)]
                    out["metrics"][k][branch]=dict(mean=mean(v for v in values if v is not None),
                        sd=stdev(by_seed),delta=paired(current,k,branch,"A0"))
                out["metrics"][k]["A2−A3"]=paired(current,k,"A2","A3")
            for branch in p.BRANCHES:
                c=[r["results"][branch]["cost"] for r in current]
                out["costs"][branch]=dict(cpu_seconds=sum(q["cpu_seconds"] for q in c),
                    inference_ms=mean(q["inference_ms_per_window"] for q in c),
                    parameters=[min(q["parameters"] for q in c),max(q["parameters"] for q in c)])
            summary[f"{task}/{axis}"]=out
    root=[r for r in rows if r["task"]=="root"]
    comparison=p1_comparison(root)
    limits=lambda branch:[summary[f"root/{axis}"]["metrics"]["primary"][branch]["delta"][1]
                          for axis in ("fault_type","system")]
    passes={name:min(limits(name))>0 for name in ("A1","A2")}
    order=passes["A2"] and any(summary[f"root/{a}"]["metrics"]["primary"]["A2−A3"][1]>0
                              for a in ("fault_type","system"))
    p.write(p.OUT/"RESULTS.json.gz",dict(summary=summary,p1=comparison,passes=passes,order_effect=order))


if __name__=="__main__":
    main()
