"""Evaluate requested follow-ups against v2 development partitions only."""
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest

from build_split_v2 import read_csv
from run_dec04_gnn0_resolver import cluster_draws
from run_dec04_gnn2_nested import rank_scores
from split_v2_sprint_common import ROOT,RUNS,SCOPE,finish,key,read,status,write


def ci(k,n):
    if not n:
        return None
    z=binomtest(int(k),int(n)).proportion_ci(method="exact")
    return [z.low,z.high]


def hybrid():
    out=RUNS/"v3-hybrid-oof-audit-v1"
    records=read_csv(RUNS/"split-v2-gnn0-v1/logits.csv")
    by={}
    for tag in ("train_oof","validation"):
        r=[r for r in records if r["split_v2"]==tag]
        y=np.array([e["class_label"] for e in r])
        resolved=np.array([e["resolver_class"] for e in r])
        model=np.array([e["model_prediction"] for e in r])
        confidence=np.array([max(json.loads(e["probability"])) for e in r])
        missing=resolved==""
        groups=np.array([e["key"] for e in r])
        by[tag]=(y,resolved,model,confidence,missing,groups)
    y,r,model,p,missing,groups=by["train_oof"]
    grid=np.r_[0,np.unique(p[missing]),np.nextafter(1.,2.)]
    # Pick the broadest fallback passing an a priori 50% lower confidence bound.
    options=[]
    for t in grid:
        selected=missing&(p>=t)
        n=int(selected.sum())
        if n<15:
            continue
        match=int((model[selected]==y[selected]).sum())
        if ci(match,n)[0]>=.50:
            options.append((n,float(t)))
    threshold=max(options)[1] if options else float(np.nextafter(1.,2.))
    report={"status":"RAN","scope":SCOPE,"seeds":[1305,1306,1307],"threshold":threshold,
        "selection":"Train OOF resolver-abstain rows only; choose maximal coverage with >=15 accepted rows and 95% Clopper-Pearson lower bound >=0.50. No candidate: abstain on fallback.",
        "confidence_note":"Clopper–Pearson on rows is exact under independent Bernoulli trials, which these rows are not. Also report exact CI on the distinct key-level all-correct outcome.",
        "partitions":{}}
    for tag,(y,r,m,p,missing,g) in by.items():
        def at(t):
            use=missing&(p>=t)
            selected=~missing|use
            pred=np.where(use,m,r)
            correct=(pred==y)&selected
            n=int(selected.sum())
            keys=sorted(set(g[selected]))
            successes=sum(bool(correct[selected&(g==j)].all()) for j in keys)
            return {"threshold":float(t),"n":len(y),"fallback_used":int(use.sum()),"coverage":float(selected.mean()),
                    "covered_accuracy":float(correct.sum()/n) if n else None,"total_accuracy_abstain_wrong":float(correct.mean()),
                    "covered_accuracy_cp95_rows":ci(correct.sum(),n),"all_correct_cp95_keys":ci(successes,len(keys)),
                    "covered_keys":len(keys)}
        res=~missing
        yes=int((r[res]==y[res]).sum())
        draws=cluster_draws(g,600)
        report["partitions"][tag]={"selected":at(threshold),"forced_fallback":at(0.),
            "resolver":{"coverage":float(res.mean()),"conditional_accuracy":yes/int(res.sum()),
                        "conditional_cp95_rows":ci(yes,res.sum()),"resolved_rows":int(res.sum())},
            "model_only_on_unresolved":{"rows":int(missing.sum()),"accuracy":float((m[missing]==y[missing]).mean()),
               "key_ci95":np.quantile([(m[ix][missing[ix]]==y[ix][missing[ix]]).mean() for ix in draws if missing[ix].any()],[.025,.975]).tolist()},
            "curve":[at(t) for t in sorted(set([0.,.2,.25,.3,.35,.4,.5,.65,.8,.95,threshold]))]}
    out.mkdir()
    write(out/"report.json",report)
    finish(out)
    status(f"V3 #3 RAN · ngưỡng fallback Train OOF={threshold:.6g}, đường coverage–accuracy và CI exact.")


def candidates():
    from run_dec04_gnn2_nested import candidate_features
    from train_split_v2_gnn2 import build_candidates
    from split_v2_sprint_common import DATASET,load_split
    import torch
    base=len(read(DATASET/"report.json")["model_feature_columns"])
    checkpoint=torch.load(RUNS/"split-v2-gnn1-v1/telemetry_only.pt",weights_only=True)
    classes=read(RUNS/"split-v2-gnn0-v1/report.json")["classes"]
    train,val=(load_split(s) for s in ("train","validation"))
    packing=read(RUNS/"split-v2-gnn2-v1/fusion-cases.json")
    def one(records,part):
        d=build_candidates(records,classes,base)
        source={(r["group"],float(r["prediction_time"])):r for r in packing[part]}
        out=[]
        for i,case in d.items():
            row=records[i][0]
            c=source[row["group_id"],float(row["prediction_time"])]
            assert c["candidate_ids"]==case["candidate_ids"]
            cand=[case["candidate_classes"][uid] for uid in c["candidate_ids"]]
            x=np.asarray(c["x"])
            best=int(x[:,0].argmax())
            out.append((row["group_id"],cand,best,c))
        return out
    return one(train,"train_oof"),one(val,"validation")


def conditional_prior():
    out=RUNS/"v3-gnn2-conditional-prior-v1"
    train,val=candidates()
    def bucket(n):
        return n//4
    counts=Counter()
    by_symptom=defaultdict(Counter)
    by_count=defaultdict(Counter)
    exact=defaultdict(Counter)
    for _,labels,i,c in train:
        symptom=labels[i]
        n=bucket(len(labels))
        root=labels[c["root"]]
        counts[root]+=1
        by_symptom[symptom][root]+=1
        by_count[n][root]+=1
        exact[symptom,n][root]+=1
    matrix=[]
    for _,labels,i,c in val:
        sx,n=labels[i],bucket(len(labels))
        score=[]
        for label in labels:
            base=(counts[label]+1)/(sum(counts.values())+len(counts)+1)
            a,b=by_symptom[sx],by_count[n]
            middle=.5*((a[label]+8*base)/(sum(a.values())+8)+(b[label]+8*base)/(sum(b.values())+8))
            q=exact[sx,n]
            score.append((q[label]+8*middle)/(sum(q.values())+8))
        root=c["root"]
        matrix.append([rank_scores(np.asarray(x),root) for x in (score,c["p0_raw"],c["sequential_raw"])])
    values=np.asarray(matrix)
    groups=np.array([key(g) for g,*_ in val])
    drawn=np.array([values[ix].mean(0) for ix in cluster_draws(groups,1200)])
    modes=("conditional_prior","P0","Sequential")
    report={"scope":SCOPE,"status":"RAN","evaluation":"Validation v2 only; frozen model scores.",
        "prior":"Train-only counts of root class conditional on max GNN1 candidate score's source class and floor(candidate count/4). Additive backoff of strength 8; no Validation tuning.",
        "train_incidents":len(train),"validation_incidents":len(val),"validation_keys":len(set(groups)),
        "modes":{name:{"hit1_hit3_mrr":values[:,j].mean(0).tolist(),
                       "ci95":np.quantile(drawn[:,j,:],[.025,.975],axis=0).T.tolist(),
                       "paired_minus_conditional_ci95":np.quantile(drawn[:,j,:]-drawn[:,0,:],[.025,.975],axis=0).T.tolist()}
                 for j,name in enumerate(modes)}}
    out.mkdir()
    write(out/"report.json",report)
    finish(out)
    status("V3 #4 RAN · conditional prior theo lớp symptom proxy và số candidate; CI so sánh ghép cặp.")


def main():
    hybrid()
    conditional_prior()


if __name__=="__main__":
    main()
