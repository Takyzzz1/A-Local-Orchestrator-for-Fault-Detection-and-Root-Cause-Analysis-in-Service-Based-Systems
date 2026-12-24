"""P2 role evaluation, with blind prediction artifacts and optional abstention."""
import csv
import gzip
import json
import subprocess
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

import gnn0_rcaeval_ladder as ladder
import gnn_app_models as app
import pretrain_rcaeval_gnn_app as pretrain
import replay_rcaeval_blind_dev as blind
from prepare_rcaeval_phase1 import canonical,opaque
from prepare_rcaeval_temporal import column_medians

OUT=pretrain.OUT/"gnn0"
SYSTEMS=("OB","SS","TT")
CONDITIONS=("real","edge_free","shuffled")
KINDS=("scratch","transfer")
GAUGES={"cpu","mem","load","latency","container-memory-rss","container-memory-working-set-bytes",
        "container-memory-cache","container-memory-usage-bytes","container-spec-cpu-quota"}


def write_json(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2)


def cat(path):
    return {(r["system"],r["canonical"]):(r["L1"],r["L2"]) for r in blind.rows(path)}


def feature_rows(seal,key):
    timing=list(blind.rows(blind.SOURCE/"TIMING_METADATA.csv"))
    audit=blind.BASE/"gnn0-clean-dev"
    roster=defaultdict(lambda:("unknown","unknown"))
    aliases={(r["system"],r["raw"]):r["canonical"] for r in blind.rows(audit/"IDENTITY_AUDIT.csv")}
    base={}
    for s in SYSTEMS:
        ids,x,edges,_=ladder.features.build_features(blind.SOURCE,seal,blind.BASE,s,SYSTEMS,
                                                    timing,roster,aliases,key)
        base[s]=(ids,x[:,ladder.STRICT],edges)
    observations=blind.observation_index(key,{r["case"] for r in timing})
    amounts=defaultdict(list)
    for obs in observations.values():
        f=pq.ParquetFile(obs.metrics)
        nodes={}
        for name in f.schema_arrow.names:
            if name.startswith("time__"):break
            raw,sep,metric=name.partition("_")
            candidate=aliases.get((obs.system,canonical(obs.system,raw)))
            if sep and candidate in base[obs.system][0] and metric in GAUGES:
                nodes[name]=candidate
        if not nodes:continue
        table=f.read(columns=["time",*nodes])
        t=table["time"].to_numpy()-obs.injection
        x=np.column_stack([table[c].to_numpy().astype(float) for c in nodes])
        anchor=x[(t>=-180)&(t<-60)]
        center=column_medians(anchor)
        mad=np.maximum(np.maximum(1.4826*column_medians(np.abs(anchor-center)),.01*np.abs(center)),1e-9)
        z=np.asarray([np.abs(column_medians(x[(t>=n)&(t<n+15)])-center)/mad for n in (-60,-45,-30,-15)])
        by=defaultdict(list)
        for i,node in enumerate(nodes.values()):by[node].append(z[:,i])
        for node,values in by.items():
            a=np.asarray(values).T
            if np.isfinite(a).any():
                hits=np.flatnonzero((a>=3).any(axis=1))
                amounts[obs.system,node].append(int(hits[0])/3 if len(hits) else None)
    count={s:sum(obs.system==s for obs in observations.values()) for s in SYSTEMS}
    role={}
    for s,(ids,x,edges) in base.items():
        stats=[]
        for name in ids:
            all_=amounts[s,name]
            yes=[v for v in all_ if v is not None]
            stats.append((len(all_)/count[s],len(yes)/len(all_) if all_ else 0,np.mean(yes) if yes else 0))
        role[s]=app.Features("role-"+s,np.column_stack((np.nan_to_num(x,nan=0),stats)),edges)
    return base,role


def reproduction(base,labels):
    reference={(r["validation"],int(r["seed"])):float(r["macro_f1_L1"])
               for r in blind.rows(blind.BASE/"gnn0-teacher-dev/LADDER.csv") if
               r["stage"]=="P2-STRICT" and r["method"]=="GATv2" and r["condition"]=="graph" and r["depth"]=="3"}
    rows=[]
    for held in SYSTEMS:
        others=[s for s in SYSTEMS if s!=held]
        def frame(s, known):
            names,x,edges=base[s]
            y=[labels[s,n] for n in names] if known else [("unknown","unknown")]*len(names)
            return names,x,edges,y
        size=base[others[0]][1].shape[1]
        train=ladder.combined([frame(s,True) for s in others],range(size))
        test=frame(held,False)
        names=base[held][0]
        for seed in app.SEEDS:
            p=ladder.old.fit(train,test,3,seed,"flat","graph",OUT)
            measured=ladder.old.scores([(n,labels[held,n][0],a[0]) for n,a in zip(names,p)],seed,0)["macro_f1"]
            rows.append(dict(system=held,seed=seed,expected=reference[held,seed],actual=measured))
    write_json(OUT/"REPRODUCTION.json",rows)
    if any(abs(r["expected"]-r["actual"])>1e-6 for r in rows):
        raise RuntimeError("Historical GATv2 P2 did not reproduce")


def inner_encoder(s,seed):
    options=[(c,t) for c,r in pretrain.DATA.items() if r["system"]==s for t in r["windows"]]
    rng=np.random.default_rng(seed)
    chosen=[options[i] for i in rng.choice(len(options),min(len(options),512),replace=False)]
    torch.manual_seed(seed)
    e,d=pretrain.Encoder(),nn.Linear(16,7)
    optimizer=torch.optim.AdamW([*e.parameters(),*d.parameters()],lr=.001,weight_decay=.001)
    for x,edges,y,m,_ in pretrain.batches(chosen,"real",seed):
        optimizer.zero_grad(set_to_none=True)
        (d(e(x,edges))[m]-y[m]).square().mean().backward()
        optimizer.step()
    return e.state_dict()


def main():
    p=pretrain.OUT/"PREREG_GNN0.md"
    assert subprocess.check_output(["git","show",f"HEAD:{p.as_posix()}"])==p.read_bytes()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    seal=blind.phase.pilot.common.manifest(blind.SOURCE)
    key=blind.phase.pilot.common.verified(blind.SOURCE,seal,"scorer-key").read_bytes()
    base,x=feature_rows(seal,key)
    labels=cat(blind.BASE/"gnn0-clean-dev/CLEAN_IDENTITIES.csv")
    assert set(labels)=={(s,n) for s,(ids,_,_) in base.items() for n in ids}
    reproduction(base,labels)
    coarse={r["L2"]:r["L2_COARSE"] for r in blind.rows(blind.BASE/"gnn0-teacher-dev/L2_COARSE_MAP.csv")}
    classes=sorted(set(coarse.values()))
    assert len(classes)==14
    parent={coarse[b]:a for a,b in labels.values()}
    y={s:np.array([classes.index(coarse[labels[s,n][1]]) for n in base[s][0]]) for s in SYSTEMS}
    rule={(r["system"],r["service"]):r["tier"] for r in
          blind.rows(blind.BASE/"name-rule-v2-dev/PREDICTIONS.csv")
          if r["cohort"]=="RCAEval dev" and r["model"]=="v2-rule"}
    assert set(rule)==set(labels)
    p=pretrain.OUT/"PRETRAIN_INPUTS.jsonl.gz"
    if blind.digest(p)!=p.with_suffix(".sha256").read_text().strip():
        raise ValueError("Pretraining feature archive changed")
    pretrain.DATA={}
    with gzip.open(p,"rt",encoding="utf-8") as f:
        for r in map(json.loads,f):
            pretrain.DATA[r["case"]]=dict(system=r["system"],edges=r["edges"],
                 windows={int(k):np.asarray(v,dtype=np.float32) for k,v in r["windows"].items()})

    def labelvec(indices):
        return [parent[classes[int(i)]] for i in indices]

    def l1(s,pred):
        actual=labelvec(y[s])
        return f1_score(actual,labelvec(pred),labels=sorted(set(actual)),average="macro",zero_division=0)

    def suggest(s,prob,threshold):
        selected=[i for i,n in enumerate(base[s][0]) if rule[s,n] in ("T4","unknown")]
        accepted=[i for i in selected if prob[i].max()>=threshold]
        good=sum(labelvec([prob[i].argmax()])[0]==labelvec([y[s][i]])[0] for i in accepted)
        return len(selected),len(accepted),good

    journal=OUT/"PREDICTIONS.jsonl"
    choices={}
    with journal.open("x",encoding="utf-8") as stream:
        for held in SYSTEMS:
            fit=[s for s in SYSTEMS if s!=held]
            tune=[]
            for mode in KINDS:
                for seed in app.SEEDS:
                    inner={}
                    for tr,va in (fit,fit[::-1]):
                        model=app.fit("role",[x[tr]],[y[tr]],"real",seed,35,classes=len(classes),
                                      encoder=inner_encoder(tr,seed) if mode=="transfer" else None)
                        inner[va]=app.predict(model,[x[va]])[0]
                    tune.append((mode,seed,np.mean([l1(s,p.argmax(axis=1)) for s,p in inner.items()]),inner))
            mode,seed,score,inner=max(tune,key=lambda r:r[2])
            valid=[]
            for threshold in (.50,.65,.80):
                a=np.sum([suggest(s,p,threshold) for s,p in inner.items()],axis=0)
                if a[1]>=2 and a[2]/a[1]>=.80:valid.append((int(a[1]),threshold))
            threshold=max(valid)[1] if valid else 1.1
            choices[held]=dict(mode=mode,seed=seed,inner_macro_L1=float(score),threshold=threshold)
            weights=torch.load(pretrain.OUT/"pretrain"/f"p2-{held}.pt",map_location="cpu",weights_only=True)["state"]
            for kind in KINDS:
                for seed_ in app.SEEDS:
                    for condition in CONDITIONS:
                        model=app.fit("role",[x[s] for s in fit],[y[s] for s in fit],condition,seed_,35,
                                      classes=len(classes),encoder=weights if kind=="transfer" else None)
                        pred=app.predict(model,[x[held]],condition,seed_)[0]
                        print(json.dumps(dict(system=held,kind=kind,condition=condition,seed=seed_,
                                              services=base[held][0],prob=pred.tolist())),file=stream)
                        if (kind,seed_,condition)==(mode,seed,"real"):
                            torch.save(dict(state=model.state_dict(),width=x[held].x.shape[1],classes=classes,
                                            parent=parent,**choices[held]),OUT/f"{held}.pt")
            train_x=np.vstack([x[s].x for s in fit])
            train_y=np.concatenate([y[s] for s in fit])
            for seed_ in app.SEEDS:
                for name,est in (("RF",RandomForestClassifier(n_estimators=48,max_depth=5,n_jobs=1,random_state=seed_)),
                                 ("MLP",MLPClassifier(hidden_layer_sizes=(12,),max_iter=200,random_state=seed_))):
                    clf=make_pipeline(StandardScaler(),est).fit(train_x,train_y)
                    pred=np.zeros((len(x[held].x),len(classes)))
                    pred[:,clf.classes_]=clf.predict_proba(x[held].x)
                    print(json.dumps(dict(system=held,kind=name,condition="none",seed=seed_,
                                          services=base[held][0],prob=pred.tolist())),file=stream)
            print("GNN0",held,flush=True)
    write_json(OUT/"CHOICES.json",choices)
    checksum=blind.digest(journal)
    (OUT/"PREDICTIONS.sha256").write_text(checksum+"\n",encoding="ascii")
    rows=[]
    with journal.open(encoding="utf-8") as stream:
        for r in map(json.loads,stream):
            s,kind,condition,seed=(r[k] for k in ("system","kind","condition","seed"))
            assert r["services"]==base[s][0]
            prob=np.asarray(r["prob"])
            pred=prob.argmax(axis=1)
            expected=y[s]
            result=dict(system=s,kind=kind,condition=condition,seed=seed,macro_f1_l1=l1(s,pred),
                        macro_f1_l2_coarse=f1_score(expected,pred,labels=np.unique(expected),average="macro",zero_division=0))
            if (kind,seed,condition)==(choices[s]["mode"],choices[s]["seed"],"real"):
                count,assigned,good=suggest(s,prob,choices[s]["threshold"])
                result.update(suggestion_candidates=count,suggested=assigned,suggestions_correct=good)
            rows.append(result)
    with (OUT/"RESULTS.csv").open("x",encoding="utf-8",newline="") as f:
        keys=list(rows[0])+["suggestion_candidates","suggested","suggestions_correct"]
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(keys)))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
