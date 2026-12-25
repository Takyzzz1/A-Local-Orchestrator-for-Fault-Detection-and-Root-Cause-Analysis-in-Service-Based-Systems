"""Grouped GATv2 fault evaluation and placebo checks on locked development folds."""
import csv
import gzip
import hashlib
import hmac
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

import gnn_app_models as app
import gnn_app_telemetry as telemetry
import pretrain_rcaeval_gnn_app as pretrain
import replay_rcaeval_blind_dev as blind
from prepare_rcaeval_phase1 import canonical,opaque

OUT=pretrain.OUT/"gnn1"
DATA={}
GROUPS={}
SLOTS={}


def initialize(data,groups,slots):
    global DATA,GROUPS,SLOTS
    DATA,GROUPS,SLOTS=data,groups,slots
    torch.set_num_threads(1)
    p=pretrain.OUT/"PRETRAIN_INPUTS.jsonl.gz"
    if blind.digest(p)!=p.with_suffix(".sha256").read_text().strip():
        raise ValueError("Pretraining input cache changed")
    with gzip.open(p,"rt",encoding="utf-8") as f:
        pretrain.DATA={r["case"]:dict(edges=r["edges"],system=r["system"],
                   windows={int(k):np.asarray(v,dtype=np.float32) for k,v in r["windows"].items()})
                       for r in map(json.loads,f)}


def inner_encoder(ids,seed):
    options=[(c,t) for c in ids for t in pretrain.DATA[c]["windows"]]
    rng=np.random.default_rng(seed)
    chosen=[options[i] for i in rng.choice(len(options),min(len(options),512),replace=False)]
    torch.manual_seed(seed)
    enc,decoder=pretrain.Encoder(),nn.Linear(16,7)
    opt=torch.optim.AdamW([*enc.parameters(),*decoder.parameters()],lr=.001,weight_decay=.001)
    for x,e,y,m,_ in pretrain.batches(chosen,"real",seed):
        opt.zero_grad(set_to_none=True)
        (decoder(enc(x,e))[m]-y[m]).square().mean().backward()
        opt.step()
    return enc.state_dict()


def grouped(ids):
    index={key:i for i,key in enumerate(sorted({GROUPS[c] for c in ids}))}
    for a,b in GroupKFold(n_splits=2).split(ids,groups=[index[GROUPS[c]] for c in ids]):
        yield [ids[i] for i in a],[ids[i] for i in b]


def view(data,ids,part):
    features=[]; keys=[]
    for c in ids:
        row=data[c]
        if any(x is None for x in row[part]):continue
        for slot,x in enumerate(row[part]):
            keys.append((c,slot))
            features.append(app.Features(c,x,row["edges"]))
    return features,keys


def truth(keys,placebo=False):
    return [slot if placebo else SLOTS[c][slot] for c,slot in keys]


def output_metrics(keys,scores,sys,placebo):
    chosen=[i for i,(c,_) in enumerate(keys) if sys=="all" or DATA[c]["system"]==sys]
    known=truth([keys[i] for i in chosen],placebo)
    pred=[scores[i] for i in chosen]
    if not known:return None,None,0
    y=np.asarray(known);p=np.asarray(pred)
    auc=roc_auc_score(y,p) if len(set(known))>1 else None
    far=float(np.mean(p>=.5)) if placebo else float(np.mean(p[y==0]>=.5))
    return auc,far,len(chosen)//2


def fold(job):
    name=f"{job['axis']}-{job['outer']}"
    prepare,val=job["fit"],job["val"]
    x,y=view(DATA,prepare,"fault")
    test,keys=view(DATA,val,"fault")
    placebo,keys_p=view(DATA,val,"placebo")
    if len(y)!=2*len(prepare) or len(keys)!=2*len(val):
        raise ValueError(f"Empty/incomplete real detection fold: {name}")
    nested=defaultdict(list)
    for tr,va in grouped(prepare):
        tr_x,tr_keys=view(DATA,tr,"fault")
        va_x,va_keys=view(DATA,va,"fault")
        for seed in app.SEEDS:
            enc=inner_encoder(tr,seed)
            for mode,w in (("scratch",None),("transfer",enc)):
                model=app.fit("fault",tr_x,truth(tr_keys),"real",seed,20,encoder=w)
                p=app.predict(model,va_x)
                nested[mode,seed].append(roc_auc_score(truth(va_keys),p))
    selected=max(nested,key=lambda k:(np.mean(nested[k]),k[0]=="scratch",-k[1]))
    encoder=torch.load(pretrain.OUT/"pretrain"/f"{name}.pt",map_location="cpu",weights_only=True)["state"]
    predictions=[]
    def record(kind,condition,seed,p,q):
        predictions.append(dict(kind=kind,condition=condition,seed=seed,real=list(zip(keys,p)),placebo=list(zip(keys_p,q))))
    for mode,w in (("scratch",None),("transfer",encoder)):
        for seed in app.SEEDS:
            for condition in ("real","edge_free","shuffled"):
                model=app.fit("fault",x,truth(y),condition,seed,20,encoder=w)
                p=app.predict(model,test,condition,seed)
                q=app.predict(model,placebo,condition,seed)
                record(mode,condition,seed,p,q)
                if selected==(mode,seed) and condition=="real":
                    torch.save(dict(state=model.state_dict(),width=x[0].x.shape[1],mode=mode,seed=seed,
                                    inner_auc=float(np.mean(nested[selected]))),OUT/f"{name}.pt")
    def pool(frames):
        return np.asarray([np.r_[r.x.mean(axis=0),r.x.max(axis=0)] for r in frames])
    for seed in app.SEEDS:
        for mode,clf in (("RF",blind.phase.model().set_params(random_state=seed)),
                         ("MLP",make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(12,),max_iter=200,random_state=seed)))):
            clf.fit(pool(x),truth(y))
            record(mode,"none",seed,clf.predict_proba(pool(test))[:,1].tolist(),
                   clf.predict_proba(pool(placebo))[:,1].tolist() if placebo else [])
    path=OUT/f"{name}.pred.json"
    with path.open("x",encoding="utf-8") as stream:
        json.dump(predictions,stream)
    return name


def main():
    spec=pretrain.OUT/"PREREG_GNN1.md"
    assert subprocess.check_output(["git","show",f"HEAD:{spec.as_posix()}"])==spec.read_bytes()
    splits=blind.PHASE/"SPLITS.json"
    assert blind.digest(splits)==splits.with_suffix(".sha256").read_text().strip()
    folds=blind.read(splits)["folds"]
    OUT.mkdir(exist_ok=True)
    data=telemetry.cache()
    seal=blind.phase.pilot.common.manifest(blind.SOURCE)
    key=blind.phase.pilot.common.verified(blind.SOURCE,seal,"scorer-key").read_bytes()
    group={}
    for file in sorted(blind.BASE.glob("parquet-*/validation.json")):
        for r in blind.read(file)["cases"]:
            group[opaque(key,r["case_id"])]=(r["system"],r["fault_type"],canonical(r["system"],r["root_service"]))
    slots={c:(0,1) if hmac.digest(key,c.encode(),hashlib.sha256)[0]%2==0 else (1,0) for c in data}
    legacy=[]
    for f in folds:
        ids=f["fit"]; val=f["val"]
        x=np.vstack([data[c]["legacy_fault"] for c in ids])
        y=[t for c in ids for t in slots[c]]
        model=blind.phase.model().fit(x,y)
        p=model.predict_proba(np.vstack([data[c]["legacy_fault"] for c in val]))[:,1]
        legacy.append(float(roc_auc_score([t for c in val for t in slots[c]],p)))
    with (OUT/"REPRODUCTION.json").open("x",encoding="utf-8") as f:
        json.dump(dict(historical=.948,actual=float(np.mean(legacy)),fold_auc=legacy),f,indent=2)
    if abs(np.mean(legacy)-.948)>.001:
        raise ValueError(f"Historical GNN1 RF AUC mismatch: {np.mean(legacy)}")
    print(f"Legacy AUC {np.mean(legacy):.8f}",flush=True)
    with ProcessPoolExecutor(max_workers=3,initializer=initialize,initargs=(data,group,slots)) as pool:
        for future in as_completed([pool.submit(fold,f) for f in folds]):
            print(future.result(),flush=True)
    global DATA,SLOTS
    DATA,SLOTS=data,slots
    rows=[]
    hashes={}
    for f in folds:
        name=f"{f['axis']}-{f['outer']}"
        path=OUT/f"{name}.pred.json"
        hashes[path.name]=blind.digest(path)
    (OUT/"PREDICTIONS_SHA256.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")
    for f in folds:
        name=f"{f['axis']}-{f['outer']}"
        for pred in blind.read(OUT/f"{name}.pred.json"):
            for system in ("all","OB","SS","TT"):
                for scope in ("real","placebo"):
                    pairs=pred[scope]
                    auc,far,count=output_metrics([k for k,_ in pairs],[s for _,s in pairs],system,scope=="placebo")
                    rows.append(dict(axis=f["axis"],outer=f["outer"],system=system,window=scope,
                                     kind=pred["kind"],condition=pred["condition"],seed=pred["seed"],
                                     cases=count,auc=auc,far=far))
    with (OUT/"RESULTS.csv").open("x",encoding="utf-8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
