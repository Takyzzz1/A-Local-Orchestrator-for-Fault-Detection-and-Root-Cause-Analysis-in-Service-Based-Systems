"""Evaluate GNN-P from measured sandbox labels using family-held folds."""
import argparse
from collections import defaultdict, deque
import hashlib
import json
import math
import shutil
from datetime import datetime,timedelta,timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit,logit
from scipy.stats import kendalltau
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

OUT=Path("runs/propagation-v1")
SEEDS=(1305,1306,1307,1308,1309)
BASELINES=("P0","P1","P2","P3","P4")
LEARNED=("L1","L2","L2_shuffle","L2_no_edge","L2_distance")

def guard():
    zone=timezone(timedelta(hours=7))
    if datetime.now(zone)>=datetime(2026,12,4,21,tzinfo=zone):
        raise RuntimeError("FREEZE_STOP")
    if shutil.disk_usage(Path.cwd()).free<3_000_000_000:
        raise RuntimeError("DISK_STOP")

def write(name,result):
    with (OUT/name).open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)

def graphs(case, mode):
    nodes=case["nodes"]
    ids={n:i for i,n in enumerate(nodes)}
    edge=np.asarray([(ids[u],ids[v]) for u,v in case["edges"] if u!=v],dtype=np.int64).reshape(-1,2)
    initial=edge.copy()
    root=ids[case["root"]]
    adj=[[] for _ in nodes]
    inbound=np.zeros(len(nodes))
    for u,v in edge:
        adj[u].append(v)
        inbound[v]+=1
    depth=np.full(len(nodes),len(nodes)+1,dtype=float)
    depth[root]=0
    waiting=deque([root])
    while waiting:
        u=waiting.popleft()
        for v in adj[u]:
            if depth[v]>depth[u]+1:
                depth[v]=depth[u]+1
                waiting.append(v)
    proximity=np.zeros(len(nodes))
    proximity[depth<=len(nodes)]=np.exp(-.7*depth[depth<=len(nodes)])
    ppr=np.zeros(len(nodes));ppr[root]=1
    for _ in range(30):
        z=np.zeros(len(nodes));z[root]=.2
        for index,neighbors in enumerate(adj):
            z[neighbors or [root]]+=.8*ppr[index]/max(1,len(neighbors))
        ppr=z
    hop=np.where(depth<=len(nodes),1/(1+depth),0)
    features=[]
    seek=[]
    target=[]
    for i,u in enumerate(nodes):
        stats=case["base_features"].get(u)
        if u!=case["root"] and u in case["measurements"]:
            seek.append(i)
            at=case["measurements"][u]["3"]
            target.append(-1 if at is None else at)
        features.append([int(i==root),hop[i],np.log1p(inbound[i]),np.log1p(len(adj[i])),*(stats or (0,0)),int(stats is not None)])
    if mode=="L2_no_edge":
        edge=np.zeros((0,2),np.int64)
    if mode=="L2_shuffle":
        rng=np.random.default_rng(int(case["id"][:8],16))
        existing=set(map(tuple,edge))
        for _ in range(len(edge)*12):
            if len(edge)<2:break
            j,k=rng.choice(len(edge),2,replace=False)
            a,b=edge[j];c,d=edge[k]
            if len({int(a),int(b),int(c),int(d)})<4 or (a,d) in existing or (c,b) in existing:
                continue
            existing.remove((a,b));existing.remove((c,d))
            existing.update(((a,d),(c,b)))
            edge[j]=(a,d);edge[k]=(c,b)
    if mode=="L2_distance":
        edge=np.zeros((0,2),np.int64)
        features=np.asarray(features)[:,1:2]
    return dict(x=np.asarray(features,np.float32),edges=edge,select=np.asarray(seek,int),onset=np.asarray(target,int),
                degree=inbound+np.array([len(v) for v in adj]),hops=depth,changed=not np.array_equal(initial,edge),
                P0=proximity,P1=ppr,P2=hop)

def pack(all_graphs,ix,scaler):
    cur=0;fs=[];edges=[];sel=[];on=[]
    for i in ix:
        g=all_graphs[i]
        fs.append(g["x"])
        edges.append(g["edges"]+cur)
        sel.extend(g["select"]+cur)
        on.extend(g["onset"])
        cur+=len(g["x"])
    return (torch.tensor(scaler.transform(np.vstack(fs)),dtype=torch.float32),
            torch.tensor(np.concatenate(edges).T,dtype=torch.long),torch.tensor(sel),
            torch.tensor(on))

class SpreadNet(nn.Module):
    def __init__(self,features,width,drop):
        super().__init__()
        self.inp=nn.Linear(features,width)
        self.layers=nn.ModuleList(nn.Linear(2*width,width) for _ in range(2))
        self.drop=nn.Dropout(drop)
        self.head=nn.Linear(width,3)
    def forward(self,x,e):
        s,t=e
        h=self.inp(x).gelu() if hasattr(x,"gelu") else nn.functional.gelu(self.inp(x))
        d=torch.bincount(t,minlength=len(h)).clamp_min(1)[:,None]
        for layer in self.layers:
            near=torch.zeros_like(h).index_add_(0,t,h[s])/d
            h=self.drop(nn.functional.gelu(layer(torch.cat((h,near),dim=-1))))+h
        return self.head(h)

def fit_predict(g,a,b,cfg,epochs,seed,mode):
    scaler=StandardScaler().fit(np.vstack([g[i]["x"] for i in a]))
    x,e,sel,on=pack(g,a,scaler)
    vx,ve,vs,vo=pack(g,b,scaler)
    positive=on>=0
    if mode=="L1":
        fit=LogisticRegression(C=cfg["C"],class_weight=cfg["class_weight"],max_iter=epochs,random_state=seed)
        fit.fit(x[sel].numpy(),positive.numpy())
        return fit.decision_function(vx[vs].numpy()),-vx[vs,1].numpy()
    torch.manual_seed(seed)
    net=SpreadNet(x.shape[1],cfg["width"],cfg["drop"])
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["lr"],weight_decay=cfg["decay"])
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        z=net(x,e)[sel]
        weight=(~positive).sum()/positive.sum().clamp_min(1)
        loss=nn.functional.binary_cross_entropy_with_logits(z[:,0],positive.float(),pos_weight=weight)
        if positive.any():
            loss+=.25*nn.functional.cross_entropy(z[positive,1:],on[positive])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1)
        opt.step()
    net.eval()
    with torch.inference_mode():
        z=net(vx,ve)[vs]
        return z[:,0].numpy(),z[:,1:].softmax(1)[:,1].numpy()

def holdout(cases):
    fam=np.array([c["family"] for c in cases])
    key=np.array([c["key"] for c in cases])
    for f in sorted(set(fam)):
        b=np.flatnonzero(fam==f)
        a=np.flatnonzero((fam!=f)&~np.isin(key,key[b]))
        assert not set(key[a])&set(key[b])
        yield f,a,b

def inner(cases,a,seed):
    group=np.array([c["family"] for c in cases])
    key=np.array([c["key"] for c in cases])
    for t,v in GroupKFold(3,shuffle=True,random_state=seed).split(a,groups=group[a]):
        train=a[t][~np.isin(key[a[t]],key[a[v]])]
        yield train,a[v]

def label(g,ids):
    return np.concatenate([g[i]["onset"]>=0 for i in ids])

def target_threshold(y,p):
    choices=np.quantile(p,np.linspace(.1,.95,18))
    def f1(t):
        chosen=p>=t
        return 2*(chosen&y).sum()/max(1,chosen.sum()+y.sum())
    return float(max(choices,key=f1))

def calibrated(z,cal,y):
    def nll(t):
        a=cal/np.exp(t)
        return float(np.mean(np.logaddexp(0,a)-y*a))
    t=float(np.exp(minimize_scalar(nll,bounds=(-2.3,2.3),method="bounded").x))
    return expit(z/t),t

def sample_baseline(g,mode,ids,prior):
    preds=[]; ranks=[]
    for i in ids:
        d=g[i]
        select=d["select"]
        if mode=="P3":
            # No resolver-backed node kind is retained here. Global prevalence is documented fallback.
            s=np.full(len(select),prior)
        elif mode=="P4":
            rng=np.random.default_rng(417+i)
            s=d["P0"][select].copy()
            for degree in np.unique(d["degree"][select]):
                loc=np.flatnonzero(d["degree"][select]==degree)
                s[loc]=rng.permutation(s[loc])
        else:
            s=d[mode][select]
        preds.extend(s)
        ranks.extend(d["hops"][select] if mode in ("P0","P1","P2") else -s)
    return np.asarray(preds),np.asarray(ranks)

def metrics(parts):
    if not parts:
        return {}
    y=np.concatenate([p["y"] for p in parts]).astype(bool)
    probs=np.concatenate([p["scores"] for p in parts])
    picked=np.concatenate([p["accepted"] for p in parts]).astype(bool)
    positives=int(y.sum())
    tp=int((y&picked).sum())
    ap=float(average_precision_score(y,probs)) if positives else 0.
    p10=[]; ratios=[]; overlaps=[]; taus=[]; comparable=0; correct=0
    for part in parts:
        v=np.asarray(part["y"],bool)
        onset=np.asarray(part["onset"],float)
        rank=np.asarray(part["rank"],float)
        predicted=np.asarray(part["accepted"],bool)
        s=np.asarray(part["scores"])
        p10.append(float(v[np.argsort(-s,kind="stable")[:3]].sum()/v.sum()) if v.any() else None)
        if v.any():
            ratios.append(float(predicted.sum()/v.sum()))
        overlaps.append(int(predicted.sum()-v.sum()))
        ix=np.flatnonzero(v)
        if len(set(onset[ix]))>1 and len(set(rank[ix]))>1:
            tau=kendalltau(onset[ix],rank[ix]).statistic
            if np.isfinite(tau):taus.append(float(tau))
        for i in range(len(ix)):
            for j in range(i):
                a,b=ix[i],ix[j]
                if onset[a]!=onset[b]:
                    comparable+=1
                    correct+=int((onset[a]-onset[b])*(rank[a]-rank[b])>0)
    calibration=[]
    ece=0.
    for i in range(10):
        mask=(probs>=i/10)&(probs<((i+1)/10 if i<9 else 1.01))
        if mask.any():
            confidence=float(probs[mask].mean());rate=float(y[mask].mean())
            ece+=abs(confidence-rate)*mask.mean()
            calibration.append(dict(n=int(mask.sum()),score=confidence,observed=rate))
    selectivity=[]
    order=np.argsort(-np.maximum(probs,1-probs),kind="stable")
    for x in (.25,.5,.75,1):
        k=max(1,int(len(order)*x));ix=order[:k]
        selectivity.append(dict(coverage=k/len(order),risk=float(((probs[ix]>=.5)!=y[ix]).mean())))
    mean=lambda xs:float(np.mean(xs)) if xs else None
    return dict(n_nodes=len(y),n_incidents=len(parts),ap=ap,prevalence=positives/len(y),
                f1=2*tp/max(1,int(picked.sum())+positives),precision=tp/max(1,int(picked.sum())),
                recall=tp/max(1,positives),recall_top3=mean([x for x in p10 if x is not None]),
                impact_size_ratio=mean(ratios),mean_size_error=mean(overlaps),kendall_tau=mean(taus),
                ordered_pairs=comparable,onset_pair_accuracy=correct/comparable if comparable else None,
                ece=float(ece),reliability=calibration,risk_coverage=selectivity)

def split_parts(cases,g,b,s,r,threshold):
    parts=[];offset=0
    for i in b:
        n=len(g[i]["onset"])
        on=g[i]["onset"]
        scores=s[offset:offset+n]
        parts.append(dict(id=cases[i]["id"],family=cases[i]["family"],scores=scores.tolist(),
                          rank=r[offset:offset+n].tolist(),onset=on.tolist(),y=(on>=0).tolist(),accepted=(scores>=threshold).tolist()))
        offset+=n
    assert offset==len(s)
    return parts

def one_baseline(cases,g,mode):
    output=[]
    for _,a,b in holdout(cases):
        prior=float(label(g,a).mean())
        train_scores,_=sample_baseline(g,mode,a,prior)
        s,r=sample_baseline(g,mode,b,prior)
        pick=target_threshold(label(g,a),train_scores)
        output.extend(split_parts(cases,g,b,s,r,pick))
    return output

def tune(cases,g,a,mode,seed):
    rng=np.random.default_rng(seed)
    cfgs=([dict(C=float(np.exp(rng.uniform(-4.,4.))),class_weight=("balanced" if k%2 else None)) for k in range(15)] if mode=="L1" else
          [dict(width=int(rng.choice([12,16,24,32])),drop=float(rng.uniform(.05,.25)),
                lr=float(np.exp(rng.uniform(-5.5,-3.8))),decay=float(np.exp(rng.uniform(-8.,-3.)))) for _ in range(15)])
    folds=list(inner(cases,a,seed))
    alive=list(range(len(cfgs)))
    log=[dict(config=c,rungs=[]) for c in cfgs]
    for epochs,next_n,nfold in zip((12,32,80) if mode=="L1" else (2,6,14),(5,2,1),(1,1,3),strict=True):
        for at in alive:
            scores=[]
            for f,h in folds[:nfold]:
                prob,_=fit_predict(g,f,h,cfgs[at],epochs,seed,mode)
                y=label(g,h)
                scores.append(float(average_precision_score(y,prob)) if y.any() else 0.)
            log[at]["rungs"].append(dict(epochs=epochs,scores=scores))
        alive=sorted(alive,key=lambda k:-np.mean(log[k]["rungs"][-1]["scores"]))[:next_n]
    return cfgs[alive[0]],folds,log

def one_learned(cases,g,mode):
    output=[];all_trials={}
    for n,(family,a,b) in enumerate(holdout(cases)):
        guard()
        cfg,folds,trace=tune(cases,g,a,mode,417+n)
        epochs=120 if mode=="L1" else 20
        logits=[]; onset=[]
        for seed in SEEDS:
            z,r=fit_predict(g,a,b,cfg,epochs,seed,mode)
            logits.append(z);onset.append(r)
        val=[fit_predict(g,f,h,cfg,epochs,SEEDS[0],mode)[0] for f,h in folds]
        cz=np.concatenate(val)
        cy=label(g,np.concatenate([h for _,h in folds]))
        score,T=calibrated(np.mean(logits,axis=0),cz,cy)
        threshold=target_threshold(cy,expit(cz/T))
        output.extend(split_parts(cases,g,b,score,np.mean(onset,axis=0),threshold))
        all_trials[family]=dict(config=cfg,trials=trace,temperature=T,threshold=threshold,seeds=SEEDS)
        print(mode,n+1,family,flush=True)
    write(f"{mode}-trials.json",all_trials)
    return output

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("baseline",*LEARNED))
    args=p.parse_args()
    guard()
    torch.set_num_threads(1)
    cases=[json.loads(l) for l in (OUT/"sandbox-labels.jsonl").open(encoding="utf-8")]
    if args.mode.startswith("L2") and (len(cases)<150 or len({x["family"] for x in cases})<8):
        raise RuntimeError("NOT ESTIMABLE: data gate")
    g=[graphs(c,args.mode) for c in cases]
    modes=BASELINES if args.mode=="baseline" else (args.mode,)
    for mode in modes:
        rows=one_baseline(cases,g,mode) if mode in BASELINES else one_learned(cases,g,mode)
        write(f"{mode}-predictions.json",rows)
        families=sorted({x["family"] for x in rows})
        write(f"{mode}-metrics.json",dict(scope="sandbox measured deterioration conditioned on a phase-proxy gold root",
           gold_root=metrics(rows),metrics_by_family={f:metrics([r for r in rows if r["family"]==f]) for f in families},
           predicted_root={"status":"NOT ESTIMABLE","reason":"No exact OOF root before graph cutoff"},
           p3_when_applicable="Global prevalence fallback because trusted cutoff kind missing" if mode=="P3" else None,
           graph_change_incidents=sum(x["changed"] for x in g)))
    with (OUT/"STATUS.md").open("a",encoding="utf-8") as f:
        f.write(f"\n- {args.mode}: metrics saved for {', '.join(modes)}.\n")
if __name__=="__main__":
    main()
