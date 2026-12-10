"""Shared nested, group-safe tuning and inference engine for the independent tasks."""
import copy
import json
import math
from collections import defaultdict

import numpy as np
import torch
from scipy.special import expit, softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from torch import nn

from independent_v1_data import SEEDS, disk_guard
from logrca.training.gnn0_frozen import Attention
from run_dec04_gnn0_resolver import cluster_draws
from run_dec04_gnn2_nested import rank_scores
from split_v2_sprint_common import family

OUTER = 3
REPEATS = (20261206,20261207,20261208)
INNER = 3
TRIALS = 5
SHORTLIST = 2
MAX_EPOCH = 20
PATIENCE = 15
BATCH = 192
SCREEN_EPOCHS = 7


class Head(nn.Module):
    def __init__(self,width,task,cfg,graph=True):
        super().__init__()
        self.task=task
        self.graph=graph
        self.drop_edge=cfg["edge"]
        hidden=cfg["hidden"]
        self.input=nn.Sequential(nn.Linear(width,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(cfg["dropout"]))
        if task=="gnn1":
            self.sequence=nn.GRU(hidden,hidden,num_layers=cfg["depth"],batch_first=True,
                                 dropout=cfg["dropout"] if cfg["depth"]>1 else 0)
        elif graph:
            self.layers=nn.ModuleList(Attention(hidden,cfg["heads"]) for _ in range(cfg["depth"]))
        else:
            self.layers=nn.Sequential(*[module for _ in range(cfg["depth"]) for module in
                                     (nn.Linear(hidden,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(cfg["dropout"]))])
        self.out=nn.Linear(hidden,26 if task=="gnn0" else 1)

    def forward(self,x,e,target,present):
        if self.task=="gnn1":
            h=self.input(x)
            h,_=self.sequence(h)
            return self.out(h[:,-1]).squeeze(-1)
        if self.graph:
            width=x.shape[1]
            flat=present.flatten()
            mapping=flat.to(torch.long).cumsum(0)-1
            h=self.input(x[present])
            e=mapping[e]
            if self.training and self.drop_edge and e.shape[1]:
                e=e[:,torch.rand(e.shape[1])>=self.drop_edge]
            for layer in self.layers:
                h=(layer(h,e)+h)*.70710678
            if self.task=="gnn2":
                out=x.new_full(present.shape,-1e6)
                out[present]=self.out(h).squeeze(-1)
                return out
            target=mapping[target+torch.arange(len(x))[:,None]*width]
            return self.out(h[target].mean(1))
        else:
            if self.task=="gnn0":
                nodes=x[torch.arange(len(x))[:,None],target]
                return self.out(self.layers(self.input(nodes)).mean(1))
            h=self.layers(self.input(x))
        if self.task=="gnn2":
            return self.out(h).squeeze(-1).masked_fill(~present,-1e6)
        select=h[torch.arange(len(h))[:,None],target]
        return self.out(select.mean(1))


class Packed:
    def __init__(self,records):
        self.rows=records
        self.y=np.asarray([r.label for r in records],dtype=np.int64)
        self.keys=np.asarray([r.keys for r in records])
        self.families=np.asarray([family(r.bundle) for r in records])
        self.size=np.asarray([len(r.x) for r in records])
        width=records[0].x.shape[1]
        n=max(self.size)
        self.x=np.zeros((len(records),n,width),dtype=np.float32)
        self.present=np.arange(n)[None,:]<self.size[:,None]
        self.edge=np.full((len(records),2,max(r.edges.shape[1] for r in records)),-1,dtype=np.int64)
        self.tar=np.zeros((len(records), max(len(r.target) for r in records)),dtype=np.int64)
        for i,r in enumerate(records):
            self.x[i,:len(r.x)]=r.x
            self.edge[i,:,:r.edges.shape[1]]=r.edges
            self.tar[i,:len(r.target)]=r.target

    def scaled(self,fit,task,scalar=None):
        if scalar is None:
            if task=="gnn2":
                mean=np.zeros(self.x.shape[-1]); scale=np.ones(self.x.shape[-1])
            else:
                rows=self.x[fit][self.present[fit]]
                mean=rows.mean(0); scale=rows.std(0).clip(.02)
        else:
            mean,scale=(np.asarray(v) for v in scalar)
        x=np.clip((self.x-mean)/scale,-20,20).astype(np.float32)
        x[~self.present]=0
        return torch.from_numpy(x),(mean.tolist(),scale.tolist())

    def batch(self,x,ix):
        raw=self.edge[ix]
        e=raw+np.arange(len(ix))[:,None,None]*self.x.shape[1]
        e=e.transpose(1,0,2).reshape(2,-1)[:,raw[:,0,:].ravel()>=0]
        return x[ix],torch.from_numpy(e),torch.from_numpy(self.tar[ix]),torch.from_numpy(self.present[ix])


def configs(seed):
    rng=np.random.default_rng(seed)
    return [{"lr":float(np.exp(rng.uniform(np.log(3e-4),np.log(3e-3)))),
             "decay":float(np.exp(rng.uniform(np.log(1e-4),np.log(.1)))),
             "dropout":float(rng.uniform(.1,.5)),"hidden":int(rng.choice([32,64,128])),
             "depth":int(rng.integers(1,4)),"heads":int(rng.choice([2,4])),
             "edge":float(rng.uniform(0,.3)),"smooth":float(rng.uniform(0,.1))}
            for _ in range(TRIALS)]


def loss(task,z,y,smooth):
    if task=="gnn1":
        return nn.functional.binary_cross_entropy_with_logits(z,y.float()*(1-smooth)+.5*smooth)
    if task=="gnn2":
        actual=z>-1e5
        lp=z.log_softmax(1)
        return (-(1-smooth)*lp.gather(1,y[:,None]).flatten()
                -smooth*(lp*actual).sum(1)/actual.sum(1)).mean()
    return nn.functional.cross_entropy(z,y,label_smoothing=smooth)


def raw(model,s,x,idx):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(*s.batch(x,idx[j:j+BATCH])) for j in range(0,len(idx),BATCH)]).numpy()


def metrics(task,s,p,idx):
    y=s.y[idx]
    if task=="gnn0":
        pred=p.argmax(1)
        return {"accuracy":float((pred==y).mean()),
                "macro_f1":float(f1_score(y,pred,labels=np.arange(26),average="macro",zero_division=0))}
    if task=="gnn1":
        return {"ap":float(average_precision_score(y,p)), "auc":float(roc_auc_score(y,p)) if len(set(y))>1 else None}
    m=np.mean([rank_scores(v[:s.size[i]],s.y[i]) for v,i in zip(p,idx,strict=True)],axis=0)
    return dict(zip(("hit_at_1","hit_at_3","mrr"),m.tolist()))


def primary(task,result):
    return result[{"gnn0":"macro_f1","gnn1":"ap","gnn2":"mrr"}[task]]


def fit(task,s,x,fit_ids,watch,cfg,seed,epochs=MAX_EPOCH,graph=True,labels=None):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    m=Head(s.x.shape[-1],task,cfg,graph)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg["lr"],weight_decay=cfg["decay"])
    y=torch.as_tensor(s.y if labels is None else labels)
    best=None
    best_key=float("inf")
    best_epoch=epochs
    curve=[]
    for epoch in range(1,epochs+1):
        m.train()
        order=rng.permutation(fit_ids)
        running=0.
        for start in range(0,len(order),BATCH):
            ix=order[start:start+BATCH]
            opt.zero_grad()
            z=m(*s.batch(x,ix))
            objective=loss(task,z,y[ix],cfg["smooth"])
            objective.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.0)
            opt.step()
            running+=objective.item()*len(ix)
        line={"epoch":epoch,"fit_loss":running/len(fit_ids)}
        if watch is not None:
            logits=raw(m,s,x,watch)
            nll=loss(task,torch.as_tensor(logits),y[watch],0.).item()
            score=primary(task,metrics(task,s,logits,watch))
            line.update(inner_nll=nll,inner_score=score)
            monitored=-score if task=="gnn1" else nll
            if monitored<best_key-1e-6:
                best_key,best_epoch=monitored,epoch
                best=copy.deepcopy(m.state_dict())
        curve.append(line)
        if watch is not None and epoch-best_epoch>=PATIENCE:
            break
    if best is not None:
        m.load_state_dict(best)
    return m.eval(),curve,best_epoch


def inner_folds(s,ids,seed):
    return [(ids[a],ids[b]) for a,b in GroupKFold(INNER,shuffle=True,random_state=seed)
            .split(ids,s.y[ids],s.keys[ids])]


def choose(task,s,ids,seed):
    candidates=configs(seed)
    inner=[(a,b,s.scaled(a,task)[0]) for a,b in inner_folds(s,ids,seed)]
    scores=[]
    for cfg in candidates:
        ss=[]
        for a,b,x in inner:
            model,curve,epoch=fit(task,s,x,a,b,cfg,SEEDS[0],epochs=SCREEN_EPOCHS)
            ss.append({"seed":SEEDS[0],"score":primary(task,metrics(task,s,raw(model,s,x,b),b)),
                       "epoch":epoch,"curve":curve})
        scores.append({"config":cfg,"initial":ss,"mean_first":float(np.mean([r["score"] for r in ss]))})
    shortlist=sorted(scores,key=lambda a:-a["mean_first"])[:SHORTLIST]
    for trial in shortlist:
        repeats=[]
        for seed2 in SEEDS:
            for a,b,x in inner:
                m,curve,epoch=fit(task,s,x,a,b,trial["config"],seed2)
                repeats.append({"seed":seed2,"score":primary(task,metrics(task,s,raw(m,s,x,b),b)),
                                "epoch":epoch,"curve":curve})
        fold_means=np.array([np.mean([v["score"] for v in repeats[i::INNER]]) for i in range(INNER)])
        trial.update(repeats=repeats,mean=float(fold_means.mean()),se=float(fold_means.std(ddof=1)/np.sqrt(INNER)))
    top=max(shortlist,key=lambda t:t["mean"])
    within=[t for t in shortlist if t["mean"]>=top["mean"]-top["se"]]
    selected=min(within,key=lambda t:(t["config"]["depth"],t["config"]["hidden"],t["config"]["heads"],-t["mean"]))
    return selected["config"],max(1,int(np.median([r["epoch"] for r in selected["repeats"]]))),scores,top["mean"]-top["se"]


def outer_folds(s):
    ids=np.arange(len(s.rows))
    keys,families=getattr(s,"reference",(s.keys,s.families))
    domain=np.arange(len(keys))
    folds={}
    for repeat,seed in enumerate(REPEATS,1):
        folds[f"key-repeat-{repeat}"] = [
            (ids[np.isin(s.keys,keys[a])],ids[np.isin(s.keys,keys[b])])
            for a,b in GroupKFold(OUTER,shuffle=True,random_state=seed).split(domain,groups=keys)
        ]
    family_folds=[]
    for group in sorted(set(s.families)):
        hold=ids[s.families==group]
        fit=ids[(s.families!=group)&~np.isin(s.keys,keys[families==group])]
        if len(set(s.keys[fit]))>=INNER and len(hold):
            family_folds.append((fit,hold))
    folds["leave-family-out"]=family_folds
    return folds


def rf(task,s,fit_ids,hold,seed):
    model=RandomForestClassifier(n_estimators=120,min_samples_leaf=3,random_state=seed,n_jobs=1)
    if task=="gnn2":
        x=np.concatenate([s.rows[i].baseline for i in fit_ids])
        labels=np.concatenate([np.arange(s.size[i])==s.y[i] for i in fit_ids])
        model.fit(x,labels)
        out=np.full((len(hold),s.x.shape[1]),-1e6)
        for j,i in enumerate(hold):
            out[j,:s.size[i]]=model.predict_proba(s.rows[i].baseline)[:,1]
        return out
    x=np.stack([r.baseline for r in s.rows])
    model.fit(x[fit_ids],s.y[fit_ids])
    pred=model.predict_proba(x[hold])
    if task=="gnn1":
        return pred[:,list(model.classes_).index(1)] if 1 in model.classes_ else np.zeros(len(hold))
    out=np.zeros((len(hold),26))
    out[:,model.classes_]=pred
    return out


def paired(task,s,p,b,idx):
    draws=cluster_draws(s.keys[idx],300)
    ma=metrics(task,s,p,idx)
    mb=metrics(task,s,b,idx)
    aa,bb=[],[]
    for a in draws:
        if task=="gnn1" and len(set(s.y[idx[a]]))<2:
            continue
        aa.append(list(metrics(task,s,p[a],idx[a]).values()))
        bb.append(list(metrics(task,s,b[a],idx[a]).values()))
    def ci(v):
        return dict(zip(ma,np.quantile(v,[.025,.975],axis=0).T.tolist())) if v else {}
    return {"model":ma,"rf":mb,"model_ci95":ci(aa),"rf_ci95":ci(bb),
            "paired_model_minus_rf_ci95":ci((np.array(aa)-np.array(bb)).tolist()) if aa else {}}


def index_record(r):
    return {"group":r.record["group_id"],"key":r.keys,"target":r.record["target_entity_id"],
            "cutoff":r.record["windows"][-1]["cutoff"],"prediction_time":r.record["prediction_time"],
            "bundle":r.bundle,"development_origin":r.original_split,"candidate_ids":r.candidate_ids}


def n_support(s,idx):
    rr=[s.rows[i] for i in idx]
    return {"rows":len(rr),"groups":len({r.record["group_id"] for r in rr}),"keys":len(set(s.keys[idx])),
            "bundles":len({r.bundle for r in rr}),"families":len(set(s.families[idx]))}
