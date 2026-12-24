"""Run the fixed-budget, development-only 26-class GNN0 comparisons."""
import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from torch import nn

import independent_v1_train as core
from run_independent_audit_experiments import combinations
from independent_v1_features import Example
from run_relation_type_v1 import crossfit, shuffled_neighbors

ROOT=Path("runs/gnn0-26-improve")
SEEDS=(1305,1306,1307,1308,1309)
FIXED=tuple(range(26))
EXPLORATORY_DEGREE_COLUMNS = {
    "B2x_in": (0,),
    "B2x_out": (1,),
    "B2x_neighbors": (2,),
    "B2x_joint_no_edges": (0, 1, 2),
    "B8_degree_control": (0, 1, 2),
}
SEQUENCE={
    "B1":("base","rf","lgb_base","mlp","B1","B1_shuffle","B1_lgb"),
    "B2":("B2","B2_shuffle"),
    "B3":("B3","B3_shuffle"),
    "B5":("B5_pna","B5_gin","B5_sage"),
    "B4":("B4","B4_shuffle"),
    "B6":("B6","B6_shuffle"),
    "B8":("B8",),
}

def guard():
    now=datetime.now(timezone(timedelta(hours=7)))
    free=shutil.disk_usage(Path.cwd()).free
    if now>=datetime(2026,12,4,21,tzinfo=now.tzinfo):
        raise RuntimeError(f"FREEZE_STOP {now.isoformat()}")
    if free<3_000_000_000:
        raise RuntimeError(f"DISK_STOP {free} bytes")

def save_json(path,obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False)

def load_data():
    with np.load(ROOT/"development.npz",allow_pickle=False) as a:
        return {k:a[k] for k in a.files}

def records(data,mode):
    rng=np.random.default_rng(20261204)
    result=[]
    raw_modes={"base","rf","lgb_base","mlp","B8_base"}
    for i,n in enumerate(data["size"]):
        base=data["x"][i,:n]
        x=base.copy()
        edge=data["edge"][i][:,data["edge"][i,0]>=0]
        frame=data["frames"][i,:n]
        if mode not in raw_modes:
            for w in np.unique(frame):
                now=frame==w
                prior=frame<=w
                for j in range(0,x.shape[1],2):
                    observed=base[:,j+1]>.5
                    fit=base[prior&observed,j]
                    current=np.flatnonzero(now&observed)
                    values=base[current,j]
                    if mode=="B1_shuffle":
                        values=rng.permutation(values)
                    x[now,j]=0
                    if len(fit):
                        x[current,j]=np.clip((values-fit.mean())/max(.05,float(fit.std())),-20,20)
        if mode not in raw_modes|{"B1","B1_shuffle","B1_lgb","B1x_no_edges"}:
            indeg=np.bincount(edge[1],minlength=n)
            outdeg=np.bincount(edge[0],minlength=n)
            pairs=[set() for _ in range(n)]
            for u,v in edge.T:
                if u!=v:
                    pairs[u].add(v)
                    pairs[v].add(u)
            degree=np.log1p(np.stack((indeg,outdeg,[len(s) for s in pairs]),axis=1)).astype(np.float32)
            if mode=="B2_shuffle" or mode in EXPLORATORY_DEGREE_COLUMNS:
                for w in np.unique(frame):
                    ids=np.flatnonzero(frame==w)
                    shuffled = rng.permutation(ids)
                    if mode == "B2_shuffle":
                        degree[ids] = degree[shuffled]
                    else:
                        columns = EXPLORATORY_DEGREE_COLUMNS[mode]
                        degree[np.ix_(ids, columns)] = degree[np.ix_(shuffled, columns)]
            x=np.column_stack((x,degree))
        if mode in {"B1x_no_edges", "B2x_joint_no_edges", "B2x_clean_no_edges"}:
            # Retain the three explicit degree features while removing neighbor messages.
            edge = edge[:, :0]
        target=data["target"][i]
        adjacent=[]
        for at in target:
            nodes=np.unique(np.r_[edge[0,edge[1]==at],edge[1,edge[0]==at]])
            adjacent.append(x[nodes].mean(0) if len(nodes) else np.zeros(x.shape[1],dtype=np.float32))
        baseline=np.r_[x[target].ravel(),np.ravel(adjacent)]
        result.append(Example(x,edge,target,int(data["y"][i]),str(data["keys"][i]),
                              str(data["families"][i]),"development",{},baseline))
    packed=core.Packed(result)
    # Families in the pack are already normalized by the development exporter.
    packed.families=data["families"]
    return packed

def inner_folds(pack,fit,protocol,seed):
    is_family=protocol=="leave-family-out"
    g=pack.families if is_family else pack.keys
    out=[]
    for a,b in GroupKFold(3,shuffle=True,random_state=seed).split(fit,groups=g[fit]):
        hold=fit[b]
        train=fit[a][~np.isin(pack.keys[fit[a]],pack.keys[hold])]
        assert len(train) and not set(pack.keys[train])&set(pack.keys[hold])
        if is_family: assert not set(g[train])&set(g[hold])
        out.append((train,hold))
    return out

class Aggregate(nn.Module):
    def __init__(self,kind,width):
        super().__init__()
        self.kind=kind
        self.map=nn.Linear(width*({"gin":1,"sage":2,"pna":10}[kind]),width)
        self.norm=nn.LayerNorm(width)
        if kind=="gin":
            self.eps=nn.Parameter(torch.zeros(()))

    def forward(self,h,e):
        u,v=e
        deg=torch.bincount(v,minlength=len(h)).to(h.dtype).unsqueeze(1)
        total=torch.zeros_like(h).index_add_(0,v,h[u])
        mean=total/deg.clamp_min(1)
        if self.kind=="gin":
            result=(1+self.eps)*h+total
        elif self.kind=="sage":
            result=torch.cat((h,mean),1)
        else:
            ix=v[:,None].expand(-1,h.shape[1])
            peak=torch.full_like(h,-1e6).scatter_reduce_(0,ix,h[u],reduce="amax",include_self=True)
            peak=torch.where(deg>0,peak,0)
            moment=torch.zeros_like(h).index_add_(0,v,h[u].square())/deg.clamp_min(1)
            std=(moment-mean.square()).clamp_min(1e-6).sqrt()
            std=torch.where(deg>0,std,0)
            logdeg=torch.log1p(deg).clamp_min(.1)
            # Use a fixed reference so held graphs never affect another graph's features.
            norm=.69314718
            stats=torch.cat((mean,peak,std),1)
            result=torch.cat((h,stats,stats*logdeg/norm,stats*norm/logdeg),1)
        return torch.nn.functional.gelu(self.norm(self.map(result)))

class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight):
        ctx.weight=weight
        return x.view_as(x)
    @staticmethod
    def backward(ctx,g):
        return -ctx.weight*g,None

def special_neural(pack,x,a,b,cfg,epochs,mode,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=core.Head(x.shape[-1],"gnn0",cfg,True)
    if mode.startswith("B5_"):
        model.layers=nn.ModuleList(Aggregate(mode.split("_")[1],cfg["hidden"]) for _ in range(cfg["depth"]))
    adversary=mode.startswith("B4")
    _,g=np.unique(pack.families,return_inverse=True)
    if mode.endswith("_shuffle"):
        g[a]=rng.permutation(g[a])
    target = pack.y.copy() if mode == "B8_label_control" else pack.y
    if mode == "B8_label_control":
        target[a] = np.random.default_rng(seed).permutation(target[a])
    y=torch.as_tensor(target)
    group=torch.as_tensor(g)
    group_totals=torch.bincount(group[a],minlength=max(g)+1).clamp_min(1).float()
    weights=torch.ones_like(group_totals)
    head=nn.Linear(cfg["hidden"],len(weights)) if adversary else None
    optimizer=torch.optim.AdamW([*model.parameters(),*(head.parameters() if head is not None else [])],
                                 lr=cfg["lr"],weight_decay=cfg["decay"])
    class_counts=torch.bincount(y[a],minlength=26).float().clamp_min(1)
    freq=class_counts/class_counts.sum()
    def domain_loss(latent,ix):
        return nn.functional.cross_entropy(head(Reverse.apply(latent,.15)),group[ix])
    for _ in range(epochs):
        model.train()
        order=rng.permutation(a)
        for j in range(0,len(a),core.BATCH):
            ix=order[j:j+core.BATCH]
            optimizer.zero_grad()
            if adversary:
                values,edges,target,present=pack.batch(x,ix)
                width=values.shape[1]
                positions=present.flatten().long().cumsum(0)-1
                h=model.input(values[present])
                edges=positions[edges]
                if cfg["edge"]:
                    edges=edges[:,torch.rand(edges.shape[1])>=cfg["edge"]]
                for layer in model.layers:
                    h=(layer(h,edges)+h)*.70710678
                latent=h[positions[target+torch.arange(len(ix))[:,None]*width]].mean(1)
                z=model.out(latent)
            else:
                z=model(*pack.batch(x,ix))
            if mode.startswith("B8"):
                adjusted=z+cfg["adjust"]*freq.log()
                values=nn.functional.cross_entropy(adjusted,y[ix],reduction="none",
                                                   label_smoothing=cfg["smooth"])
                w=freq[y[ix]].rsqrt()*group_totals[group[ix]].rsqrt()
                loss=(values*w).sum()/w.sum()
            else:
                per=nn.functional.cross_entropy(z,y[ix],reduction="none",label_smoothing=cfg["smooth"])
                if mode.startswith("B3"):
                    numerator=torch.zeros_like(weights).index_add_(0,group[ix],per)
                    denom=torch.bincount(group[ix],minlength=len(weights))
                    valid=denom>0
                    mean=numerator[valid]/denom[valid]
                    weights[valid]*=(.2*mean.detach()).exp()
                    weights/=weights.mean()
                    loss=(mean*weights[valid]).sum()/weights[valid].sum()
                else:
                    loss=per.mean()
                if adversary:
                    loss=loss+domain_loss(latent,ix)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
    return core.raw(model,pack,x,b)

def predict(pack,x,a,b,cfg,budget,mode,seed,matrix):
    if mode in {"rf","lgb_base","B1_lgb"}:
        if mode=="rf":
            model=RandomForestClassifier(n_estimators=budget,n_jobs=1,random_state=seed,**cfg)
        else:
            import sys
            sys.path.insert(0,str(ROOT/"vendor"))
            from lightgbm import LGBMClassifier
            model=LGBMClassifier(n_estimators=budget,n_jobs=1,random_state=seed,verbosity=-1,**cfg)
        model.fit(matrix[a],pack.y[a])
        result=np.full((len(b),26),-20.)
        result[:,model.classes_]=np.log(np.clip(model.predict_proba(matrix[b]),1e-9,1.))
        return result
    if mode.startswith(("B3","B4","B5","B8")):
        return special_neural(pack,x,a,b,cfg,budget,mode,seed)
    m,_,_=core.fit("gnn0",pack,x,a,None,cfg,seed,epochs=budget,graph=mode!="mlp")
    return core.raw(m,pack,x,b)

def configs(mode,seed):
    rng=np.random.default_rng(seed)
    if mode=="rf":
        return [dict(max_depth=int(rng.choice([4,8,12,20,32])),min_samples_leaf=int(rng.choice([1,2,3,5,8])),
                     max_features=float(rng.uniform(.25,1.))) for _ in range(30)]
    if mode in {"lgb_base","B1_lgb"}:
        return [dict(num_leaves=int(rng.choice([7,15,23,31])),min_child_samples=int(rng.choice([5,10,15,25])),
                     learning_rate=float(rng.uniform(.02,.2)),colsample_bytree=float(rng.uniform(.5,1.)),
                     reg_lambda=float(rng.uniform(0.,1.))) for _ in range(30)]
    base=list(combinations("gnn0",seed))[:30]
    if mode.startswith("B8"):
        for cfg in base:
            cfg["adjust"]=float(rng.uniform(0.,1.))
    return base

def macro(y,p,classes=FIXED):
    mat=confusion_matrix(y,p,labels=FIXED)
    t=mat.sum(1)+mat.sum(0)
    return float(np.divide(2*mat.diagonal(),t,out=np.zeros(len(FIXED)),where=t>0)[list(classes)].mean())

def objective(pack,z,b,mode):
    pred=z.argmax(1)
    score=macro(pack.y[b],pred)
    if mode.startswith("B3"):
        worst=min(macro(pack.y[b][pack.families[b]==f],pred[pack.families[b]==f],
                        np.unique(pack.y[b][pack.families[b]==f])) for f in set(pack.families[b]))
        return .5*score+.5*worst
    return score

def run_fold(base,fit,held,protocol,mode,seed):
    inner=inner_folds(base,fit,protocol,seed)
    matrices={}
    def view(a,b,tag):
        if tag not in matrices:
            pack=base
            if mode.startswith("B6"):
                extra=crossfit(base,a,b,seed)
                if mode.endswith("_shuffle"):
                    extra=shuffled_neighbors(extra,(a,b),seed)
                from dataclasses import replace
                pack=core.Packed([replace(r,x=np.column_stack((r.x,extra.get(i,np.zeros((len(r.x),27),np.float32)))))
                                  for i,r in enumerate(base.rows)])
                pack.families=base.families
            matrices[tag]=pack,pack.scaled(a,"gnn0")[0] if matrix is None else None
        return matrices[tag]
    matrix=np.stack([r.baseline for r in base.rows]) if mode in {"rf","lgb_base","B1_lgb"} else None
    candidates=[dict(config=c,rungs=[]) for c in configs(mode,seed)]
    keep=list(range(len(candidates)))
    tree=matrix is not None
    for budget,n,nfold in zip((12,32,80) if tree else (1,3,8),(8,3,1),(1,1,3),strict=True):
        guard()
        for t in keep:
            trial=candidates[t]
            score=[]
            for j,(a,b) in enumerate(inner[:nfold]):
                pack,x=view(a,b,j)
                z=predict(pack,x,a,b,trial["config"],budget,mode,seed,matrix)
                score.append(objective(pack,z,b,mode))
            trial["rungs"].append(dict(budget=budget,scores=score))
        keep=sorted(keep,key=lambda t:-np.mean(candidates[t]["rungs"][-1]["scores"]))[:n]
    best=candidates[keep[0]]
    opts=best["config"]
    pack,x=view(fit,held,"outer")
    result=np.stack([predict(pack,x,fit,held,opts,120 if tree else 12,mode,s,matrix) for s in SEEDS])
    # Fixed class logits retained on a training-only inner fold for calibration.
    a,b=inner[0]
    pack,x=view(a,b,0)
    cal=predict(pack,x,a,b,opts,120 if tree else 12,mode,SEEDS[0],matrix)
    return result,dict(trials=candidates,selected=keep[0],seeds=SEEDS,inner_score=float(np.mean(best["rungs"][-1]["scores"]))),b,cal

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("block",choices=SEQUENCE)
    parser.add_argument("--protocol",choices=("key-repeat-1","leave-family-out"))
    parser.add_argument("--modes",nargs="+")
    args=parser.parse_args()
    guard()
    torch.set_num_threads(1)
    data=load_data()
    splits=json.loads((ROOT/"splits.json").read_text(encoding="utf-8"))["folds"]
    for mode in args.modes or SEQUENCE[args.block]:
        folder=ROOT/args.block/mode
        folder.mkdir(parents=True,exist_ok=True)
        pack=records(data,mode)
        for protocol,folds in splits.items():
            if args.protocol and protocol!=args.protocol:
                continue
            for i,split in enumerate(folds):
                stem=folder/f"{protocol}-{i:02d}"
                target=stem.with_suffix(".npz")
                diagnostic = stem.with_suffix(".json")
                if target.exists() and diagnostic.exists():
                    continue
                guard()
                fit=np.array(split["fit"])
                held=np.array(split["hold"])
                seed=2026120400+i
                scores,diag,b,cal=run_fold(pack,fit,held,protocol,mode,seed)
                # Publish the predictions last, after both files are complete.
                pending = target.with_suffix(".npz.pending")
                pending_diagnostic = diagnostic.with_suffix(".json.pending")
                with pending.open("wb") as f:
                    np.savez_compressed(f,held=held,logits=scores.astype(np.float32),cal_ids=b,cal=cal.astype(np.float32))
                with pending_diagnostic.open("w", encoding="utf-8") as f:
                    json.dump(diag, f, indent=2, allow_nan=False)
                os.replace(pending_diagnostic, diagnostic)
                os.replace(pending, target)
                print(args.block,mode,protocol,i+1,len(folds),"sha256",hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)
if __name__=="__main__":
    main()
