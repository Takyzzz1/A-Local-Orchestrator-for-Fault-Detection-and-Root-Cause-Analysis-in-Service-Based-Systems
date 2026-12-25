"""Fit P2/P3 and the sequential comparator on aligned independent task outputs."""
import numpy as np
import torch
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from torch import nn

from calibrate_independent_v1 import grid_resolver, oof
from independent_v1_data import OUT, SEEDS, development, disk_guard
from independent_v1_features import task_inputs
from independent_v1_train import Head, Packed, BATCH, loss
from split_v2_sprint_common import finish, read, status, write

FUSION=OUT/"fusion"
MODES=("gnn0","gnn1","gnn2")
BASE_MODE=("gatv2","full","gatv2")


class FusionHead(nn.Module):
    def __init__(self,width,arch,output=1):
        super().__init__()
        if arch=="cnn":
            self.net=nn.Sequential(nn.Unflatten(1,(1,width)),nn.Conv1d(1,8,3,padding=1),
                                   nn.GELU(),nn.Flatten(),nn.Linear(8*width,output))
        else:
            self.net=nn.Sequential(nn.Linear(width,32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,output))
        self.scalar=output==1

    def forward(self,x):
        shape=x.shape[:-1]
        out=self.net(torch.asinh(x.flatten(0,-2)))
        return out.reshape(shape) if self.scalar else out.reshape(*shape,-1)


class Joint(nn.Module):
    """Task heads share a residual latent space; the root term is incident-masked."""
    def __init__(self):
        super().__init__()
        self.g0=nn.Linear(26,24)
        self.g1=nn.Linear(1,24)
        self.g2=nn.Linear(1,24)
        self.shared=nn.Sequential(nn.Linear(24,24),nn.LayerNorm(24),nn.GELU(),nn.Linear(24,24))
        self.o0=nn.Linear(24,26)
        self.o1=nn.Linear(24,1)
        self.o2=nn.Linear(24,1)
        for l in (self.o0,self.o1,self.o2):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def entity(self,z0,z1):
        h=self.g0(torch.asinh(z0))+self.g1(torch.asinh(z1[:,None]))
        v=self.shared(h)
        return z0+self.o0(v),z1+self.o1(v).flatten(),h

    def root(self,z2,h,present):
        encoded=self.g2(torch.asinh(torch.where(present,z2,0))[:,:,None])+h[:,None,:]
        return (z2+self.o2(self.shared(encoded)).squeeze(-1)).masked_fill(~present,-1e6)


def identity(r):
    return r["group"],r["target"],float(r["prediction_time"])


def align(line0,line2):
    by_anchor={identity(x):i for i,x in enumerate(line0)}
    root=np.array([by_anchor[identity(x)] for x in line2],dtype=np.int64)
    if len(set(root))!=len(root):
        raise ValueError("Root rows are not unique exact target/cutoff anchors")
    return root


def padded(z, prior):
    combined=np.broadcast_to(prior[:,None,:],(*z.shape,prior.shape[1]))
    return np.concatenate((combined,np.where(z>-1e5,z,0)[:,:,None]),axis=2)


def optimize(task,x,y,arch,seed,epochs=12,mask=None):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=FusionHead(x.shape[-1],arch,26 if task=="gnn0" else 1)
    x=torch.as_tensor(x,dtype=torch.float32)
    y=torch.as_tensor(y)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(epochs):
        order=rng.permutation(len(x))
        for at in range(0,len(order),BATCH):
            ix=order[at:at+BATCH]
            z=model(x[ix])
            if mask is not None:
                z=z.masked_fill(~mask[ix],-1e6)
            opt.zero_grad()
            loss(task,z,y[ix],0).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
    return model.state_dict()


def p0_packed(seed_i, sets):
    m={}; xx={}
    for branch,mode in zip(MODES,BASE_MODE):
        artifact=torch.load(OUT/branch/"checkpoint.pt",weights_only=True)
        state=artifact["models"][mode]
        packed=sets[branch]
        model=Head(packed.x.shape[-1],branch,artifact["config"])
        model.load_state_dict(state["weights"][seed_i])
        for param in model.parameters():
            param.requires_grad_(False)
        for param in model.out.parameters():
            param.requires_grad_(True)
        model.eval()
        m[branch]=model
        xx[branch]=packed.scaled(None,branch,state["scalar"])[0]
    return m,xx


def joint_train(z, y, anchor, ids, weights, seed, valid=None, p0=None, sets=None, epochs=12):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Joint()
    by_entity={int(x):i for i,x in enumerate(anchor)}
    z=[torch.as_tensor(x,dtype=torch.float32) for x in z]
    yy=[torch.as_tensor(x) for x in y]
    root_mask=z[2]>-1e5
    params=list(model.parameters())
    if p0:
        models,x=p0
        for p in models.values():
            params+=list(p.out.parameters())
    opt=torch.optim.AdamW(params,lr=.0008)
    def forward(ix):
        incidence=np.asarray([(j,by_entity[int(i)]) for j,i in enumerate(ix) if i in by_entity],dtype=int).reshape(-1,2)
        loc,rid=incidence.T
        if p0:
            zz=[models[k](*sets[k].batch(x[k],j)) if len(j) else None
                for k,j in zip(MODES,(ix,ix,rid),strict=True)]
            mask=torch.from_numpy(sets["gnn2"].present[rid])
        else:
            zz=[z[0][ix],z[1][ix],z[2][rid]]
            mask=root_mask[rid]
        a,b,h=model.entity(zz[0],zz[1])
        terms=[loss("gnn0",a,yy[0][ix],0),loss("gnn1",b,yy[1][ix],0)]
        if len(rid):
            terms.append(loss("gnn2",model.root(zz[2],h[loc],mask),yy[2][rid],0))
        return terms
    for _ in range(epochs):
        order=rng.permutation(ids)
        for start in range(0,len(order),BATCH):
            terms=forward(order[start:start+BATCH])
            opt.zero_grad()
            sum(w*t for w,t in zip(weights,terms)).backward()
            nn.utils.clip_grad_norm_(params,1.)
            opt.step()
    if valid is not None:
        with torch.inference_mode():
            terms=forward(valid)
        return float(np.mean([q.item() for q in terms]))
    states={"shared":model.state_dict()}
    if p0:
        states["task_heads"]={k:m.out.state_dict() for k,m in models.items()}
    return states


def main():
    disk_guard()
    if FUSION.exists():
        raise FileExistsError(FUSION)
    rows, origin, source=development()
    data={task:Packed(task_inputs(task,rows,origin,source,mode)[0]) for task,mode in zip(MODES,BASE_MODE,strict=True)}
    lineage=[read(OUT/task/"lineage.json") for task in MODES]
    if [identity(r) for r in lineage[0]["entries"]] != [identity(r) for r in lineage[1]["entries"]]:
        raise ValueError("Fault/class OOF rows do not align")
    anchor=align(lineage[0]["entries"],lineage[2]["entries"])
    zz=[oof(task,mode).mean(0) for task,mode in zip(MODES,BASE_MODE)]
    y=[np.array(l["target"]) for l in lineage]
    entity=np.column_stack((zz[0],zz[1]))
    root=padded(zz[2],entity[anchor])
    mask=torch.from_numpy(zz[2]>-1e5)
    calibration=read(OUT/"calibration.json")
    names=sorted(source["classes"])
    resolved=grid_resolver(rows,names,source)
    cp=softmax(zz[0]/calibration["gnn0"]["temperature"],axis=1)
    fallback=calibration["gnn0"]["fallback"]
    from calibrate_independent_v1 import confidence_scores
    if fallback:
        score=confidence_scores(cp)[calibration["chosen_gnn0_fallback"]]
        resolved=np.where((resolved<0)&(score>=fallback["threshold"]),cp.argmax(1),resolved)
    seq=np.eye(26)[np.maximum(resolved,0)]*(resolved>=0)[:,None]
    seq=padded(zz[2],np.column_stack((seq,zz[1]))[anchor])
    train=np.flatnonzero(origin=="train-v2")
    train_root=np.flatnonzero(origin[anchor]=="train-v2")
    fusion={}
    for mode in ("cnn","dense"):
        disk_guard()
        fusion[mode]={"gnn0":[optimize("gnn0",entity[train],y[0][train],mode,seed) for seed in SEEDS],
                      "gnn1":[optimize("gnn1",entity[train],y[1][train],mode,seed) for seed in SEEDS],
                      "gnn2":[optimize("gnn2",root[train_root],y[2][train_root],mode,seed,
                                       mask=mask[train_root]) for seed in SEEDS]}
    fusion["sequential"]=[optimize("gnn2",seq[train_root],y[2][train_root],"dense",seed,
                                   mask=mask[train_root]) for seed in SEEDS]
    keys=np.array([r["key"] for r in lineage[0]["entries"]])
    folds=[(train[a],train[b]) for a,b in GroupKFold(3).split(train,groups=keys[train])]
    lambda_trials=[]
    for weights in ((1.,1.,1.),(1.,2.,1.),(1.,1.,2.)):
        values=[joint_train(zz,y,anchor,a,weights,SEEDS[0],valid=b) for a,b in folds]
        lambda_trials.append({"lambda":weights,"held_nll":values,"mean":float(np.mean(values))})
    chosen=min(lambda_trials,key=lambda r:r["mean"])["lambda"]
    fusion["p2"]=[]
    for j,seed in enumerate(SEEDS):
        disk_guard()
        starting=p0_packed(j,data)
        fusion["p2"].append(joint_train(zz,y,anchor,train,chosen,seed,p0=starting,sets=data,epochs=8))
    FUSION.mkdir()
    torch.save(fusion,FUSION/"checkpoint.pt")
    report={"status":"RAN","scope":"development proxy","methods":{
                "P0":"RAN","P1":"NOT APPLICABLE","P2":"RAN","P3-CNN":"RAN","P3-Dense":"RAN",
                "Sequential":"RAN","GNN3":"BLOCKED","Gate_88":"NOT ESTIMABLE"},
            "counts":{"aligned_entity":len(rows),"aligned_root":len(anchor),"task0":len(y[0]),"task1":len(y[1]),"task2":len(y[2]),
                      "train_fusion_entity":len(train),"train_fusion_root":len(train_root)},
            "p3_inputs":"Entity heads: 26 raw GNN0 class logits + one raw GNN1 full logit. Root head adds one independent candidate logit; GNN0/1 are from exact incident-anchor row (not candidate-specific). CNN Conv1d 8 channels, kernel=3, padding=1, GELU, flatten; Dense hidden 32. AdamW lr=.001, 12 epochs, 5 seeds.",
            "sequential_inputs":"One comparison: anchor authority from resolver then calibrated GNN0 confidence-gated class, anchor raw independent GNN1, and independent P0 candidate score. Dense rank head.",
            "p2_setup":"Weights from P0 each seed; freeze encoders and graph/temporal layers, unfreeze task heads and new shared residual adapter, exact anchor masks missing roots. AdamW lr=.0008; 8 epochs over joint labels, gradient clip 1.",
            "p2_selection":"lambda selected via three Train-v2 grouped folds on OOF P0 features (frozen-feature proxy), mean unweighted held NLL used for candidate selection. Final joint update starts from locked P0 weights.",
            "lambda_candidates":lambda_trials,"selected_lambda":chosen,
            "limitations":"P1 output semantics differ. CNN class order has no known local structure. No eligible GNN3 outcome labels; all fault/root labels remain proxy."}
    write(FUSION/"report.json",report)
    finish(FUSION)
    status("Independent-v1 5 RAN · P0, P2, P3-CNN/Dense và Sequential khóa; P1 N/A, GNN3 BLOCKED.")


if __name__=="__main__":
    main()
