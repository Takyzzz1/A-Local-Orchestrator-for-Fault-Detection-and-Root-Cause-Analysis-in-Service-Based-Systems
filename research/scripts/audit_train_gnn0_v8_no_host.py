"""Reproduce V8 checkpoint, audit availability shortcuts, and train 26-class controls."""
import hashlib
from collections import Counter,defaultdict

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from evaluate_gnn0_v8_ensemble import matrix
from logrca.training.gnn0_mlp import FEATURE_STATES,_MLP,_class_metrics,_encode_features,_group_bootstrap_intervals
from split_v2_sprint_common import ROOT,RUNS,finish,read,sha,status,write

OUT=RUNS/"gnn0-v8-no-host-2b-v1"
SEEDS=(1305,1306,1307)
PAIRS=(("StatefulSet","Deployment"),("DaemonSet","Deployment"),("Namespace","ServiceAccount"),
       ("Container","ServiceAccount"),("CronJob","NetworkPolicy"))


def read_partition(path,side):
    f,t,g=[pq.read_table(path/name,filters=[("split","=",side)]) for name in ("features.parquet","targets.parquet","groups.parquet")]
    if f["entity_id"].to_pylist()!=t["entity_id"].to_pylist() or f["entity_id"].to_pylist()!=g["entity_id"].to_pylist():
        raise ValueError("V8 tensor alignment changed")
    m=matrix(f,"feature_value_mask").astype(bool)
    c=matrix(f,"feature_state_counts")
    return matrix(f,"feature_values"),m,c,np.asarray(t["class_name"].to_pylist()),np.asarray(g["group_id"].to_pylist())


def soft(model,x):
    with torch.inference_mode():
        return torch.cat([model(torch.as_tensor(x[s:s+4096])).softmax(1) for s in range(0,len(x),4096)]).numpy()


def train(x,y,seed,variant,pairs,epochs=10):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    c=26
    model=_MLP(x.shape[1],c)
    x=torch.from_numpy(x)
    y=torch.as_tensor(y)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    weights=torch.bincount(y,minlength=c).float().clamp_min(1).rsqrt()
    weights/=weights[y].mean()
    rivals=defaultdict(list)
    for a,b in pairs:
        rivals[a].append(b)
        rivals[b].append(a)
    mask=torch.zeros((c,c))
    for label,targets in rivals.items():
        mask[label,targets]=1.
    for _ in range(epochs):
        order=rng.permutation(len(y))
        for p in range(0,len(order),768):
            ix=order[p:p+768]
            logit=model(x[ix])
            labels=y[ix]
            ce=torch.nn.functional.cross_entropy(logit,labels,weight=weights)
            if variant=="pair_margin":
                wrong=mask[labels]
                diff=logit-logit.gather(1,labels[:,None])
                ce=ce+.35*(torch.nn.functional.softplus(diff)*wrong).sum()/wrong.sum().clamp_min(1)
            opt.zero_grad()
            ce.backward()
            opt.step()
    return model.eval()


def score(y,p,g,classes):
    m,c=_class_metrics(y,p,len(classes))
    ci,n=_group_bootstrap_intervals(y,p,g,len(classes),1305)
    return {"metrics":m,"groups":n,"group_ci95":ci,"confusion":c.tolist()}


def signature(m,c):
    return np.packbits(np.column_stack((m,c>0)),axis=1)


def lookup(a,b,y):
    bins=defaultdict(Counter)
    for s,label in zip(a,y,strict=True):
        bins[s.tobytes()][int(label)]+=1
    prior=int(np.bincount(y).argmax())
    pred=[bins.get(s.tobytes(),{prior:1}) for s in b]
    return np.array([max(p,key=p.get) for p in pred]),float(np.mean([s.tobytes() in bins for s in b]))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(3)
    base=ROOT/"results/gnn0-development-v8"
    data=ROOT/"data/processed/gnn0-dev-tensors-v8"
    config=read(base/"config.json")
    classes=config["class_selection"]["selected_classes"]
    names=[c for c in classes if c!="Host"]
    assert len(names)==26
    manifest=read(base/"run_manifest.json")
    for name in ("features.parquet","targets.parquet","groups.parquet","feature-spec.json","dataset_manifest.json"):
        if sha(data/name)!=manifest["source_checksums"][name]:
            raise ValueError(f"V8 tensor hash mismatch: {name}")
    a,b=[read_partition(data,side) for side in ("train","validation")]
    mask_27=np.isin(b[3],classes)&(b[1].any(1)|(b[2].sum(1)>0))
    v,m,c,labels,_=[x[mask_27] for x in b]
    states=c.reshape(len(c),-1,len(FEATURE_STATES)).astype(np.float32)
    totals=states.sum(2,keepdims=True)
    prop=np.divide(states,totals,out=np.zeros_like(states),where=totals>0).reshape(len(c),-1)
    p27=[]
    reproduced={}
    for seed in SEEDS:
        here=base if seed==1305 else ROOT/"results"/f"gnn0-development-v8-seed{seed}"
        if not here.is_dir():
            here=ROOT/"results/_archive_superseded"/here.name
        pt=here/"checkpoints/class_weighted_cross_entropy-best.pt"
        if sha(pt)!=read(here/"run_manifest.json")["artifacts_sha256"]["checkpoints"][pt.name]:
            raise ValueError("V8 checkpoint hash mismatch")
        ck=torch.load(pt,weights_only=True)
        scalar=ck["preprocessing"]
        values=np.where(m,(v-scalar["mean"])/scalar["scale"],0)
        x=np.column_stack((values,m,prop)).astype(np.float32)
        model=_MLP(ck["input_dimension"],len(classes)).eval()
        model.load_state_dict(ck["model_state_dict"])
        p=soft(model,x)
        p27.append(p[labels!="Host"][:,[classes.index(k) for k in names]])
        history=next(r for r in read(here/"metrics.json")["runs"] if r["run_name"]=="class_weighted_cross_entropy")
        tr=np.array([classes.index(k) for k in labels])
        restored,_=_class_metrics(tr,p.argmax(1),len(classes))
        saved=history["validation_metrics"]["macro_f1"]
        if abs(restored["macro_f1"]-saved)>1e-8:
            raise ValueError(f"Could not reproduce frozen V8 seed {seed}")
        reproduced[str(seed)]=restored
    aa=[]
    for split in (a,b):
        keep=np.isin(split[3],names)&(split[1].any(1)|(split[2].sum(1)>0))
        aa.append(tuple(v[keep] for v in split))
    a,b=aa
    y,yy=[np.asarray([names.index(c) for c in part[3]]) for part in aa]
    pairs=[(names.index(a),names.index(b)) for a,b in PAIRS]
    p=np.mean([p/p.sum(1,keepdims=True) for p in p27],0).argmax(1)
    lookup_pred,coverage=lookup(signature(a[1],a[2]),signature(b[1],b[2]),y)
    v,m,c=[np.concatenate((aa[0][i],aa[1][i]),axis=0) for i in range(3)]
    width=v.shape[1]
    candidates=("balanced","pair_margin","values_only")
    oof={k:[] for k in candidates}
    for fold,(fit,held) in enumerate(GroupKFold(3).split(y,y,a[4])):
        mask=np.zeros(len(v),dtype=bool)
        mask[fit]=True
        x,_=_encode_features(v,m,c,mask)
        for variant in candidates:
            xx=x[:,:width].copy() if variant=="values_only" else x
            fit_model=train(xx[fit],y[fit],SEEDS[0],variant,pairs,epochs=7)
            pred=soft(fit_model,xx[held]).argmax(1)
            oof[variant].append(float(f1_score(y[held],pred,labels=np.arange(len(names)),average="macro",zero_division=0)))
        print("Train fold",fold,flush=True)
    chosen=max(candidates,key=lambda k:np.mean(oof[k]))
    mask=np.arange(len(v))<len(y)
    x,scaler=_encode_features(v,m,c,mask)
    use=x[:,:width].copy() if chosen=="values_only" else x
    models=[train(use[:len(y)],y,s,chosen,pairs) for s in SEEDS]
    final=np.mean([soft(m,use[len(y):]) for m in models],0).argmax(1)
    resumed=score(yy,p,b[4],names)
    effective=score(yy,final,b[4],names)
    audit=score(yy,lookup_pred,b[4],names)
    pair_rows=[]
    for i,j in pairs:
        pair_rows.append({"classes":[names[i],names[j]],
             "baseline_cross_errors":[resumed["confusion"][i][j],resumed["confusion"][j][i]],
             "selected_cross_errors":[effective["confusion"][i][j],effective["confusion"][j][i]]})
    out={"status":"RAN","scope":"V8 tensor cohort, distinct from DKG; no Test","seeds":SEEDS,"classes":names,
         "train_rows":len(y),"validation_rows":len(yy),"checkpoint_reproduction_27_legacy_only":reproduced,
         "validation_26_legacy_drop_host":resumed,"availability_signature_only":{"coverage":coverage,**audit},
         "train_3fold_macro_f1":oof,"selection_seed":SEEDS[0],"selected":chosen,"validation_26_retrained":effective,
         "target_pair_errors":pair_rows,
         "warning":"Availability signatures and zero-imputation may expose acquisition source; high F1 is not independent source holdout. Historical checkpoints used original Validation for selection, while new model selection stayed in Train."}
    OUT.mkdir()
    torch.save({"models":[m.state_dict() for m in models],"scaler":scaler,"classes":names,"selected":chosen},OUT/"checkpoint.pt")
    write(OUT/"report.json",out)
    finish(OUT)
    status(f"Việc 2B RAN · V8 26 lớp không Host; macro-F1 retrain {effective['metrics']['macro_f1']:.4f}; đối chứng availability đã lưu.")


if __name__=="__main__":
    main()
