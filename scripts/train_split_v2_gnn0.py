"""Train GNN0 on split-v2 Train keys; report resolver, learner and hybrid separately."""
import json
from dataclasses import replace

import joblib
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from torch import nn

from run_dec04_gnn0_resolver import SEEDS, classification, exact_kinds, forest, make_features, row_locator
from run_dec04_gnn0_structure import graph_records, hard_class_evidence, neural, structural_frames
from run_dec04_gnn0_structure import structural_shape
from split_v2_sprint_common import DATASET, RUNS, SCOPE, check_deadline, counts, csv_write, family, finish, key, load_split, read, status, write
from train_gnn0_dkg_telemetry_adapter import row_features

OUT=RUNS/"split-v2-gnn0-v1"


def enrich(rows,frames):
    output=[]
    for r,h in zip(rows,frames,strict=True):
        paths=set()
        stats=np.zeros(3,dtype=int)
        seen=0
        for nodes,_,uid in h:
            obj=nodes[uid]
            if obj:
                keys,c=structural_shape(obj)
                paths.update(keys)
                stats+=c
                seen+=1
        output.append({**r,"structural_paths":sorted(paths),"structural_observed_windows":seen,
                       "structural_counts":(stats/3).tolist()})
    return output


def vectorize(rows,vocab):
    return np.asarray([[float(k in r["structural_paths"]) for k in vocab]+
        [r["structural_observed_windows"]/3,*r["structural_counts"]]+row_features(r) for r in rows],dtype=np.float32)


def resolve(rows,classes):
    source=read(DATASET/"report.json")
    kind=exact_kinds(rows,DATASET,source)
    api=[row_locator(r) for r in rows]
    k,a=(np.array([classes.index(c) if c in classes else -1 for c in vv]) for vv in (kind,api))
    conflict=(k>=0)&(a>=0)&(k!=a)
    return k,a,np.where(conflict,-1,np.where(k>=0,k,a)),conflict


def rf_predict(fits,x,c):
    all_p=[]
    for model in fits:
        p=np.zeros((len(x),c))
        p[:,model.classes_]=model.predict_proba(x)
        all_p.append(p)
    return np.mean(all_p,axis=0)


def predict_mlp(models,x):
    with torch.inference_mode():
        return np.mean([m(torch.asinh(torch.as_tensor(x))).numpy() for m in models],axis=0)


def mlp_model(width,c):
    return nn.Sequential(nn.Linear(width,48),nn.LayerNorm(48),nn.ELU(),nn.Linear(48,c))


def train_mlp(x,y,seed,c,loss="balanced"):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    x=torch.asinh(torch.as_tensor(x))
    y=torch.as_tensor(y)
    model=mlp_model(x.shape[1],c)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    counts=torch.bincount(y,minlength=c)
    mask=counts==0
    w=counts.clamp_min(1).float().rsqrt()
    if loss=="class_weight":
        w=counts.clamp_min(1).float().reciprocal()
    w=w/w[y].mean()
    curve=[]
    for _ in range(14):
        order=rng.permutation(len(y))
        total=0.
        for j in range(0,len(y),32):
            ix=order[j:j+32]
            opt.zero_grad()
            logits=model(x[ix]).masked_fill(mask,-1e6)
            logp=nn.functional.cross_entropy(logits,y[ix],reduction="none")
            obj=((1-torch.exp(-logp)).square()*logp).mean() if loss=="focal" else (w[y[ix]]*logp).mean()
            obj.backward()
            opt.step()
            total+=obj.item()*len(ix)
        curve.append(total/len(y))
    model.eval()
    return model,curve


def temp(y,logits):
    def objective(log_t):
        z=logits/np.exp(log_t)
        return np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y])
    return float(np.exp(minimize_scalar(objective,bounds=(-3,3),method="bounded").x))


def metrics(records,y,prob,classes,k,a,u,conflict,confidence):
    groups=np.array([key(r["group_id"]) for r,_ in records])
    model=prob.argmax(1)
    hybrid=np.where(u>=0,u,np.where(prob.max(1)>=confidence,model,-1))
    routes={"kind_resolver":k,"api_resolver":a,"resolver":u,"model_only":model,"hybrid":hybrid}
    result={"counts":counts(records),"overlap":int(((k>=0)&(a>=0)).sum()),"conflicts":int(conflict.sum()),"models":{},
            "fallback_rows":int((u<0).sum()),"fallback_routed":int(((u<0)&(hybrid>=0)).sum())}
    for name,pred in routes.items():
        item=classification(y,pred,classes,groups)
        precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=np.arange(len(classes)),zero_division=0)
        item.update(macro_f1=float(f1[support>0].mean()),balanced_accuracy=float(recall[support>0].mean()),
                    detailed_classes={c:{"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i]),
                                         "support":int(support[i])} for i,c in enumerate(classes)})
        result["models"][name]=item
    if (u<0).any():
        ix=u<0
        result["model_on_unresolved"]=classification(y[ix],model[ix],classes,groups[ix])
    result["coverage_accuracy_curve"]=[]
    for threshold in (0.,.25,.35,.5,.65,.8,.95,1.):
        final=np.where(u>=0,u,np.where(prob.max(1)>=threshold,model,-1))
        known=final>=0
        result["coverage_accuracy_curve"].append({"confidence":threshold,"coverage":float(known.mean()),
                                                  "accuracy":float((final[known]==y[known]).mean()) if known.any() else None})
    return result


def infer(records,checkpoint,*,with_evidence=False):
    raw=[r for r,_ in records]
    frames,_=structural_frames(raw)
    rows=enrich(raw,frames)
    c=checkpoint["classes"]
    x=vectorize(rows,checkpoint["vocab"])
    models=[]
    for weights in checkpoint["weights"]:
        model=mlp_model(x.shape[1],len(c))
        model.load_state_dict(weights)
        model.eval()
        models.append(model)
    logits=predict_mlp(models,x)
    prob=softmax(logits/checkpoint["temperature"],axis=1)
    result=(logits,prob,resolve(rows,c))
    return (*result,hard_class_evidence(rows,frames)) if with_evidence else result


def main():
    check_deadline()
    freeze=read(RUNS/"data-freeze-v2/manifest.json")
    assert freeze["status"]=="DATA FREEZE"
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    train,val=(load_split(s) for s in ("train","validation"))
    trn=len(train)
    records=train+val
    raw=[r for r,_ in records]
    frames,ctx=structural_frames(raw)
    rows=enrich(raw,frames)
    classes=sorted({r["target_entity_class"] for r in rows})
    assert len(classes)==26
    c=len(classes)
    y=np.array([classes.index(r["target_entity_class"]) for r in rows])
    groups=np.array([key(r["group_id"]) for r in rows])
    families=np.array([family(r["source_bundle"]) for r in rows])
    k,a,u,conflict=resolve(rows,classes)
    train_folds=list(GroupKFold(5).split(y[:trn],y[:trn],groups[:trn]))
    oof=np.zeros((trn,c))
    variants=("rf_base","rf_neighbor","rf_neighbor_group_mean","mlp_balanced","mlp_class_weight","mlp_focal","gatv2")
    cv={}
    for protocol,folds in (("key",train_folds),("family",list(LeaveOneGroupOut().split(y[:trn],y[:trn],families[:trn])))):
        preds={name:np.full(trn,-1) for name in variants}
        seen=np.zeros(trn,dtype=bool)
        for fit,held in folds:
            check_deadline()
            eligible=fit[~np.isin(groups[fit],groups[held])]
            seen[held]=np.isin(y[held],y[eligible])
            vocab=sorted({q for i in eligible for q in rows[i]["structural_paths"]})
            x=vectorize(rows,vocab)
            modes,_,_=make_features(rows,ctx,eligible)
            joined=modes["base_plus_neighbor"]
            neighbor=joined[:,modes["base"].shape[1]:]
            average=neighbor.copy()
            for ix in (eligible,held):
                for g in np.unique(groups[ix]):
                    ids=ix[groups[ix]==g]
                    average[ids]=neighbor[ids].mean(0)
            for name,m in (("rf_base",x),("rf_neighbor",joined),("rf_neighbor_group_mean",np.column_stack((modes["base"],average)))):
                preds[name][held]=rf_predict([forest(s).fit(m[eligible],y[eligible]) for s in SEEDS],m[held],c).argmax(1)
            for variant in ("balanced","class_weight","focal"):
                fits=[train_mlp(x[eligible],y[eligible],seed,c,variant)[0] for seed in SEEDS]
                logits=predict_mlp(fits,x[held])
                logits[:,~np.isin(np.arange(c),y[eligible])]=-1e6
                preds[f"mlp_{variant}"][held]=logits.argmax(1)
                if protocol=="key" and variant=="balanced":
                    oof[held]=logits
            graphs=graph_records(frames,eligible)
            preds["gatv2"][held]=np.mean([neural("gatv2",joined,graphs,y,eligible,held,s,c) for s in SEEDS],axis=0).argmax(1)
        cv[protocol]={name:{"all":classification(y[:trn],p,classes,groups[:trn]),
                             "classes_seen":classification(y[:trn][seen],p[seen],classes,groups[:trn][seen])}
                      for name,p in preds.items()}
        print(protocol,flush=True)
    # The matched MLP baseline is prespecified; ablation results do not affect this choice.
    temperature=temp(y[:trn],oof)
    confidence=.35
    vocab=sorted({q for r in rows[:trn] for q in r["structural_paths"]})
    x=vectorize(rows,vocab)
    fits=[train_mlp(x[:trn],y[:trn],seed,c) for seed in SEEDS]
    logits_val=predict_mlp([m for m,_ in fits],x[trn:])
    prob_oof,prob_val=(softmax(l/temperature,axis=1) for l in (oof,logits_val))
    report={"status":"RAN","scope":SCOPE,"seeds":SEEDS,"temperature":temperature,"confidence":confidence,
            "protocol":"Train 5-fold normalized-key OOF; extra leave-family-out within Train, dropping fit keys that overlap held family. Validation v2 is report-only.",
            "classes":classes,"cv":cv,"train_cv":metrics(train,y[:trn],prob_oof,classes,k[:trn],a[:trn],u[:trn],conflict[:trn],confidence),
            "validation":metrics(val,y[trn:],prob_val,classes,k[trn:],a[trn:],u[trn:],conflict[trn:],confidence),
            "hard_evidence":hard_class_evidence(rows,frames),"train_loss":[curve for _,curve in fits],
            "limitations":"Group-mean consumes other rows of a held key and is retrospective; it is not used for the shipped baseline. RF/GAT and loss variants are development ablations."}
    OUT.mkdir()
    torch.save({"vocab":vocab,"classes":classes,"weights":[m.state_dict() for m,_ in fits],
                "temperature":temperature,"confidence":confidence},OUT/"checkpoint.pt")
    log=[]
    for split,part,L,P,resolver in (("train_oof",train,oof,prob_oof,u[:trn]),("validation",val,logits_val,prob_val,u[trn:])):
        log.extend({"split_v2":split,"group":r["group_id"],"key":key(r["group_id"]),"bundle":r["source_bundle"],
                    "target":r["target_entity_id"],"cutoff":r["prediction_time"],"class_label":r["target_entity_class"],
                    "resolver_class":classes[resolver[i]] if resolver[i]>=0 else "",
                    "model_prediction":classes[int(P[i].argmax())],
                    "raw_logits":json.dumps(L[i].tolist()),"probability":json.dumps(P[i].tolist())} for i,(r,_) in enumerate(part))
    csv_write(OUT/"logits.csv",log)
    write(OUT/"report.json",report)
    finish(OUT)
    status("C1–C2 RAN · resolver, hybrid và đối chứng GNN0 split v2 hoàn tất; chuyển GNN1.")


if __name__=="__main__":
    main()
