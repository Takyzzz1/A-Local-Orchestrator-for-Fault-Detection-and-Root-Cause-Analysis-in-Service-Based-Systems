"""Matched P0/Sequential and P3 fault/root experiments on source-aligned OOF logits."""
import json
from datetime import datetime,timedelta

import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
from torch import nn

from run_dec04_gnn0_resolver import cluster_draws
from run_dec04_gnn2_nested import rank_scores
from split_v2_sprint_common import RUNS,SCOPE,TZ,check_deadline,csv_write,finish,load_split,read,status,write
from build_split_v2 import read_csv, sha
from train_split_v2_gnn1 import SEEDS

OUT=RUNS/"mentor-protocol-p0-p3-v1"


class Head(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        if mode=="cnn":
            self.net=nn.Sequential(nn.Unflatten(1,(1,width)),nn.Conv1d(1,8,3,padding=1),
                    nn.GELU(),nn.Flatten(),nn.Linear(8*width,1))
        else:
            self.net=nn.Sequential(nn.Linear(width,24),nn.GELU(),nn.Linear(24,1))

    def forward(self,x):
        return self.net(torch.asinh(x)).squeeze(1)


def model_logits(models,x):
    with torch.inference_mode():
        return np.mean([m(torch.as_tensor(x,dtype=torch.float32)).numpy() for m in models],axis=0)


def root_input(x,types,anomaly):
    return np.column_stack((types,anomaly,np.asarray(x)[:,4:9]))


def fit_fault(x,y,mode,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Head(x.shape[1],mode)
    x=torch.as_tensor(x,dtype=torch.float32)
    y=torch.as_tensor(y,dtype=torch.float32)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for _ in range(16):
        ix=rng.permutation(len(y))
        for j in range(0,len(ix),32):
            batch=ix[j:j+32]
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(model(x[batch]),y[batch]).backward()
            opt.step()
    model.eval()
    return model


def fit_root(examples,mode,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Head(examples[0][0].shape[1],mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    examples=[(torch.as_tensor(x,dtype=torch.float32),root) for x,root in examples]
    for _ in range(16):
        for j in rng.permutation(len(examples)):
            x,root=examples[j]
            opt.zero_grad()
            (-model(x).log_softmax(0)[root]).backward()
            opt.step()
    model.eval()
    return model


def fault_metrics(y,scores,groups):
    def metric(ix):
        return [average_precision_score(y[ix],scores[ix]),roc_auc_score(y[ix],scores[ix])]
    ids=np.arange(len(y))
    draws=[metric(ix) for ix in cluster_draws(groups,500) if len(np.unique(y[ix]))==2]
    return {"metrics":dict(zip(("ap","auc"),metric(ids))),
            "group_ci95":dict(zip(("ap","auc"),np.quantile(draws,[.025,.975],axis=0).T.tolist()))}


def root_metrics(rr,groups):
    draws=cluster_draws(groups,500)
    names=("hit_at_1","hit_at_3","mrr")
    return {"metrics":dict(zip(names,np.mean(rr,axis=0).tolist())),
            "group_ci95":dict(zip(names,np.quantile([rr[ix].mean(0) for ix in draws],[.025,.975],axis=0).T.tolist()))}


def predict(checkpoints,x,mode):
    models=[]
    for state in checkpoints:
        head=Head(x.shape[1],mode)
        head.load_state_dict(state)
        head.eval()
        models.append(head)
    return model_logits(models,x)


def main():
    check_deadline()
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    start=datetime.now(TZ)
    budget=start+timedelta(hours=2.5)
    dirs=[RUNS/name for name in ("split-v2-gnn0-v1","split-v2-gnn1-v1","split-v2-gnn2-v1")]
    lineage={d.name:{"manifest_sha256":sha(d/"manifest.json"),"files":read(d/"manifest.json")["files"]}
             for d in dirs}
    a,b=[read_csv(d/"logits.csv") for d in dirs[:2]]
    def identity(r):
        return r["split_v2"],r["group"],r["target"],float(r["cutoff"])
    am={identity(r):r for r in a}
    assert len(am)==len(a)==len(b) and set(am)=={identity(r) for r in b}
    data={}
    for part in ("train_oof","validation"):
        subset=[r for r in b if r["split_v2"]==part]
        grid=np.array([json.loads(am[identity(r)]["raw_logits"])+[float(r["telemetry_only_logit"])] for r in subset])
        data[part]=(grid,np.asarray([int(r["label"]) for r in subset]),np.asarray([r["key"] for r in subset]))
    train_x,train_y,_=data["train_oof"]
    val_x,val_y,groups=data["validation"]
    roots=read(dirs[2]/"fusion-cases.json")
    r_train=[(root_input(c["x"],c["candidate_logits"],c["gnn1_raw"]),c["root"]) for c in roots["train_oof"]]
    r_val=[(root_input(c["x"],c["candidate_logits"],c["gnn1_raw"]),c["root"]) for c in roots["validation"]]
    r_groups=np.asarray([c["key"] for c in roots["validation"]])
    report={"scope":SCOPE,"seeds":SEEDS,"budget_hours":2.5,"lineage":lineage,
            "statuses":{"P0":"RAN","Sequential":"RAN","P1":"NOT APPLICABLE","P2":"NOT RUN",
                        "P3-CNN":"NOT RUN","P3-Dense":"NOT RUN","GNN3":"BLOCKED","Gate_88":"NOT ESTIMABLE"},
            "reasons":{"P0":"Independent in-scope GNN0/GNN1/GNN2; fourth GNN blocked.",
                       "Sequential":"Matched incident comparator; authoritative source resolver when present.",
                       "P1":"Class, fault and candidate scores have different semantics; no cross-task sum.",
                       "P2":"Joint four-task loss lacks verified shared targets and an eligible action/outcome branch (0 samples).",
                       "GNN3":"0 eligible annotated action/outcome examples.",
                       "Gate_88":"0 human-adjudicated labels and no independent incident acceptance benchmark."},
            "configuration":{"fault_width":int(train_x.shape[1]),"root_width":int(r_train[0][0].shape[1]),
                 "fault_order":"26 GNN0 raw class logits in checkpoint order; one GNN1 raw telemetry logit.",
                 "root_order":"26 GNN0 raw class logits; one GNN1 raw telemetry logit; five cutoff-safe DKG graph features.",
                 "cnn":"Reshape N×1×width, Conv1d kernel 3, padding 1, eight channels, GELU, flatten, Linear head.",
                 "dense":"Linear(width,24), GELU, Linear(24,1). Same training rows, seeds, epochs.",
                 "fit":"16 fixed Train epochs; Train upstream logits grouped OOF; no Validation tuning. Ranking softmax within candidates only.",
                 "risk":"Adjacent class logits do not imply semantically adjacent classes."},
            "sample_sizes":{"fault_train":len(train_y),"fault_validation":len(val_y),
                            "fault_validation_keys":len(set(groups)),"root_train":len(r_train),
                            "root_validation":len(r_val),"root_validation_keys":len(set(r_groups))},
            "validation":{"P0":{"fault":fault_metrics(val_y,val_x[:,-1],groups),
                                "root":root_metrics(np.asarray([rank_scores(np.asarray(c["p0_raw"]),c["root"]) for c in roots["validation"]]),r_groups)},
                          "Sequential":{"root":root_metrics(np.asarray([rank_scores(np.asarray(c["sequential_raw"]),c["root"]) for c in roots["validation"]]),r_groups)}}}
    checkpoints={}
    for mode in ("cnn","dense"):
        check_deadline()
        if datetime.now(TZ)>=budget:
            report["reasons"][f"P3-{mode.upper() if mode=='cnn' else 'Dense'}"]="Fusion budget reached."
            break
        fault=[fit_fault(train_x,train_y,mode,s) for s in SEEDS]
        root=[fit_root(r_train,mode,s) for s in SEEDS]
        label="P3-CNN" if mode=="cnn" else "P3-Dense"
        report["statuses"][label]="RAN"
        report["validation"][label]={
            "fault":fault_metrics(val_y,model_logits(fault,val_x),groups),
            "root":root_metrics(np.asarray([rank_scores(model_logits(root,x),r) for x,r in r_val]),r_groups)}
        checkpoints[mode]={"fault":[m.state_dict() for m in fault],"root":[m.state_dict() for m in root]}
    OUT.mkdir()
    torch.save(checkpoints,OUT/"checkpoint.pt")
    cutoff={
        (split,r["group_id"],r["target_entity_id"],float(r["prediction_time"])):r["windows"][-1]["cutoff"]
        for split,input_part in (("train_oof","train"),("validation","validation"))
        for r,_ in load_split(input_part)
    }
    assert set(cutoff)==set(am)
    cuts=read(dirs[1]/"report.json")["models"]["telemetry_only"]["thresholds"]
    csv_write(OUT/"p0-aligned-logits.csv",[
        {"split":r["split_v2"],"group":r["group"],"entity":r["target"],"key":r["key"],"bundle":r["bundle"],
         "prediction_time":r["cutoff"],"feature_cutoff":cutoff[identity(r)],
         "gnn0_logits":am[identity(r)]["raw_logits"],"gnn0_probability":am[identity(r)]["probability"],
         "gnn0_prediction":am[identity(r)]["model_prediction"],"gnn1_logit":r["telemetry_only_logit"],
         "gnn1_probability":r["telemetry_only_probability"],
         "gnn1_prediction":"fault" if float(r["telemetry_only_probability"])>=cuts[0] else (
            "uncertain" if float(r["telemetry_only_probability"])>=cuts[1] else "normal"),
        } for r in b])
    write(OUT/"report.json",report)
    write(OUT/"logits-export-lineage.json",lineage)
    csv_write(OUT/"tables.csv",[{"method":name,"target":task,"metric":metric,"point":value,
               "lo":part["group_ci95"][metric][0],"hi":part["group_ci95"][metric][1],
               "n":len(val_y) if task=="fault" else len(r_val),"scope":SCOPE}
               for name,result in report["validation"].items() for task,part in result.items()
               for metric,value in part["metrics"].items()])
    text="# Phương pháp mentor P0–P3\n\n[D] Development proxy. Training dùng logits grouped OOF. Validation v2 dùng mô hình fit trên Train.\n\n"
    text+="| Phương pháp | Trạng thái | Giải thích |\n|---|---|---|\n"
    text+="".join(f"| {method} | {s} | {report['reasons'].get(method,'Xem tables.csv cho các head đã đo.')} |\n"
                  for method,s in report["statuses"].items())
    text+=f"\n[D] Số chiều fault/root là {train_x.shape[1]}/{r_train[0][0].shape[1]}. Cùng mẫu Validation: {len(val_y)} dòng fault, {len(r_val)} incident root. [G] Lân cận giữa các logit trong CNN chưa có nghĩa ngữ cảnh tự nhiên.\n"
    (OUT/"REPORT.md").write_text(text,encoding="utf-8")
    finish(OUT)
    status("C5 RAN · bảng P0–P3 và trạng thái đã khóa; chuyển khóa cấu hình và Test một lần.")


if __name__=="__main__":
    main()
