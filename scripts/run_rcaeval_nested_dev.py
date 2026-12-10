"""Bounded development-only RCAEval GNN1 and GNN2 comparisons."""
import argparse,json,warnings
from collections import Counter,defaultdict,deque
from pathlib import Path
import numpy as np
from cryptography.fernet import Fernet
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch,Data
from torch_geometric.nn import GATv2Conv,global_mean_pool
from torch_geometric.utils import scatter,softmax

import gnn0_rcaeval_dev as common
from rcaeval_disk_guard import check_resources

SEEDS=(1305,1306,1307)
WIDTH=30
FIT_CASES=24
EPOCHS=2
BOOT=299
CONDITIONS=("graph","edge-free","shuffled")
BASELINES=("prior","simple","RF","LR","MLP","BFS-candidate","BFS-oracle")

def failure_score(z):
    return 1-np.exp(-np.asarray(z)/3)

def bfs(edges,n,seed):
    adj=defaultdict(set)
    for a,b in edges: adj[a].add(b)
    seen={seed:0}
    q=deque([seed])
    while q:
        u=q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen[v]=seen[u]+1
                q.append(v)
    return np.array([seen.get(i,n+1) for i in range(n)])

def load_case(root,seal,case,allowed,cipher,task):
    if case not in allowed:
        raise ValueError("Attempt to read an outer holdout case")
    check_resources(root)
    graph=common.read(common.verified(root,seal,f"graphs/{case}.json"))
    name="gnn1-inputs" if task=="GNN1" else "inputs"
    view=common.read(common.verified(root,seal,f"{name}/{case}.json"))
    labels=json.loads(cipher.decrypt(common.verified(root,seal,f"sealed-targets/{case}.bin").read_bytes()))
    nodes=view["nodes"]
    lookup={n["id"]:i for i,n in enumerate(nodes)}
    edges=sorted({(lookup[a],lookup[b]) for a,b,*_ in graph["edges"] if a in lookup and b in lookup})
    if not nodes: return []
    if task=="GNN1":
        if not labels["gnn1_eligible_by_width"][str(WIDTH)]: return []
        return [(case,y,edges,np.asarray([n["anchor"] for n in nodes],dtype=float),
                 np.asarray([n["values"][str(WIDTH)][i] for n in nodes],dtype=float),
                 lookup.get(labels["gnn2"])) for i,y in enumerate(labels["gnn1"])]
    if labels["gnn2"] not in lookup: return []
    target=lookup[labels["gnn2"]]
    return [(case,target,edges,np.asarray([n["anchor"] for n in nodes],dtype=float),
             np.asarray([n["frames"][str(WIDTH)] for n in nodes],dtype=float),target)]

def as_data(record,condition,seed,task):
    _,target,pairs,anchor,frames,_=record
    n=len(anchor)
    if condition=="edge-free":
        pairs=[]
    elif condition=="shuffled" and pairs:
        u,v=zip(*pairs)
        pairs=list(zip(u,np.random.default_rng(seed).permutation(v)))
    edges=torch.tensor(pairs,dtype=torch.long).reshape(-1,2).T.contiguous()
    in_degree=np.bincount([b for _,b in pairs],minlength=n)
    out_degree=np.bincount([a for a,_ in pairs],minlength=n)
    group=np.where(in_degree>0,2,np.where(out_degree>0,1,0))
    anchor=np.clip(anchor,0,30)/30
    frames=np.clip(frames,0,30)/30
    mask=np.isfinite(frames)
    x=np.concatenate((np.nan_to_num(frames,nan=0),mask),axis=-1)
    base=np.concatenate((np.nan_to_num(anchor,nan=0),np.isfinite(anchor)),axis=-1)
    return Data(x=torch.tensor(x,dtype=torch.float32),base=torch.tensor(base,dtype=torch.float32),
                edge_index=edges,y=torch.tensor([target]),group=torch.tensor(group),
                num_nodes=n)

class Model(nn.Module):
    def __init__(self,task,mode,depth):
        super().__init__()
        self.task,self.mode=task,mode
        self.layers=nn.ModuleList(GATv2Conv((28 if mode=="hierarchical" else 42) if i==0 else 8,8,heads=1) for i in range(depth))
        self.node=nn.Linear(16 if mode=="hierarchical" else 8,1)
        self.group=nn.Linear(16,1)
    def encode(self,x,edge):
        for layer in self.layers:x=F.elu(layer(x,edge))
        return x
    def forward(self,d):
        if self.mode=="flat":
            h=self.encode(torch.cat((d.base,d.x.flatten(1)),1),d.edge_index)
        else:
            h=torch.cat([self.encode(torch.cat((d.base,d.x[:,i]),1),d.edge_index) for i in range(d.x.shape[1])],1)
        if self.task=="GNN1":
            return self.node(global_mean_pool(h,d.batch)).flatten()
        node=self.node(h).flatten()
        if self.mode=="flat":
            return softmax(node,d.batch).clamp_min(1e-12).log()
        group_id=d.batch*3+d.group
        means=scatter(h,group_id,dim=0,dim_size=3*d.num_graphs,reduce="mean")
        present=scatter(torch.ones_like(node),group_id,dim=0,dim_size=3*d.num_graphs,reduce="sum")>0
        coarse=self.group(means).flatten().masked_fill(~present,-1e9).reshape(-1,3)
        return F.log_softmax(coarse,dim=1).flatten()[group_id]+softmax(node,group_id).clamp_min(1e-12).log()

def batches(records,condition,seed,task,size=24):
    return [Batch.from_data_list([as_data(r,condition,seed+i+j,task) for j,r in enumerate(records[i:i+size])])
            for i in range(0,len(records),size)]

def fit_predict(fit,validate,task,mode,depth,seed,condition):
    torch.manual_seed(seed)
    m=Model(task,mode,depth)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001)
    for _ in range(EPOCHS):
        for batch in fit:
            opt.zero_grad()
            scores=m(batch)
            loss=(F.binary_cross_entropy_with_logits(scores,batch.y.float()) if task=="GNN1"
                  else -scores[batch.ptr[:-1]+batch.y].mean())
            loss.backward()
            opt.step()
    output=[]
    with torch.no_grad():
        for batch in validate:
            pred=m(batch)
            if task=="GNN1":
                output.extend(torch.sigmoid(pred).tolist())
            else:
                output.extend([x.numpy() for x in torch.split(pred,batch.ptr.diff().tolist())])
    return output

def diagnostic_features(record,task):
    _,_,edges,anchor,frames,_=record
    x=np.nan_to_num(np.clip(frames,0,30),nan=0)
    n=len(x)
    z=x.max(axis=(1,2))
    degrees=np.column_stack((np.bincount([b for _,b in edges],minlength=n),np.bincount([a for a,_ in edges],minlength=n)))
    bucket=np.where(degrees[:,0]>0,2,np.where(degrees[:,1]>0,1,0))
    if task=="GNN1":
        return np.r_[x.max(axis=0).flatten(),x.mean(axis=0).flatten(),np.isfinite(frames).mean(),degrees.mean(axis=0)][None,:],z,bucket
    return np.column_stack((x.reshape(n,-1),np.nan_to_num(np.clip(anchor,0,30),nan=0),degrees,np.isfinite(frames).mean(axis=(1,2)))),z,bucket

def baseline(fit,dev,task,method,seed):
    train=[diagnostic_features(r,task) for r in fit]
    eval_=[diagnostic_features(r,task) for r in dev]
    if method in ("RF","LR","MLP"):
        a=np.concatenate([x[0] for x in train])
        b=np.concatenate([x[0] for x in eval_])
        ys=np.concatenate([[r[1]] if task=="GNN1" else (np.arange(len(x[0]))==r[1]).astype(int) for r,x in zip(fit,train)])
        scaling=StandardScaler().fit(a)
        clf={"RF":RandomForestClassifier(n_estimators=24,max_depth=5,n_jobs=1,random_state=seed),
             "LR":LogisticRegression(max_iter=120,random_state=seed),
             "MLP":MLPClassifier(hidden_layer_sizes=(12,),max_iter=60,random_state=seed)}[method]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",ConvergenceWarning)
            clf.fit(scaling.transform(a),ys)
        probabilities=clf.predict_proba(scaling.transform(b))[:,1]
        return probabilities.tolist() if task=="GNN1" else list(np.split(probabilities,np.cumsum([len(x[0]) for x in eval_])[:-1]))
    roots=Counter()
    exposure=Counter()
    for r,x in zip(fit,train):
        if task=="GNN2":
            roots[x[2][r[1]]]+=1
            exposure.update(x[2])
    results=[]
    for r,x in zip(dev,eval_):
        z=x[1]
        if method=="prior":
            pred=(.5 if task=="GNN1" else np.array([(roots[b]+1)/(exposure[b]+2) for b in x[2]]))
        elif method=="simple":
            pred=(float(failure_score(z.max())) if task=="GNN1" else z)
        else:
            start=r[-1] if method=="BFS-oracle" and r[-1] is not None else int(z.argmax())
            distance=bfs(r[2],len(z),start)
            pred=(float(failure_score(z[distance<=2].mean())) if task=="GNN1" else -distance+z/100)
        results.append(pred)
    return results

def evaluate(task,records,pred,seed,threshold):
    rng=np.random.default_rng(seed)
    if task=="GNN2":
        ranks=[]
        for r,y in zip(records,pred):
            score=np.asarray(y)
            above=np.sum(score>score[r[1]])
            tied=np.sum(score==score[r[1]])
            ranks.append(float(np.mean(1/np.arange(above+1,above+tied+1))))
        def hit(scores, cutoff):
            score=np.asarray(scores[1]); target=scores[0]
            greater=np.sum(score>score[target]); equal=np.sum(score==score[target])
            return np.clip((cutoff-greater)/equal,0,1)
        values=np.column_stack(([hit((r[1],y),1) for r,y in zip(records,pred)],
                                [hit((r[1],y),3) for r,y in zip(records,pred)],ranks))
        means=values.mean(axis=0)
        boot=values[rng.integers(0,len(values),(BOOT,len(values)))].mean(axis=1)
        names=("Hit1","Hit3","MRR")
        n=len(records)
    else:
        paired=defaultdict(dict)
        for r,y in zip(records,pred): paired[r[0]][r[1]]=y
        pos=np.asarray([v[1] for v in paired.values()]);neg=np.asarray([v[0] for v in paired.values()])
        n=len(pos)
        vals=np.r_[pos,neg]
        order=np.argsort(vals,kind="stable")
        starts=np.r_[0,np.flatnonzero(np.diff(vals[order]))+1]
        draws=np.ones((BOOT+1,n),dtype=float)
        for j in range(1,BOOT+1): draws[j]=np.bincount(rng.integers(0,n,n),minlength=n)
        positive=np.concatenate((draws,np.zeros_like(draws)),axis=1)[:,order]
        negative=np.concatenate((np.zeros_like(draws),draws),axis=1)[:,order]
        pa=np.add.reduceat(positive,starts,axis=1)
        na=np.add.reduceat(negative,starts,axis=1)
        auc=(pa*(np.cumsum(na,axis=1)-.5*na)).sum(axis=1)/n**2
        far=(draws@(neg>=threshold))/n
        means=(auc[0],far[0]);boot=np.column_stack((auc[1:],far[1:]));names=("AUC","FAR")
    ci=np.quantile(boot,[.025,.975],axis=0)
    return dict(n=n,**{name:dict(value=float(means[i]),lo=float(ci[0,i]),hi=float(ci[1,i])) for i,name in enumerate(names)})

def run(basepath,task):
    check_resources(basepath)
    root=basepath/"phase1-taxonomy"
    seal=common.manifest(root)
    register=common.read(common.verified(root,seal,"SPEC.json"))
    if register["t_obs_seconds_from_inject"]!=60 or str(WIDTH) not in register["frame_seconds_and_K"]:
        raise ValueError("Unexpected temporal protocol")
    cipher=Fernet(common.verified(root,seal,"scorer-key").read_bytes())
    folds=common.rows(common.verified(root,seal,"FOLDS.csv"))
    ctx=common.rows(common.verified(root,seal,"TIMING_METADATA.csv"))
    systems={r["case"]:r["system"] for r in ctx}
    membership=defaultdict(set)
    for row in folds:
        if row["partition"]=="holdout":membership[row["axis"],row["family"]].add(row["case"])
    assert len(membership)==14
    depths=(2,3) if task=="GNN1" else (2,3,4,6)
    out=basepath/(task.lower()+"-nested-dev")
    out.mkdir()
    spec={"task":task,"implementation_sha256":common.digest(Path(__file__)),
          "registered_data_sha256":common.digest(root/"SPEC.json"),
          "outer_folds":"All 14 registered system/fault_type folds; outer held targets and inputs excluded in each scope",
          "inner_validation":"Next registered family in sorted cyclic order on the same axis, removed from fit. Report development pilot only; no exhaustive inner LOFO or hyperparameter selection.",
          "fit_budget":"24 shuffled eligible development cases per seed per outer scope, two passes. Validate all eligible inner validation cases.",
          "frame_seconds":WIDTH,"depths":depths,"seeds":SEEDS,"conditions":CONDITIONS,"bootstrap_case_pairs":BOOT,
          "flat":"Concatenate anchor/mask and temporal frames/masks before GATv2. Binary BCE for GNN1, per-graph listwise root NLL for GNN2.",
          "hierarchical":"Shared GATv2 on each frame with anchor/mask; concatenate embeddings then pool node→graph for GNN1; group×conditional root probability for GNN2 (isolate, entry, other).",
          "simple_rule":"Maximum absolute anomaly; FAR threshold 3. Model/diagnostic FAR threshold .5.",
          "BFS":"Two-hop anomaly aggregation for GNN1 and BFS candidate ranking for GNN2; true-root version is reported separately as an oracle.",
          "ci":"Percentile paired-case bootstrap, conditional on this development training run. Ties for ranking use expected metrics under uniform within-tie order. No selection on outer holdouts."}
    common.write_json(out/"SPEC.json",spec)
    (out/"SPEC.sha256").write_text(common.digest(out/"SPEC.json")+"\n")
    (out/"CHANGES.md").write_text("# Thay đổi so với bản cũ\n\n| Cũ | Mới | Lý do |\n| --- | --- | --- |\n"
      "| Baseline sandbox và mô hình riêng trên corpus cũ | GATv2 BCE cho cửa sổ, NLL listwise cho root với nhãn benchmark và cutoff RCAEval đã đăng ký | Chuyển bộ dữ liệu và nhiệm vụ |\n"
      "| Tầng kết hợp sandbox | Biến thể phân cấp: GATv2 chung từng khung; gộp theo nút hoặc phân xác suất nhóm và nút | Đối chứng phân cấp nội bộ trên dev |\n",encoding="utf-8")
    torch.set_num_threads(1)
    records=[]
    def result(axis,outer,inner,method,depth,condition,seed,fit_count,dev,pred):
        for sys in ["all",*sorted({systems[r[0]] for r in dev})]:
            positions=[i for i,r in enumerate(dev) if sys=="all" or systems[r[0]]==sys]
            chosen=[dev[i] for i in positions]
            summary=evaluate(task,chosen,[pred[i] for i in positions],seed,
                             float(failure_score(3)) if method in ("simple","BFS-candidate","BFS-oracle") else .5)
            records.append(dict(axis=axis,outer=outer,inner=inner,system=sys,method=method,depth=depth,condition=condition,seed=seed,fit_cases=fit_count,**summary))
    for axis,outer in sorted(membership):
        families=sorted(f for a,f in membership if a==axis)
        inner=families[(families.index(outer)+1)%len(families)]
        excluded=membership[axis,outer]
        valid=membership[axis,inner]
        assert not excluded & valid
        allowed=set(systems)-excluded
        train_ids=sorted(allowed-valid)
        dev=[e for case in sorted(valid) for e in load_case(root,seal,case,allowed,cipher,task)]
        if not dev:
            raise ValueError(f"No measurable dev validation: {axis} {outer} {inner}")
        fit_cache={}
        for seed in SEEDS:
            check_resources(root)
            random=np.random.default_rng(seed)
            sample=[]
            included=0
            for case in random.permutation(train_ids):
                if case not in fit_cache:fit_cache[case]=load_case(root,seal,case,allowed,cipher,task)
                batch=fit_cache[case]
                if batch:
                    sample.extend(batch);included+=1
                    if included==FIT_CASES: break
            for method in BASELINES:
                result(axis,outer,inner,method,None,"none",seed,included,dev,baseline(sample,dev,task,method,seed))
            for condition in CONDITIONS:
                x,y=batches(sample,condition,seed,task),batches(dev,condition,seed,task)
                for depth in depths:
                    for mode in ("flat","hierarchical"):
                        check_resources(root)
                        pred=fit_predict(x,y,task,mode,depth,seed,condition)
                        result(axis,outer,inner,mode,depth,condition,seed,included,dev,pred)
        del fit_cache,dev
        print(f"{task}: {axis} {outer} sealed, inner {inner} complete",flush=True)
    common.write_json(out/"RESULTS.json",records)
    metrics=("AUC","FAR") if task=="GNN1" else ("Hit1","Hit3","MRR")
    header=["axis","outer","inner","system","method","depth","condition","seed","fit_cases","n"]
    common.csv_out(out/"RESULTS.csv",header+[f"{m}_{q}" for m in metrics for q in ("value","lo","hi")],
        [[r[h] for h in header]+[r[m][q] for m in metrics for q in ("value","lo","hi")] for r in records])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("task",choices=("GNN1","GNN2"))
    a=p.parse_args()
    run(a.root,a.task)
