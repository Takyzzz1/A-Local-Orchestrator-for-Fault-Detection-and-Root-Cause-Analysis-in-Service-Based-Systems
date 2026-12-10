"""Fit one shared masked-window GATv2 encoder per registered development fold."""
import csv
import gzip
import json
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch_geometric.nn import GATv2Conv

import prepare_rcaeval_temporal as temporal
import replay_rcaeval_blind_dev as blind
from prepare_rcaeval_phase1 import canonical, opaque
from run_rcaeval_phase_b import shuffle

OUT=blind.BASE/"gnn-app"
SEEDS=(1305,1306,1307)
DATA={}
GROUPS={}


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Linear(14,16),nn.LayerNorm(16),nn.GELU(),nn.Linear(16,16),nn.GELU())
        self.conv=nn.ModuleList(GATv2Conv(16,16,dropout=.1) for _ in range(2))
        self.norm=nn.ModuleList(nn.LayerNorm(16) for _ in range(2))

    def forward(self,x,edges):
        x=self.stem(x)
        for conv,norm in zip(self.conv,self.norm,strict=True):
            x=x+nn.functional.dropout(nn.functional.gelu(norm(conv(x,edges))),.1,self.training)
        return x


def inputs(seal,key):
    with (OUT/"DIAGNOSIS_UNLABELED.jsonl").open(encoding="utf-8") as f:
        cases={r["case"]:r for r in map(json.loads,f)}
    index=blind.observation_index(key,set(cases))
    temporal.LATE=tuple((i,i+30) for i in range(-300,0,30))
    for count,(case,obs) in enumerate(index.items(),1):
        blind.phase.pilot.check_resources(blind.BASE)
        g=blind.read(blind.phase.pilot.common.verified(blind.SOURCE,seal,f"graphs/{case}.json"))
        lookup={n:i for i,n in enumerate(g["nodes"])}
        e=sorted({(lookup[u],lookup[v]) for u,v,*_ in g["edges"]})
        _,_,values,audit,_,_=temporal.temporal_metrics(obs.metrics,obs.system,obs.injection)
        x=np.full((10,len(lookup),7),None,dtype=object)
        for name,z in values["late",0].items():
            i=lookup.get(opaque(key,f"{case}:{name}"))
            if i is None:continue
            for (frame,channel),value in z.items():
                latest=audit["late",0][frame][1]
                assert latest is not None and latest<temporal.LATE[frame][1]<=0
                x[frame,i,blind.phase.CHANNELS.index(channel)]=value
        windows={}
        for start in cases[case]["pretrain_starts"]:
            frame=x[(start+300)//30]
            if np.isfinite(frame.astype(float)).any():
                windows[start]=frame.tolist()
        yield dict(case=case,system=obs.system,edges=e,windows=windows)
        if count%100==0:print("Prepared",count,flush=True)


def load(folds):
    seal=blind.phase.pilot.common.manifest(blind.SOURCE)
    key=blind.phase.pilot.common.verified(blind.SOURCE,seal,"scorer-key").read_bytes()
    p=OUT/"PRETRAIN_INPUTS.jsonl.gz"
    if not p.exists():
        with gzip.open(p,"xt",encoding="utf-8",compresslevel=3) as f:
            for r in inputs(seal,key):print(json.dumps(r),file=f)
        p.with_suffix(".sha256").write_text(blind.digest(p)+"\n",encoding="ascii")
    assert blind.digest(p)==p.with_suffix(".sha256").read_text().strip()
    with gzip.open(p,"rt",encoding="utf-8") as f:
        data={r["case"]:dict(system=r["system"],edges=r["edges"],
              windows={int(s):np.asarray(x,dtype=np.float32) for s,x in r["windows"].items()})
              for r in map(json.loads,f)}
    group={}
    for p in sorted(blind.BASE.glob("parquet-*/validation.json")):
        for r in blind.read(p)["cases"]:
            group[opaque(key,r["case_id"])]=(r["system"],r["fault_type"],canonical(r["system"],r["root_service"]))
    scopes=[(f"{f['axis']}-{f['outer']}",f["fit"]) for f in folds]
    scopes += [(f"p2-{s}",[c for c in data if data[c]["system"]!=s]) for s in ("OB","SS","TT")]
    assert set(data)==set(group) and len(scopes)==17
    return group,data,scopes


def initialize(groups,data):
    global DATA,GROUPS
    GROUPS,DATA=groups,data
    torch.set_num_threads(1)


def batches(items,condition,seed):
    rng=np.random.default_rng(seed)
    edge_cache={}
    for start in range(0,len(items),64):
        ys,valid,chosen,edges,systems=[],[],[],[],[]
        offset=0
        for c,t in items[start:start+64]:
            record=DATA[c]
            y=record["windows"][t]
            keep=np.isfinite(y)
            pool=np.flatnonzero(keep.any(axis=1))
            masked=np.zeros(len(y),dtype=bool)
            masked[rng.choice(pool,max(1,int(np.ceil(.2*len(pool)))),replace=False)]=True
            ys.append(np.log1p(np.nan_to_num(y,nan=0)))
            valid.append(keep)
            chosen.append(masked)
            systems.extend([record["system"]]*len(y))
            pairs=[tuple(e) for e in record["edges"]]
            if condition=="edge_free":
                pairs=[]
            elif condition=="shuffled":
                if c not in edge_cache:edge_cache[c]=shuffle(pairs,seed+int(c[:8],16))[0]
                pairs=edge_cache[c]
            edges.extend((u+offset,v+offset) for u,v in pairs)
            offset+=len(y)
        y=torch.from_numpy(np.concatenate(ys))
        keep=torch.from_numpy(np.concatenate(valid))
        masked=torch.from_numpy(np.concatenate(chosen))
        x=torch.cat((y,keep.float()),dim=1)
        x[masked]=0
        yield x,torch.tensor(edges,dtype=torch.long).reshape(-1,2).T.contiguous(),y,keep & masked[:,None],np.array(systems)


def fit(job):
    name,cases=job
    lookup={g:i for i,g in enumerate(sorted({GROUPS[c] for c in cases}))}
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=1305)
             .split(cases,groups=[lookup[GROUPS[c]] for c in cases]))
    train=[(cases[i],s) for i in a for s in DATA[cases[i]]["windows"]]
    val=[(cases[i],s) for i in b for s in DATA[cases[i]]["windows"]]
    if len(train)<2048 or not val:raise ValueError(f"Insufficient actual windows in {name}: {len(train)}/{len(val)}")
    rng=np.random.default_rng(1305)
    train=[train[i] for i in rng.choice(len(train),2048,replace=False)]
    val=[val[i] for i in rng.choice(len(val),min(len(val),512),replace=False)]
    assert not {GROUPS[c] for c,_ in train}&{GROUPS[c] for c,_ in val}
    rows=[]
    best=(float("inf"),None,None)
    for seed in SEEDS:
        for cond in ("real","edge_free","shuffled"):
            torch.manual_seed(seed)
            model,decoder=Encoder(),nn.Linear(16,7)
            opt=torch.optim.AdamW([*model.parameters(),*decoder.parameters()],lr=.001,weight_decay=.001)
            for epoch in range(2):
                blind.phase.pilot.check_resources(blind.BASE)
                model.train()
                for x,e,y,m,_ in batches(train,cond,seed+epoch):
                    opt.zero_grad(set_to_none=True)
                    (decoder(model(x,e))[m]-y[m]).square().mean().backward()
                    opt.step()
            model.eval()
            sums=defaultdict(lambda:[0.,0])
            with torch.no_grad():
                for x,e,y,m,systems in batches(val,cond,seed+20000):
                    error=(decoder(model(x,e))-y).square()
                    for s in ("all","OB","SS","TT"):
                        keep=m if s=="all" else m & torch.from_numpy(systems==s)[:,None]
                        sums[s][0]+=float(error[keep].sum())
                        sums[s][1]+=int(keep.sum())
            for s,(e,n) in sums.items():
                rows.append(dict(fold=name,seed=seed,condition=cond,system=s,train_windows=len(train),
                                 val_windows=len(val),masked_values=n,mse=e/n if n else None))
            e,n=sums["all"]
            if cond=="real" and e/n<best[0]:
                best=(e/n,seed,{k:v.clone() for k,v in model.state_dict().items()})
    output=OUT/"pretrain"
    output.mkdir(exist_ok=True)
    torch.save(dict(mse=best[0],seed=best[1],state=best[2]),output/f"{name}.pt")
    print(name,flush=True)
    return rows


def main():
    p=OUT/"PREREG_PRETRAIN.md"
    assert subprocess.check_output(["git","show",f"HEAD:{p.as_posix()}"])==p.read_bytes()
    split=blind.PHASE/"SPLITS.json"
    assert blind.digest(split)==split.with_suffix(".sha256").read_text().strip()
    groups,data,scopes=load(blind.read(split)["folds"])
    rows=[]
    with ProcessPoolExecutor(max_workers=3,initializer=initialize,initargs=(groups,data)) as pool:
        for future in as_completed([pool.submit(fit,job) for job in scopes]):rows.extend(future.result())
    with (OUT/"PRETRAIN_RESULTS.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:(r["fold"],r["seed"],r["condition"],r["system"])))


if __name__=="__main__":
    main()
