"""Exploratory A3: three-family V4 GATv2 with supervised-support masks."""

import argparse
import json
import shutil
import time
from collections import Counter
from datetime import time as at
from pathlib import Path

import numpy as np
import psutil
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from collect_t2_v2 import DATA, OUT, now, sha, write_json
from train_t2_v2 import CONFIG, MODES, SEEDS, reachable
from logrca.training.cohort_gatv2 import GATv2SnapshotHead
from logrca.training.gnn1_dynamic_entity import EntityFrame

RUN=OUT/"A3"
POLICY=OUT.parent/"preregistered_amendment_A3.json"
LEDGER=OUT/"T2_V2_LEDGER.jsonl"
TASKS=("fault","root","impact")
METHODS=("P0","P2","P3")
STANDALONE=("fault","root","impact")


def check_resources():
    if psutil.virtual_memory().available<3_000_000_000 or shutil.disk_usage(OUT).free<6_000_000_000:
        raise RuntimeError("RAM or disk resource floor reached")


def digest(p):
    return sha(p.read_bytes())


def policy():
    expected=(POLICY.parent/"PREREGISTERED_AMENDMENT_A3_SHA256.txt").read_text().split()[0]
    if digest(POLICY)!=expected:
        raise ValueError("A3 protocol hash mismatch")
    a=json.loads(POLICY.read_text())
    if a["ledger_sha256"]!=digest(LEDGER) or a["preregistered_v4_sha256"]!=digest(POLICY.parent/"preregistered-v4.json"):
        raise ValueError("Locked dataset changed")
    return expected


def records(split):
    manifests=set()
    for name in ("T2_V2_CLUSTER_MANIFEST","T2_V2_RESUME_CLUSTER_MANIFEST"):
        h=digest(OUT/(name+".json"))
        if h!=(OUT/(name+".sha256")).read_text().split()[0]:
            raise ValueError("Cluster manifest hash mismatch")
        manifests.add(h)
    lines=[]
    seen=set()
    for line in LEDGER.read_text().splitlines():
        ix=json.loads(line)
        if ix["split"]!=split:
            continue
        p=DATA/split/(ix["id"]+".json")
        b=p.read_bytes()
        if sha(b)!=ix["sha256"] or ix["id"] in seen:
            raise ValueError("Bundle hash or identity mismatch")
        row=json.loads(b)
        if (row["incident_id"],row["family"],row["split"])!=(ix["id"],ix["family"],split) or row["cluster_manifest_sha256"] not in manifests:
            raise ValueError("Bundle provenance mismatch")
        seen.add(ix["id"])
        lines.append(row)
    return lines


def build(rows,mode="graph",oracle=False):
    x,edges,ys,root_ref,bfs=[],[],[],[],[]
    for i,r in enumerate(rows):
        candidates,down=sorted(r["candidates"]),sorted(r["downstream"])
        ids=candidates+down
        slots={uid:j for j,uid in enumerate(ids)}
        root=r["root_uid"]
        raw=[(e["source"],e["target"]) for e in r["dependency_edges"]]
        links=[(slots[a],slots[b]) for a,b in raw]
        if len(ids)!=7 or r["edges_available_at"]>r["prediction_cutoff"]:
            raise ValueError("Invalid V4 graph or cutoff")
        if mode=="shuffled":
            rnd=np.random.default_rng(int(sha(r["incident_id"].encode())[:8],16))
            perm=np.r_[rnd.permutation(3),3+rnd.permutation(4)]
            links=[(int(perm[a]),int(perm[b])) for a,b in links]
        sym=r["symptoms"][0]["nodes"]
        pre=r["baseline"][-1]["nodes"]
        if max(v["available_at"] for v in sym.values())>r["prediction_cutoff"] or any(
            v["degraded"] for v in pre.values()
        ):
            raise ValueError("Invalid phase observation")
        distance=reachable(raw,root)
        for phase,obs in enumerate((pre,sym)):
            offset=14*i+7*phase
            for uid in ids:
                value=(float(uid==root and phase) if oracle else float(obs.get(uid,{}).get("degraded",0)))
                x.append([float(uid in candidates),float(uid in down),value])
            edges.extend((offset+a,offset+b) for s,t in links for a,b in ((s,t),(t,s)))
        ys.append((candidates.index(root),[r["impact_by_uid"][uid] for uid in down]))
        root_ref.append(candidates.index(r["candidates"][0]))
        bfs.append([.5**distance[n] if n in distance else 0. for n in down])
    n=len(rows)
    allnodes=torch.arange(n*14)
    frames=(EntityFrame(torch.tensor(x),torch.tensor(edges).T.contiguous(),allnodes),)
    y={"fault":torch.tensor([[0.,1.]]*n),
       "root":torch.tensor([a for a,b in ys]),
       "impact":torch.tensor([b for a,b in ys],dtype=torch.float32)}
    return frames,y,{"root":np.asarray(root_ref),"impact":np.asarray(bfs)}


def unpack(z,task):
    if task=="fault":
        return z.mean(dim=2)
    if task=="root":
        return z[:,1,:3]
    return z[:,1,3:]


def losses(scores,y,tasks):
    return torch.stack([(nn.functional.cross_entropy(scores[k],y[k].long()) if k=="root" else
                        nn.functional.binary_cross_entropy_with_logits(scores[k],y[k])) for k in tasks]).mean()


def make(task_count):
    return GATv2SnapshotHead(3,task_count,CONFIG)


def base_output(model,frames,tasks,mode):
    z=model(frames,remove_edges=mode=="edge_free").reshape(-1,2,7,len(tasks))
    return {task:unpack(z[:,:,:,i],task) for i,task in enumerate(tasks)}


def fit_graph(frames,y,tasks,seed,mode):
    check_resources()
    torch.manual_seed(seed)
    model=make(len(tasks))
    optim=torch.optim.AdamW(model.parameters(),lr=.012)
    for _ in range(55):
        optim.zero_grad()
        loss=losses(base_output(model,frames,tasks,mode),y,tasks)
        loss.backward()
        optim.step()
    return model.eval()


def train_p0(rows,seed):
    x,y,_=build(rows)
    return {task:fit_graph(x,y,(task,),seed,"graph") for task in TASKS}


def out_p0(ms,frames):
    return {task:base_output(ms[task],frames,(task,),"graph")[task] for task in TASKS}


def meta_input(output):
    return torch.cat([output[k] for k in TASKS],dim=1)


def meta_scores(model,x):
    z=model(x)
    return {"fault":z[:,:2],"root":z[:,2:5],"impact":z[:,5:]}


def fit_fusion(rows,seed):
    families=sorted({r["family"] for r in rows})
    if len(families)<2:
        raise ValueError("Fusion requires at least two fitting families")
    meta=torch.empty((len(rows),9))
    for f in families:
        fit=[r for r in rows if r["family"]!=f]
        indices=[i for i,r in enumerate(rows) if r["family"]==f]
        models=train_p0(fit,seed)
        x,_,_=build([rows[i] for i in indices])
        with torch.no_grad():
            meta[indices]=meta_input(out_p0(models,x))
    _,y,_=build(rows)
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(9,16),nn.ELU(),nn.Linear(16,9))
    opt=torch.optim.AdamW(net.parameters(),lr=.012)
    for _ in range(55):
        opt.zero_grad()
        loss=losses(meta_scores(net,meta),y,TASKS)
        loss.backward()
        opt.step()
    return train_p0(rows,seed),net.eval()


def ensemble(outputs):
    return {key:torch.stack([item[key] for item in outputs]).mean(0).detach().numpy()
            for key in outputs[0]}


def rank_metrics(y,out):
    ranks=[]
    top=[]
    for c,z in zip(y,out):
        same=int(np.sum(z==z[c]))
        ahead=int(np.sum(z>z[c]))
        ranks.append(sum(1/k for k in range(ahead+1,ahead+same+1))/same)
        top.append(int(ahead==0 and same==1))
    return {"Hit@1":float(np.mean(top)),"MRR":float(np.mean(ranks)),
            "tie_handling":"Hit@1 requires unique top; MRR averages positions within each tie."}


def metrics(task,y,s):
    if task=="root":
        return rank_metrics(y,s)
    if task=="fault":
        return {"ROC_AUC":float(roc_auc_score(y.ravel(),s.ravel()))}
    base=float(y.mean())
    ap=float(average_precision_score(y.ravel(),s.ravel()))
    return {"AP":ap,"AP_lift":ap/base,"prevalence":base,"positives":int(y.sum())}


def compare(task,truth,outputs,groups):
    names={"root":("Hit@1","MRR"),"fault":("ROC_AUC",),"impact":("AP",)}[task]
    primary=next(iter(outputs))
    families=[np.flatnonzero(groups==k) for k in sorted(set(groups))]
    rng=np.random.default_rng(1305)
    # With 3 clusters there are only ten possible bootstrap multiplicity patterns.
    draws=Counter(tuple(np.bincount(rng.integers(3,size=3),minlength=3)) for _ in range(2000))
    evidence={n:{k:[] for k in names} for n in outputs if n!=primary}
    for counts,freq in draws.items():
        idx=np.concatenate([f for k,f in enumerate(families) for _ in range(counts[k])])
        ref=metrics(task,truth[idx],outputs[primary][idx])
        for name,values in outputs.items():
            if name==primary:
                continue
            m=metrics(task,truth[idx],values[idx])
            for key in names:
                evidence[name][key].extend([ref[key]-m[key]]*freq)
    return {"point":{k:metrics(task,truth,v) for k,v in outputs.items()},
            "paired_"+primary+"_minus":{n:{k:np.quantile(v,[.025,.975]).tolist() for k,v in e.items()}
                                      for n,e in evidence.items()}}


def torchsave(name,obj):
    p=RUN/name
    torch.save(obj,p)
    return digest(p)


def train():
    check_resources()
    a=policy()
    if RUN.exists():
        raise FileExistsError(RUN)
    data=records("dev")
    groups=np.array([r["family"] for r in data])
    fam=sorted(set(groups))
    if len(fam)!=3 or len(data)!=108:
        raise ValueError("Expected exactly 108 dev incidents in 3 families")
    RUN.mkdir()
    _,y0,ref=build(data)
    y={k:v.numpy() for k,v in y0.items()}
    stand={task:{m:np.empty_like(y[task],shape=((len(data),3) if task=="root" else y[task].shape),
                                dtype=float) for m in MODES} for task in TASKS}
    method={task:{m:np.empty_like(stand[task]["graph"]) for m in METHODS} for task in TASKS}
    for family in fam:
        train_rows=[r for r in data if r["family"]!=family]
        test_idx=np.flatnonzero(groups==family)
        test_rows=[data[i] for i in test_idx]
        train_x,train_y,_=build(train_rows)
        test_x,_,_=build(test_rows)
        model_cache=[]
        with torch.enable_grad():
            for seed in SEEDS:
                p0=train_p0(train_rows,seed)
                p2=fit_graph(train_x,train_y,TASKS,seed,"graph")
                p3=fit_fusion(train_rows,seed)
                model_cache.append((p0,p2,p3))
        with torch.no_grad():
            for j,model in enumerate(METHODS):
                if model=="P0":
                    q=ensemble([out_p0(c[0],test_x) for c in model_cache])
                elif model=="P2":
                    q=ensemble([base_output(c[1],test_x,TASKS,"graph") for c in model_cache])
                else:
                    q=ensemble([meta_scores(c[2][1],meta_input(out_p0(c[2][0],test_x))) for c in model_cache])
                for task in TASKS:
                    method[task][model][test_idx]=q[task]
        for task in STANDALONE:
            for mode in MODES:
                if task!="impact" and mode=="graph":
                    stand[task][mode][test_idx]=method[task]["P0"][test_idx]
                    continue
                x0,yt,_=build(train_rows,mode,oracle=(task=="impact"))
                x1,_,_=build(test_rows,mode,oracle=(task=="impact"))
                fitted=[fit_graph(x0,yt,(task,),seed,mode) for seed in SEEDS]
                with torch.no_grad():
                    stand[task][mode][test_idx]=ensemble([base_output(m,x1,(task,),mode) for m in fitted])[task]
        print("Completed outer LOFO",family,flush=True)
    stand["root"]["conditional_prior"]=np.eye(3)[ref["root"]]
    stand["impact"]["BFS_diffusion"]=ref["impact"]
    report={"scope":"exploratory A3; original >=4 dev-family gate not met; 3 outer folds, wide/unstable intervals",
            "a3_sha256":a,"ledger_sha256":digest(LEDGER),"families":dict(Counter(groups)),
            "seeds":SEEDS,"rounds_per_tool":1,"kind":"NOT RUN: all seven graph vertices per incident are Kubernetes Pods",
            "gnn3":"NOT RUN: no action outcomes",
            "label_inventory":{"incident_rows":len(data),"kind_records_pod_only":7*len(data),
              "fault_phase_rows":2*len(data),"fault_positive_rows":len(data),
              "verified_root_rows":len(data),"impact_nodes":4*len(data),"positive_impact_nodes":int(y["impact"].sum())},
            "root_uniform_random":{"Hit@1":1/3,"MRR":(1+1/2+1/3)/3},
            "standalone":{k:compare(k,y[k],v,groups) for k,v in stand.items()},
            "main_comparison":{k:compare(k,y[k],v,groups) for k,v in method.items()},
            "checkpoint_hashes":{}}
    graph,yf,_=build(data)
    oracle,_,_=build(data,oracle=True)
    for seed in SEEDS:
        base=train_p0(data,seed)
        common=fit_graph(graph,yf,TASKS,seed,"graph")
        ff,net=fit_fusion(data,seed)
        impact=fit_graph(oracle,yf,("impact",),seed,"graph")
        name=f"seed-{seed}.pt"
        report["checkpoint_hashes"][name]=torchsave(name,{"P0":{k:v.state_dict() for k,v in base.items()},
            "P2":common.state_dict(),"P3_base":{k:v.state_dict() for k,v in ff.items()},"P3_fusion":net.state_dict(),
            "oracle_impact":impact.state_dict()})
    write_json(RUN/"metrics.json",report)
    print(json.dumps(report,indent=2))


def window():
    t=now()
    if t.date().isoformat()!="2026-12-05" or not at(14,30)<=t.time()<at(15,30):
        raise RuntimeError("T3 V4 gate only at 14:30?15:30 Vietnam time")


def evaluate_once():
    window()
    check_resources()
    if (RUN/"OPENED.json").exists() or (RUN/"FREEZE.json").exists():
        raise FileExistsError("V4 freeze/open already claimed; manual provenance review required")
    a=policy()
    path=RUN/"metrics.json"
    m=json.loads(path.read_text())
    if m["a3_sha256"]!=a or m["ledger_sha256"]!=digest(LEDGER):
        raise ValueError("V4 dataset or protocol changed")
    states=[]
    for name,expected in m["checkpoint_hashes"].items():
        if digest(RUN/name)!=expected:
            raise ValueError("V4 checkpoint verification failed")
        states.append(torch.load(RUN/name,map_location="cpu",weights_only=True))
    freeze={"frozen_at":now().isoformat(),"a3_sha256":a,"ledger_sha256":digest(LEDGER),
            "configuration":{"architecture":vars(CONFIG),"methods":METHODS,"seeds":SEEDS,"epochs":55},
            "evaluator_sha256":digest(Path(__file__)),"development_report_sha256":digest(path),
            "checkpoint_hashes":m["checkpoint_hashes"]}
    with (RUN/"FREEZE.json").open("x",encoding="utf-8") as f:
        json.dump(freeze,f,indent=2)
    with (RUN/"OPENED.json").open("x",encoding="utf-8") as f:
        json.dump({"opened_at":now().isoformat(),"freeze_sha256":digest(RUN/"FREEZE.json")},f)
        f.flush()
    rows=records("sealed")
    x,y,ref=build(rows)
    oracle,_,_=build(rows,oracle=True)
    outputs={k:[] for k in METHODS}
    op=[]
    with torch.no_grad():
        for stash in states:
            for method in METHODS:
                if method=="P2":
                    model=make(3)
                    model.load_state_dict(stash[method])
                    outputs[method].append(base_output(model.eval(),x,TASKS,"graph"))
                else:
                    group={}
                    for k,v in stash["P0" if method=="P0" else "P3_base"].items():
                        group[k]=make(1)
                        group[k].load_state_dict(v)
                        group[k].eval()
                    scores=out_p0(group,x)
                    if method=="P3":
                        net=nn.Sequential(nn.Linear(9,16),nn.ELU(),nn.Linear(16,9))
                        net.load_state_dict(stash["P3_fusion"])
                        scores=meta_scores(net.eval(),meta_input(scores))
                    outputs[method].append(scores)
            q=make(1)
            q.load_state_dict(stash["oracle_impact"])
            op.append(base_output(q.eval(),oracle,("impact",),"graph"))
    result={k:{t:metrics(t,y[t].numpy(),v) for t,v in ensemble(pred).items()} for k,pred in outputs.items()}
    result["root_conditional_prior"]=metrics("root",y["root"].numpy(),np.eye(3)[ref["root"]])
    result["oracle_impact"]=metrics("impact",y["impact"].numpy(),ensemble(op)["impact"])
    result["oracle_impact_BFS"]=metrics("impact",y["impact"].numpy(),ref["impact"])
    write_json(RUN/"holdout_metrics.json",{"rows":len(rows),"families":dict(Counter(r["family"] for r in rows)),
                 "scope":"exploratory; 3 held families","metrics":result})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--evaluate-once",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.evaluate_once:
        evaluate_once()
    else:
        while now().time()<at(11,15):
            time.sleep(3)
        train()

if __name__=="__main__":
    main()
