"""Family-LOFO GATv2 root and oracle-root impact diagnostics for T2-V2."""

import argparse
import json
from collections import Counter, deque
from datetime import time as at
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from collect_t2_v2 import DATA, OUT, now, sha, write_json
from logrca.training.cohort_gatv2 import GATv2Config, GATv2SnapshotHead
from logrca.training.gnn1_dynamic_entity import EntityFrame

LABELS=OUT/"T2_V2_LEDGER.jsonl"
MODELS=OUT/"T2_V2_MODELS"
SEEDS=(1305,1306,1307)
CONFIG=GATv2Config(hidden=12,heads=2,layers=2,dropout=0)
MODES=("graph","edge_free","shuffled")


def records(split):
    policy=OUT.parent/"preregistered-v4.json"
    policy_hash=sha(policy.read_bytes())
    if policy_hash!=(OUT.parent/"PREREGISTERED_V4_SHA256.txt").read_text().split()[0]:
        raise ValueError("V4 protocol hash mismatch")
    manifest=OUT/"T2_V2_CLUSTER_MANIFEST.json"
    manifest_hash=sha(manifest.read_bytes())
    if manifest_hash!=(OUT/"T2_V2_CLUSTER_MANIFEST.sha256").read_text().split()[0]:
        raise ValueError("V4 cluster manifest hash mismatch")
    result=[]
    for line in LABELS.read_text().splitlines():
        index=json.loads(line)
        if index["split"]!=split:
            continue
        p=DATA/split/(index["id"]+".json")
        raw=p.read_bytes()
        if sha(raw)!=index["sha256"]:
            raise ValueError("Bundle checksum mismatch")
        row=json.loads(raw)
        if row["incident_id"]!=index["id"] or row["family"]!=index["family"] or row["split"]!=split:
            raise ValueError("Ledger identity mismatch")
        if row["policy_sha256"]!=policy_hash or row["cluster_manifest_sha256"]!=manifest_hash:
            raise ValueError("Bundle lineage mismatch")
        result.append(row)
    return result


def reachable(edges, root):
    graph={}
    for a,b in edges:
        graph.setdefault(a,[]).append(b)
    queue=deque([root])
    dist={root:0}
    while queue:
        a=queue.popleft()
        for b in graph.get(a,[]):
            if b not in dist:
                dist[b]=dist[a]+1
                queue.append(b)
    return dist


def tensors(rows, task, mode):
    x,edges,targets,y,ref=[],[],[],[],[]
    for i,row in enumerate(rows):
        if row["edges_available_at"]>row["prediction_cutoff"]:
            raise ValueError("Late dependency graph")
        candidates=sorted(row["candidates"])
        downstream=sorted(row["downstream"])
        root=row["root_uid"]
        uid=candidates+downstream
        by_uid={n:k for k,n in enumerate(uid)}
        raw=[(edge["source"],edge["target"]) for edge in row["dependency_edges"]]
        links=[(by_uid[a],by_uid[b]) for a,b in raw]
        if task=="root":
            symptoms=row["symptoms"][0]["nodes"]
            if any(v["available_at"]>row["prediction_cutoff"] for v in symptoms.values()):
                raise ValueError("Late symptom")
            x.extend([[float(n in candidates),float(n in symptoms),float(symptoms.get(n,{}).get("degraded",0))]
                      for n in uid])
            links=[(b,a) for a,b in links]
            targets.extend(range(7*i,7*i+3))
            y.append(candidates.index(root))
            # The balanced preregistered conditional prior selects a graph/slot index
            # without using symptoms. No candidate UID enters the feature matrix.
            ref.append(int(row["candidates"][0]==root))
        else:
            x.extend([[float(n in candidates),float(n in downstream),float(n==root)] for n in uid])
            targets.extend(range(7*i+3,7*i+7))
            y.append([row["impact_by_uid"][n] for n in downstream])
            dist=reachable(raw,root)
            ref.append([.5**dist[n] if n in dist else 0. for n in downstream])
        if mode=="shuffled":
            rng=np.random.default_rng(int(sha(row["incident_id"].encode())[:8],16))
            perm=np.r_[rng.permutation(3),3+rng.permutation(4)]
            links=[(int(perm[a]),int(perm[b])) for a,b in links]
        edges.extend((7*i+a,7*i+b) for a,b in links)
    batch=(EntityFrame(torch.tensor(x),torch.tensor(edges,dtype=torch.long).T.contiguous(),torch.tensor(targets)),)
    return batch,torch.tensor(y),np.asarray(ref)


def fit(frames,y,task,seed,mode):
    torch.manual_seed(seed)
    model=GATv2SnapshotHead(3,1,CONFIG)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.012)
    width=3 if task=="root" else 4
    for _ in range(55):
        optimizer.zero_grad()
        score=model(frames,remove_edges=mode=="edge_free").reshape(-1,width)
        loss=(nn.functional.cross_entropy(score,y.long()) if task=="root" else
              nn.functional.binary_cross_entropy_with_logits(score,y.float()))
        loss.backward()
        optimizer.step()
    return model.eval()


def predict(batch,models,task,mode):
    width=3 if task=="root" else 4
    with torch.inference_mode():
        return torch.stack([m(batch,remove_edges=mode=="edge_free").reshape(-1,width)
                            for m in models]).mean(0).numpy()


def measure(task,y,score,ref,idx):
    if task=="root":
        a=score[idx]
        unique=(a==a.max(1,keepdims=True)).sum(1)==1
        return {"hit_at_1":float(np.mean((a.argmax(1)==y[idx]) & unique)),
                "hit_at_3":1.0,"conditional_prior":float(ref[idx].mean())}
    z=y[idx].ravel()
    return {"ap":float(average_precision_score(z,score[idx].ravel())),
            "bfs_diffusion_ap":float(average_precision_score(z,ref[idx].ravel())),
            "prevalence":float(z.mean())}


def experiment(rows,task):
    families=np.array([r["family"] for r in rows])
    unique=sorted(set(families))
    if len(unique)<3:
        raise ValueError("Three development families are required for this diagnostic")
    y=ref=None
    results={}
    for mode in MODES:
        pred=np.full((len(rows),3 if task=="root" else 4),np.nan)
        _,label,ref=tensors(rows,task,mode)
        y=label.numpy()
        for family in unique:
            fit_idx=np.flatnonzero(families!=family)
            held_idx=np.flatnonzero(families==family)
            train,l,_=tensors([rows[i] for i in fit_idx],task,mode)
            test,_,_=tensors([rows[i] for i in held_idx],task,mode)
            pred[held_idx]=predict(test,[fit(train,l,task,s,mode) for s in SEEDS],task,mode)
        results[mode]=pred
    metric="hit_at_1" if task=="root" else "ap"
    comparison="conditional_prior" if task=="root" else "bfs_diffusion_ap"
    blocks=[np.flatnonzero(families==f) for f in unique]
    rng=np.random.default_rng(1305)
    point={k:measure(task,y,v,ref,np.arange(len(rows))) for k,v in results.items()}
    deltas={m:[] for m in (*MODES[1:],"reference")}
    for _ in range(2000):
        idx=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        main=measure(task,y,results["graph"],ref,idx)
        for mode in MODES[1:]:
            deltas[mode].append(main[metric]-measure(task,y,results[mode],ref,idx)[metric])
        deltas["reference"].append(main[metric]-main[comparison])
    scores={m:np.quantile(v,[.025,.975]).tolist() for m,v in deltas.items()}
    batch,truth,_=tensors(rows,task,"graph")
    frozen={}
    for seed in SEEDS:
        path=MODELS/f"{task}-{seed}.pt"
        torch.save(fit(batch,truth,task,seed,"graph").state_dict(),path)
        frozen[path.name]=sha(path.read_bytes())
    return {"point":point,"paired_family_delta_ci95":scores,"checkpoint_sha256":frozen,
            "families":unique,"rows":len(rows)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-once",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.evaluate_once:
        when=now()
        if when.date().isoformat()!="2026-12-05" or not at(15,30)<=when.time()<at(16,30) or not (OUT/"T2_V2_READY.json").exists() or not (OUT/"T2_PASSED_1200.json").exists():
            raise RuntimeError("V4 holdout gate unavailable")
        m=json.loads((MODELS/"metrics.json").read_text())
        if m["ledger_sha256"]!=sha(LABELS.read_bytes()):
            raise ValueError("Sealed ledger changed")
        models={}
        for task in ("root","impact"):
            models[task]=[]
            for path,digest in m[task]["checkpoint_sha256"].items():
                q=MODELS/path
                if sha(q.read_bytes())!=digest:
                    raise ValueError("Frozen checkpoint changed")
                model=GATv2SnapshotHead(3,1,CONFIG)
                model.load_state_dict(torch.load(q,map_location="cpu",weights_only=True))
                models[task].append(model.eval())
        with (MODELS/"V4_OPENED.json").open("x",encoding="utf-8") as f:
            json.dump({"time":when.isoformat(),"model_manifest_sha256":sha((MODELS/"metrics.json").read_bytes())},f)
        data=records("sealed")
        report={}
        for task,ms in models.items():
            frames,y,ref=tensors(data,task,"graph")
            report[task]=measure(task,y.numpy(),predict(frames,ms,task,"graph"),ref,np.arange(len(data)))
        write_json(MODELS/"holdout_metrics.json",{"tier":"tier-A synthetic fixture","rows":len(data),**report})
        return
    data=records("dev")
    counts=Counter(r["family"] for r in data)
    if len(counts)<3 or len(data)<100:
        raise ValueError("Need at least 100 development incidents across three families")
    MODELS.mkdir()
    report={"graph_provenance":"tier-A; controlled one-node fixture","seeds":SEEDS,
            "ledger_sha256":sha(LABELS.read_bytes()),"protocol":"family LOFO, fixed one-round GATv2",
            "root_counts_by_candidate_slot":{f:dict(Counter(r["candidates"].index(r["root_uid"]) for r in data if r["family"]==f))
                                             for f in counts},
            "root":experiment(data,"root"),"impact":experiment(data,"impact"),
            "impact_scope":"oracle injected root supplied to graph and BFS equally; pre-cutoff symptoms excluded from impact inputs",
            "gnn3":"NOT RUN: no outcome-measured multi-action replay ledger"}
    write_json(MODELS/"metrics.json",report)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
