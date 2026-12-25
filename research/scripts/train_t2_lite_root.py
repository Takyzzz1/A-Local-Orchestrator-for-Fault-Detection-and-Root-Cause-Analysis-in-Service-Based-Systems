"""Train and freeze a fixed tier-A GATv2 root ranker on eligible T2-LITE dev only."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from datetime import datetime, time, timedelta, timezone

import numpy as np
import torch
from torch import nn

from logrca.training.cohort_gatv2 import GATv2Config, GATv2SnapshotHead
from logrca.training.gnn1_dynamic_entity import EntityFrame

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"runs/rebuild/phase4x"
DATA=ROOT/"results/logrca-t2-primary"
OUT=RUN/"T2_models"
CONFIG=GATv2Config(hidden=8,heads=2,layers=2,dropout=0.0)


def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(split):
    selected=[]
    for line in (RUN/"T2_PRIMARY_LEDGER.jsonl").read_text().splitlines():
        evidence=json.loads(line)
        if evidence["split"]!=split or not evidence["eligible"]:
            continue
        path=DATA/split/(evidence["incident_id"]+".json")
        if h(path)!=evidence["sha256"]:
            raise ValueError("Bundle hash mismatch")
        r=json.loads(path.read_text())
        if r["split"]!=split or r["family"]!=evidence["family"]:
            raise ValueError("Ledger key mismatch")
        selected.append(r)
    return selected


def tensors(records):
    x,edges,ys,priors=[],[],[],[]
    for i,row in enumerate(records):
        g=row["topology"]
        ids=sorted({uid for e in g["edges"] for uid in (e["source"],e["target"])})
        if len(ids)!=3 or row["root_uid"] not in ids:
            raise ValueError("Expected exact three-node candidate graph")
        if g["available_at"]>row["prediction_cutoff"]:
            raise ValueError("Topology crosses feature cutoff")
        x.extend([[float(uid==g["client"]),1.] for uid in ids])
        edges.extend((3*i+ids.index(e["source"]),3*i+ids.index(e["target"])) for e in g["edges"])
        ys.append(ids.index(row["root_uid"]))
        backend={e["target"] for e in g["edges"] if e["relation"]=="routes_to"}
        priors.append(ids.index(next(iter(backend))) if len(backend)==1 else -1)
    frames=(EntityFrame(torch.tensor(x),torch.tensor(edges).T.contiguous(),torch.arange(len(x))),)
    return frames,torch.tensor(ys),np.asarray(priors)


def fit(records,seed,edge_free):
    torch.manual_seed(seed)
    frames,y,_=tensors(records)
    model=GATv2SnapshotHead(2,1,CONFIG)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    for _ in range(60):
        optimizer.zero_grad()
        pred=model(frames,remove_edges=edge_free).reshape(-1,3)
        nn.functional.cross_entropy(pred,y).backward()
        optimizer.step()
    return model.eval()


def score(records,models,edge_free=False):
    frames,y,prior=tensors(records)
    with torch.inference_mode():
        pred=torch.stack([m(frames,remove_edges=edge_free).reshape(-1,3) for m in models]).mean(0)
    ranks=(pred.argsort(1,descending=True)==y[:,None]).nonzero()[:,1]
    unique=(pred==pred.max(1,keepdim=True).values).sum(1)==1
    return {"n":len(records),"gatv2_hit_at_1_unique":float(((ranks==0)&unique).float().mean()),
            "gatv2_hit_at_3":1.0,"conditional_endpoint_prior_hit_at_1":float((prior==y.numpy()).mean())}


def evaluate_once(legacy_fallback=False):
    now=datetime.now(timezone(timedelta(hours=7)))
    start, stop = (time(14,30), time(15,30)) if legacy_fallback else (time(15,30), time(16,30))
    if legacy_fallback and (not (RUN/"T2_V2_CANCELLED.json").exists() or
                            not (RUN/"holdout/metrics.json").exists()):
        raise RuntimeError("Fallback requires V2 cancellation and completed legacy holdout scoring")
    if now.date().isoformat()!="2026-12-05" or not start<=now.time()<stop:
        raise RuntimeError("T2 payload stays sealed outside its authorized T3 window")
    proof=json.loads((RUN/("T2_V3_FALLBACK_PROOF.json" if legacy_fallback else "T2_PASSED_1200.json")).read_text())
    if proof["verified_eligible"]<100 or proof["ledger_sha256"]!=h(RUN/"T2_PRIMARY_LEDGER.jsonl"):
        raise ValueError("T2 gate or sealed ledger mismatch")
    m=json.loads((OUT/"metrics.json").read_text())
    if m["ledger_sha256"]!=proof["ledger_sha256"]:
        raise ValueError("Frozen model ledger mismatch")
    models=[]
    for n,expected in sorted(m["checkpoint_hashes"].items()):
        path=OUT/n
        if h(path)!=expected:
            raise ValueError("Model checksum mismatch")
        model=GATv2SnapshotHead(2,1,CONFIG)
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        models.append(model.eval())
    with (OUT/"SEALED_OPENED.json").open("x",encoding="utf-8") as f:
        json.dump({"time":now.isoformat(),"model_manifest_sha256":h(OUT/"metrics.json")},f)
    data=rows("sealed")
    metrics=score(data,models)
    (OUT/"sealed_metrics.json").write_bytes((json.dumps({"graph_provenance":"tier-A",**metrics},indent=2)+"\n").encode())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--evaluate-once",action="store_true")
    parser.add_argument("--legacy-fallback",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.evaluate_once:
        evaluate_once(args.legacy_fallback)
        return
    data=rows("dev")
    families=sorted({r["family"] for r in data})
    if len(families)<2:
        raise ValueError("At least two development families required")
    if OUT.exists():
        raise FileExistsError(OUT)
    seeds=(1305,1306,1307)
    folds=[]
    for family in families:
        train=[r for r in data if r["family"]!=family]
        test=[r for r in data if r["family"]==family]
        folds.append({"held_family":family,"graph":score(test,[fit(train,s,False) for s in seeds]),
                       "edge_free":score(test,[fit(train,s,True) for s in seeds],True)})
    OUT.mkdir()
    hashes={}
    for s in seeds:
        p=OUT/f"gnn2-{s}.pt"
        torch.save(fit(data,s,False).state_dict(),p)
        hashes[p.name]=h(p)
    result={"graph_provenance":"tier-A; isolated synthetic fixture", "scope":"dev family LOFO; fixed diagnostic only",
            "candidate_count":3,"rows":len(data),"folds":folds,"checkpoint_hashes":hashes,"config":vars(CONFIG),
            "collector_sha256":h(ROOT/"scripts/collect_t2_lite_single_node.py"),
            "ledger_sha256":h(RUN/"T2_PRIMARY_LEDGER.jsonl"),
            "gnnp":{"status":"NOT RUN","observed_client_impact_counts":dict(Counter(r["impact"]["value"] for r in data)),
                    "reason":"Only one node has a measured outcome per incident; other nodes are unscored. No supported multi-node propagation ranking."},
            "gnn3":{"status":"NOT RUN","reason":"No reviewed action targets or independent outcome-ranked action inventory."},
            "limitations":"One three-node graph topology and a single backend root role across all development families. Hit@3 is trivial. Prior is the unique EndpointSlice backend; ties abstain in GATv2 Hit@1."}
    (OUT/"metrics.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
