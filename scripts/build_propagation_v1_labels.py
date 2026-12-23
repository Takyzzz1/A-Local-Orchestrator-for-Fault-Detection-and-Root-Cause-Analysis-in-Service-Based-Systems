"""Development-only, cutoff-safe measured deterioration labels for sandbox nodes."""
import hashlib
import json
import math
import shutil
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from independent_v1_data import development
from relation_type_v1_data import replay
from split_v2_sprint_common import RUNS, family, key

OUT=Path("runs/propagation-v1")
THRESHOLDS=(2,3,4)

def stable(values):
    center=np.median(values)
    scale=max(.05,1.4826*np.median(abs(values-center)))
    return float(center),float(scale),float(max(abs(values-center)))

def valid_samples(windows):
    output=defaultdict(dict)
    for i,w in enumerate(windows):
        for uid,row in w["telemetry_by_entity"].items():
            if not row["observed_at"]<=row["available_at"]<w["cutoff"]:
                continue
            for metric,value in row["feature_values"].items():
                if isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value) and value>=0:
                    output[uid,metric][i]=(row["observed_at"],math.log1p(value))
    return output

def onset(base,post,k):
    m,s,natural=stable(base)
    z=abs(post-m)
    hit=(z>k*s)&(z>natural)
    runs=np.flatnonzero(hit[:-1]&hit[1:])
    return int(runs[0]) if len(runs) else None

def ref(row):
    return (row["source_bundle"],row["source_file"],row["group_id"])

def load_oof():
    source=RUNS/"independent-v1/gnn2"
    data=json.loads((source/"lineage.json").read_text())
    with np.load(source/"leave-family-out-oof.npz",allow_pickle=False) as a:
        scores=a["gatv2"].mean(0)
        pos=a["indices"]
    lookup={}
    for i,s in zip(pos,scores,strict=True):
        e=data["entries"][int(i)]
        ids=e["candidate_ids"]
        k=(e["bundle"],e["group"],e["target"],float(e["prediction_time"]))
        lookup[k]=(ids[int(s[:len(ids)].argmax())],e["cutoff"])
    return lookup

def main():
    if shutil.disk_usage(Path.cwd()).free<3_000_000_000:
        raise RuntimeError("DISK_STOP")
    rows,_,_=development()
    observed,metadata,_,_,_=replay()
    raw=defaultdict(list)
    for i,(x,y) in enumerate(rows):
        assert x["target_entity_id"]==observed[i].record["target_entity_id"]
        raw[ref(x)].append(i)
    oof=load_oof()
    count=Counter(available_incidents=len(raw))
    cases=[]
    for identity,ids in raw.items():
        faults=[i for i in ids if rows[i][1]["proposed_label"]=="fault"]
        roots={rows[i][0]["target_entity_id"] for i in faults}
        if len(roots)!=1:
            count["ambiguous_or_missing_root"]+=1
            continue
        root=next(iter(roots))
        j=min(faults,key=lambda i:rows[i][0]["prediction_time"])
        fault=rows[j][0]
        normal=[i for i in ids if rows[i][0]["target_entity_id"]==root and
                "normal" in rows[i][1]["label_pointer"] or i in ids and rows[i][0]["target_entity_id"]==root and
                "baseline" in rows[i][1]["label_pointer"]]
        normal=[i for i in normal if rows[i][0]["windows"][-1]["cutoff"]<fault["windows"][0]["cutoff"]]
        if not normal:
            count["missing_earlier_baseline"]+=1
            continue
        i=max(normal,key=lambda i:rows[i][0]["windows"][-1]["cutoff"])
        prior=rows[i][0]
        before,after=valid_samples(prior["windows"]),valid_samples(fault["windows"])
        cutoff=prior["windows"][-1]["cutoff"]
        graph_nodes={uid for uid,t in metadata[i][0] if t==cutoff}
        if root not in graph_nodes:
            count["root_absent_at_cutoff"]+=1
            continue
        labels=defaultdict(dict)
        base_stats=defaultdict(list)
        for uid,metric in sorted(before.keys() & after.keys()):
            if uid not in graph_nodes:
                continue
            b,p=before[uid,metric],after[uid,metric]
            if len({t for t,_ in b.values()})<3:
                continue
            base=np.array([v for _,v in b.values()])
            pi=sorted(p)
            pairs=[(k,k+1) for k in pi if k+1 in p and p[k][0]<p[k+1][0] and min(p[k][0],p[k+1][0])>cutoff]
            if not pairs:
                continue
            center,scale,natural=stable(base)
            base_stats[uid].append((center,scale))
            for k in THRESHOLDS:
                response=[a for a,b in pairs if all(abs(p[q][1]-center)>max(k*scale,natural) for q in (a,b))]
                at=min(response,default=None)
                prev=labels[uid].get(k)
                labels[uid][k]=at if prev is None else min(prev,at) if at is not None else prev
            for h in range(len(base)):
                best,spread,bound=stable(np.delete(base,h))
                count["normal_control_channels"]+=1
                count["normal_control_positive"]+=int(abs(base[h]-best)>max(3*spread,bound))
        if root not in labels or not any(uid!=root for uid in labels):
            count["no_measured_nonroot_or_root"]+=1
            continue
        node_table=metadata[i][0]
        edges=sorted({(node_table[u][0],node_table[v][0]) for u,v,_ in metadata[i][1]
                      if node_table[u][1]==node_table[v][1]==cutoff})
        matched=oof.get((fault["source_bundle"],fault["group_id"],root,float(fault["prediction_time"])))
        predicted=None
        if matched:
            prediction_cutoff=matched[1]
            if isinstance(prediction_cutoff,(tuple,list)):
                prediction_cutoff=max(prediction_cutoff)
            count["oof_exact_incident_hits"]+=1
            if matched[0] in graph_nodes and float(prediction_cutoff)<=cutoff:
                predicted=matched[0]
            else:
                count["oof_root_outside_pre_fault_contract"]+=1
        cases.append(dict(id=hashlib.sha256(repr(identity).encode()).hexdigest()[:18],key=key(fault["group_id"]),
            family=family(fault["source_bundle"]),root=root,predicted_root=predicted,
            nodes=sorted(graph_nodes),edges=edges,measurements={u:{str(k):v for k,v in ls.items()} for u,ls in labels.items()},
            base_features={u:np.array(v).mean(0).tolist() for u,v in base_stats.items()}))
    with (OUT/"sandbox-labels.jsonl").open("x",encoding="utf-8") as f:
        for row in cases:
            f.write(json.dumps(row,separators=(",",":"))+"\n")
    eligible=[row for row in cases if row["measurements"]]
    result=dict(scope="development proxy phase; per-node observed change; not causal",
        incidents=len(eligible),families=sorted({r["family"] for r in eligible}),ft=dict(count),
        measured_nonroot=sum(len(r["measurements"])-1 for r in eligible),
        missing_nonroot=sum(len(r["nodes"])-len(r["measurements"]) for r in eligible),
        predicted_root_incidents=sum(r["predicted_root"] is not None for r in eligible),
        sensitivity={str(k):sum(v[str(k)] is not None for r in eligible for u,v in r["measurements"].items() if u!=r["root"]) for k in THRESHOLDS})
    with (OUT/"label-audit.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
    with (OUT/"STATUS.md").open("a",encoding="utf-8") as f:
        f.write(f"\n- Step 2 sandbox: {len(eligible)} eligible incidents, {len(result['families'])} families, {result['measured_nonroot']} measured nonroot nodes; {result['missing_nonroot']} masked. See label-audit.json.\n")
    print(result,flush=True)
if __name__=="__main__":
    main()
