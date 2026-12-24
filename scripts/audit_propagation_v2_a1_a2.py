"""A1 labels and A2 onset-order tests on the retained prefault DKG roster."""
from collections import defaultdict, deque
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from build_propagation_v1_labels import ref, valid_samples
from independent_v1_data import development
from split_v2_sprint_common import RUNS

OUT = Path("runs/propagation-v2")
ROSTER = Path("runs/propagation-v1/sandbox-labels.jsonl")
FPRS = (.01,.02,.05)
RULES = ("domains", "three", "either")
DOMAINS = {"cpu_ticks":"cpu","rss_bytes":"memory"}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name,value):
    path=OUT/name
    temp=path.with_suffix(".pending")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)


def robust(values, samples):
    center = np.median(values)
    scale = max(.05,1.4826*np.median(abs(values-center)))
    return abs(samples-center)/scale


def records():
    roster={row["id"]:row for line in ROSTER.read_bytes().splitlines()
            for row in [json.loads(line)]}
    rows,_,_=development()
    grouped=defaultdict(list)
    for row,label in rows:
        grouped[ref(row)].append((row,label))
    for identity, items in grouped.items():
        ident=hashlib.sha256(repr(identity).encode()).hexdigest()[:18]
        if ident not in roster:
            continue
        case=roster[ident]
        root=case["root"]
        faults=[r for r,p in items if p["proposed_label"]=="fault" and r["target_entity_id"]==root]
        fault=min(faults,key=lambda r:r["prediction_time"])
        normal=max((r for r,p in items if r["target_entity_id"]==root
                    and ("normal" in p["label_pointer"] or "baseline" in p["label_pointer"])
                    and r["windows"][-1]["cutoff"]<fault["windows"][0]["cutoff"]),
                   key=lambda r:r["windows"][-1]["cutoff"])
        before,post=valid_samples(normal["windows"]),valid_samples(fault["windows"])
        cutoff=normal["windows"][-1]["cutoff"]
        channels=defaultdict(dict)
        for uid,metric in sorted(before.keys()&post.keys()):
            if uid not in case["measurements"]:
                continue
            a,b=before[uid,metric],post[uid,metric]
            if set(a)!={0,1,2} or set(b)!={0,1,2}:
                continue
            timestamps=[b[i][0] for i in range(3)]
            if sorted(set(timestamps))!=timestamps or timestamps[0]<=cutoff or len({v[0] for v in a.values()})<3:
                continue
            av=np.array([a[i][1] for i in range(3)])
            bv=np.array([b[i][1] for i in range(3)])
            null=np.array([robust(np.delete(av,i),av[i]) for i in range(3)])
            channels[uid][metric]=(null,robust(av,bv))
        yield case,channels


def estimate_thresholds(cases):
    pool=defaultdict(lambda:defaultdict(list))
    for case,channels in cases:
        for metrics in channels.values():
            for name,(normal,_) in metrics.items():
                pool[name][case["family"]].extend(normal.tolist())
    out={}
    for family in sorted({c["family"] for c,_ in cases}):
        for fpr in FPRS:
            table={}
            for metric,groups in pool.items():
                normal=sorted(x for k,v in groups.items() if k!=family for x in v)
                rank=math.ceil((len(normal)+1)*(1-fpr))
                table[metric]=(normal[rank-1] if rank<=len(normal) else math.inf)
            out[family,fpr]=table
    return out


def classify(metrics, thresholds, rule, side):
    votes=defaultdict(set)
    onset=[]
    for name,pair in metrics.items():
        flags=pair[side]>thresholds[name]
        if all(flags) and rule in ("three","either"):
            onset.append(0)
        for idx in np.flatnonzero(flags):
            votes[int(idx)].add(DOMAINS.get(name,"latency"))
    if rule in ("domains","either"):
        onset.extend(k for k,v in votes.items() if len(v)>=2)
    return min(onset,default=None)


def hops(nodes,edges,root):
    adj=defaultdict(list)
    for u,v in edges:
        adj[u].append(v)
    depths={root:0}
    queue=deque([root])
    while queue:
        u=queue.popleft()
        for v in adj[u]:
            if v not in depths:
                depths[v]=depths[u]+1
                queue.append(v)
    return depths


def a1(cases):
    thresholds=estimate_thresholds(cases)
    results={}
    variants={}
    for fpr in FPRS:
        for rule in RULES:
            name=f"{int(fpr*100)}pct-{rule}"
            result=[]
            positive,negative,score=[],[],[]
            normal_channel_hits=normal_channel_total=0
            null_incidents=0
            for c,channels in cases:
                if not set(channels)-{c["root"]}:
                    continue
                threshold=thresholds[c["family"],fpr]
                for metrics in channels.values():
                    for metric,(normal,_) in metrics.items():
                        normal_channel_hits+=int((normal>threshold[metric]).sum())
                        normal_channel_total+=len(normal)
                onset={u:classify(metrics,threshold,rule,1) for u,metrics in channels.items()}
                null={u:classify(metrics,threshold,rule,0) for u,metrics in channels.items()}
                depth=hops(c["nodes"],c["edges"],c["root"])
                for u in sorted(set(channels)-{c["root"]}):
                    positive.append(onset[u] is not None)
                    negative.append(null[u] is not None)
                    score.append(math.exp(-.7*depth[u]) if u in depth else 0.)
                null_incidents+=any(null[u] is not None for u in null if u!=c["root"])
                result.append({**c,"onset":onset})
            rate=float(np.mean(positive)) if positive else 0.
            null_rate=float(np.mean(negative)) if negative else 0.
            families=len({row["family"] for row in result})
            ap=lambda y:float(average_precision_score(y,score)) if any(y) and not all(y) else None
            fault_ap, null_ap=ap(positive),ap(negative)
            results[name]=dict(incidents=len(result),families=families,nodes=len(positive),
              positive_incidents=sum(any(v is not None for u,v in r["onset"].items() if u!=r["root"]) for r in result),
              null_incidents=null_incidents,positive_nodes=sum(positive),null_nodes=sum(negative),
              positive_rate=rate,null_rate=null_rate,excess_fraction=(rate-null_rate)/rate if rate else None,
              channel_null_rate=normal_channel_hits/normal_channel_total if normal_channel_total else None,
              fault_ap=fault_ap,null_ap=null_ap,ap_excess=fault_ap-null_ap if fault_ap is not None and null_ap is not None else None,
              eligible=(rate>0 and null_rate<=.2*rate and len(result)>=150 and families>=8))
            variants[name]=result
    eligible=[name for name,x in results.items() if x["eligible"]]
    winner=max(eligible,key=lambda name:results[name]["positive_nodes"]) if eligible else None
    selected=winner or "2pct-either"
    json_thresholds={f"{family}:{fpr}":{k:v if math.isfinite(v) else None for k,v in x.items()}
                     for (family,fpr),x in thresholds.items()}
    dev_files=(RUNS/"split-v2/train.jsonl",RUNS/"split-v2/validation.jsonl",
               RUNS/"data-expansion-v3-eval-v1/validation-new.jsonl")
    write("A1-label-audit.json",dict(rules=results,primary=winner,onset_rule=selected,
          roster_sha256=checksum(ROSTER),preregistration_sha256=checksum(OUT/"preregistered.json"),
          development_sha256={path.as_posix():checksum(path) for path in dev_files},
          thresholds=json_thresholds))
    return selected,variants[selected]


def ordering(edges, nodes, root, onset):
    affected={u:v for u,v in onset.items() if v is not None}
    pair=[(affected[u],affected[v]) for u,v in edges if u in affected and v in affected]
    clear=[(a,b) for a,b in pair if a!=b]
    depth=hops(nodes,edges,root)
    compare=list(combinations([(depth[u],v) for u,v in affected.items() if u in depth],2))
    signs=[((a>c)-(a<c),(b>d)-(b<d)) for (a,b),(c,d) in compare]
    both=sum(x*y for x,y in signs)
    nx=sum(x!=0 for x,y in signs)
    ny=sum(y!=0 for x,y in signs)
    return (sum(a<b for a,b in clear)/len(clear) if clear else None,
            both/math.sqrt(nx*ny) if nx and ny else None,len(clear),len(pair)-len(clear),
            sum(u not in depth for u in affected))


def randomized(edges, rng, attempts):
    swaps=0
    existing=set(edges)
    if len(edges)<2:
        return swaps
    for pair in rng.integers(0,len(edges),size=(attempts,2)):
        i,j=map(int,pair)
        a,b=edges[i]
        c,d=edges[j]
        if i==j or a==c or b==d or a==d or c==b or (a,d) in existing or (c,b) in existing:
            continue
        existing.remove((a,b));existing.remove((c,d))
        edges[i],edges[j]=(a,d),(c,b)
        existing.add((a,d));existing.add((c,b))
        swaps+=1
    return swaps


def range_ci(values,family):
    rng=np.random.default_rng(417)
    block=[np.flatnonzero(family==k) for k in sorted(set(family))]
    resampled=[values[np.concatenate([block[i] for i in rng.integers(len(block),size=len(block))])].mean()
               for _ in range(1000)]
    return np.quantile(resampled,[.025,.975]).tolist()


def a2(rule,cases):
    rng=np.random.default_rng(417)
    rows=[]
    draws=1000
    total_pairs=ties=unreachable=0
    immobile=0
    for c in cases:
        onset=c["onset"]
        if sum(v is not None for v in onset.values())<2:
            continue
        edges=sorted({tuple(e) for e in c["edges"] if e[0]!=e[1]})
        actual=ordering(edges,c["nodes"],c["root"],onset)
        total_pairs+=actual[2]; ties+=actual[3]; unreachable+=actual[4]
        altered=list(edges)
        null=np.full((draws,2),np.nan)
        swaps=randomized(altered,rng,10*len(edges))
        for j in range(draws):
            swaps+=randomized(altered,rng,2*len(edges))
            values=ordering(altered,c["nodes"],c["root"],onset)[:2]
            null[j]=[np.nan if v is None else v for v in values]
        immobile+=swaps==0
        rows.append((c["family"],actual,null))
    result={}
    for i,name in enumerate(("directed_pair_order","hop_onset_kendall_tau_b")):
        kept=[(f,a[i],n[:,i]) for f,a,n in rows if a[i] is not None and np.isfinite(n[:,i]).any()]
        if not kept:
            result[name]={"status":"NOT ESTIMABLE","incidents":0}
            continue
        observed=np.array([x[1] for x in kept])
        null=np.stack([x[2] for x in kept])
        valid=np.isfinite(null)
        means=np.nanmean(null,axis=1)
        delta=observed-means
        totals=valid.sum(axis=0)
        null_mean=np.nansum(null,axis=0)[totals>0]/totals[totals>0]
        obs_mean=(valid.T @ observed)[totals>0]/totals[totals>0]
        families=np.array([x[0] for x in kept])
        result[name]=dict(incidents=len(kept),families=len(set(families)),observed=float(observed.mean()),
           null=float(means.mean()),delta=float(delta.mean()),incident_ci=range_ci(delta,np.arange(len(delta))),
           family_ci=range_ci(delta,families),randomization_p=float((1+sum(null_mean>=obs_mean))/(len(null_mean)+1)),
           null_draws_with_defined_statistic=len(null_mean))
    write("A2-onset-order.json",dict(rule=rule,draws=draws,directed_comparable_edges=total_pairs,
          tied_edges=ties,affected_node_unreachable_total=unreachable,immobile_incidents=immobile,
          incidents_with_at_least_two_onsets=len(rows),metrics=result,
          a1_sha256=checksum(OUT/"A1-label-audit.json")))


if __name__=="__main__":
    rule,cases=a1(list(records()))
    print("A1",rule,flush=True)
    a2(rule,cases)
    print("A2",flush=True)
