"""Audit GNN0 service identities and run strictly nested development-only LOFO."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from prepare_rcaeval_phase1 import digest, opaque, rows, write_json
from rcaeval_disk_guard import check_resources
from register_rcaeval_gnn0_taxonomy import LEVELS, OB_DEP

SYSTEMS=("OB","SS","TT")
SEEDS=(1305,1306,1307)
DEPTHS=(2,3)
FLOOR=4*1024**3
ALIASES={("OB","frontend-external"):("frontend",OB_DEP+"#L580-L592"),
         ("OB","redis"):("redis-cart",OB_DEP+"#L840-L868")}
OB_FOREIGN={"carts","carts-db","catalogue","catalogue-db","front-end","orders","orders-db","payment",
            "queue-master","rabbitmq","rabbitmq-exporter","session-db","shipping","user","user-db"}
SS_FOREIGN={"adservice","cartservice","checkoutservice","currencyservice","emailservice","frontend","paymentservice",
            "productcatalogservice","recommendationservice","shippingservice"}
INFRA={"OB":{"frontend-check","inboundpassthroughclusteripv4","main","passthroughcluster","loadgenerator"},
       "SS":{"loadgenerator","queue","session","redis","rabbitmq-exporter"},
       "TT":{"ts","ts-food-mysql","ts-notification-mongo","ts-preserve-mongo","ts-preserve-other-mongo"}}
SS_SOURCE="https://github.com/microservices-demo/microservices-demo/blob/master/deploy/kubernetes/complete-demo.yaml"
TT_SOURCE="https://github.com/FudanSELab/train-ticket/tree/313886e99befb94be6cd45f085c98e0019f59829/deployment/kubernetes-manifests"
BENCHMARK="https://doi.org/10.5281/zenodo.14590730"

SPEC={
    "scope":"GNN0 only. For each outer held system, use the two remaining systems as development. Run both inner directions (fit one, validate on the other). Do not load that outer system's model inputs or encrypted targets in the scope. Freeze every comparison before all scopes. Report inner results only.",
    "units":"One canonical identity per system. Average available anchor channels across its case appearances; append missing masks. Fit centering and scaling on training identities only. Union directed edges with no duplicate pairs across case appearances; removed nodes have no shortcut edges.",
    "aliases":"Merge only source-backed names. Foreign, infrastructure, ambiguous telemetry and synthetic probes are excluded from the GNN0 graph. Unknown verified application roles may pass messages but cannot enter targets or metric denominators.",
    "flat":"One GATv2 head, cross-entropy over known L2 targets; derive L1 from the parent of predicted L2.",
    "hierarchical":"GATv2 trunk, L1 cross-entropy plus conditional L2 cross-entropy with true L1 at fit and predicted L1 at inference.",
    "hyperparameters":{"depth":[2,3],"seeds":SEEDS,"epochs":35,"hidden":32,"lr":.015,"weight_decay":.001},
    "edge_conditions":["graph","edge-free","shuffled"],
    "baselines":["Most frequent training L1, then most frequent observed child","Fixed ordered name patterns with prior fallback"],
    "confidence_interval":"95% percentile bootstrap, 2000 resamples of unique validation service identities. L1 accuracy and macro-F1. L2 is descriptive only. No tuning or winner selection across outer scopes.",
    "topology":"Directed GATv2 with self-loops. Protocol remains in the original DKG edge attributes; this comparison does not encode protocol as a feature.",
    "disk_floor_bytes":FLOOR,
}

def guard(root):
    disk,ram=check_resources(root)
    if disk<FLOOR:
        raise RuntimeError(f"GNN0 requires at least 4 GiB free on C: (bytes free: {disk})")
    return disk,ram

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def csv_out(path, fields, values):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        writer.writerows(values)

def classify(row):
    s,n=row["system"],row["service"]
    if (s,n) in ALIASES:
        target,source=ALIASES[s,n]
        return "alias",target,source,"Deployment container or service selector identifies the same component"
    if (s=="OB" and n in OB_FOREIGN) or (s=="SS" and n in SS_FOREIGN):
        source=SS_SOURCE if s=="OB" else OB_DEP
        return "non-application",None,source,"Matches the other benchmark deployment; membership in this system is unverified"
    if n in INFRA[s] or n=="istio-init" or n.startswith("ip-") or re.fullmatch(r"(?:\d+-){4}9100",n):
        return "non-application",None,{"OB":OB_DEP,"SS":SS_SOURCE,"TT":TT_SOURCE}[s],(
            "Host exporter, synthetic probe, datastores without verified deployment mapping, or ambiguous aggregate telemetry; excluded")
    if row["L1"]=="unknown":
        return "application-role-unconfirmed",n,row["source_url"],"No documented role for this exact application identity"
    return "documented",n,row["source_url"],row["evidence_note"]

def manifest(root):
    expected=(root/"SEAL.sha256").read_text().strip()
    if digest(root/"SEAL.json")!=expected:
        raise ValueError("Invalid input seal")
    if any(root.rglob("OPENED.json")):
        raise ValueError("Existing evaluation marker requires holdout provenance review")
    return read(root/"SEAL.json")

def verified(root,seal,name):
    path=root/name
    if digest(path)!=seal[name]:
        raise ValueError(f"Invalid sealed input {name}")
    return path

def audit(root,out):
    guard(root)
    seal=manifest(root)
    catalog=rows(verified(root,seal,"ROLES.csv"))
    cases=rows(verified(root,seal,"TIMING_METADATA.csv"))
    folds=rows(verified(root,seal,"FOLDS.csv"))
    decisions={}
    old={}
    for row in catalog:
        key=row["system"],row["service"]
        old[key]=row
        decisions[key]=classify(row)
    usable={}
    for key,decision in decisions.items():
        status,target,_,_=decision
        if target is None:
            continue
        canonical=key[0],target
        row=old[key]
        previous=usable.get(canonical)
        if previous and previous["L1"]!=row["L1"] and row["L1"]!="unknown":
            raise ValueError(f"Conflicting L1 for {canonical}")
        if previous and previous["L2"]!=row["L2"] and row["L2"]!="unknown":
            raise ValueError(f"Conflicting L2 for {canonical}")
        if previous is None or previous["L1"]=="unknown":
            usable[canonical]=row
    out.mkdir()
    spec={**SPEC,"source_seal_sha256":digest(root/"SEAL.json"),
          "implementation_sha256":digest(Path(__file__))}
    write_json(out/"SPEC.json",spec)
    (out/"SPEC.sha256").write_text(digest(out/"SPEC.json")+"\n",encoding="ascii")
    changes=[
        ("Unique raw graph node tokens per case","Cross-case canonical service token; alias consolidation; drop runtime/foreign nodes","Prevent episode duplication and mixed deployments"),
        ("Macro-F1 over node instances","One vote per canonical service; unknown removed before metric; percentile bootstrap over identities","Align denominators and CI with the evaluation unit"),
        ("Two conditional heads","Compare flat L2-to-parent versus conditional two-head loss, with explicit masks","Required controlled comparison without changing outer holdouts"),
    ]
    (out/"CHANGES.md").write_text("# Thay đổi so với bản cũ\n\n| Cũ | Mới | Lý do |\n| --- | --- | --- |\n"+
        "".join("| "+" | ".join(row)+" |\n" for row in changes),encoding="utf-8")
    csv_out(out/"IDENTITY_AUDIT.csv",
            ("system","raw","old_L1","disposition","canonical","source_url","reason"),
            [(*key,old[key]["L1"],*decisions[key]) for key in sorted(decisions)])
    prior_aliases={(x["system"],x["raw"],x["canonical"]) for x in rows(verified(root,seal,"ALIASES.csv"))
                   if x["raw"]!=x["canonical"]}
    csv_out(out/"ALIASES.csv",("system","raw","canonical","source_url"),
            [(s,a,b,ALIASES[s,a][1]) for (s,a),(b,_) in sorted(ALIASES.items())]+
            [(s,a,b,BENCHMARK) for s,a,b in sorted(prior_aliases)])
    csv_out(out/"CLEAN_IDENTITIES.csv",("system","canonical","L1","L2","source_url"),
            [(*key,v["L1"],v["L2"],v["source_url"]) for key,v in sorted(usable.items())])
    fold_rows=[]
    for held in SYSTEMS:
        allowed=[s for s in SYSTEMS if s!=held]
        held_cases={r["case"] for r in folds if r["axis"]=="system" and r["family"]==held and r["partition"]=="holdout"}
        if held_cases!={r["case"] for r in cases if r["system"]==held}:
            raise ValueError("Registered system fold mismatch")
        counts={s:sum(k[0]==s and v["L1"]!="unknown" for k,v in usable.items()) for s in SYSTEMS}
        for validation in allowed:
            train=next(s for s in allowed if s!=validation)
            fold_rows.append((held,train,validation,counts[train],counts[validation],counts[held]))
    csv_out(out/"FOLD_COUNTS.csv",("outer_held","inner_train","inner_validation","train_labeled","validation_labeled","outer_labeled_catalog_only"),fold_rows)
    write_json(out/"AUDIT.json",{
        "unknown_breakdown":{s:dict(Counter(v[0] for k,v in decisions.items() if k[0]==s and old[k]["L1"]=="unknown")) for s in SYSTEMS},
        "identities":{s:{"before":sum(k[0]==s for k in decisions),"after":sum(k[0]==s for k in usable),
                         "with_labels":sum(k[0]==s and v["L1"]!="unknown" for k,v in usable.items())} for s in SYSTEMS},
    })

def scores(records, seed, bootstrap=2000):
    """One equally weighted vote per identity; skip unknown targets before dedup."""
    labels={}
    votes=defaultdict(Counter)
    for identity,truth,prediction in records:
        if truth=="unknown":
            continue
        if identity in labels and labels[identity]!=truth:
            raise ValueError(f"Conflicting reference labels for {identity}")
        labels[identity]=truth
        votes[identity][prediction]+=1
    if not labels:
        return {"n":0,"accuracy":None,"accuracy_ci95":None,"macro_f1":None,"macro_f1_ci95":None,"classes":{}}
    identities=sorted(labels)
    y=[labels[k] for k in identities]
    p=[min(votes[k],key=lambda x:(-votes[k][x],x)) for k in identities]
    targets=sorted(set(y))
    universe=sorted(set(y+p))
    encoding={v:i for i,v in enumerate(universe)}
    width=len(universe)
    z=np.array([encoding[a]*width+encoding[b] for a,b in zip(y,p)])
    selected=[encoding[name] for name in targets]
    def metrics(ix):
        matrix=np.bincount(z[ix],minlength=width**2).reshape(width,width)
        d=np.diag(matrix)
        denominator=matrix.sum(axis=0)+matrix.sum(axis=1)
        f1=np.divide(2*d,denominator,out=np.zeros(width),where=denominator>0)
        return d.sum()/len(ix),f1[selected].mean()
    point=metrics(np.arange(len(y)))
    random=np.random.default_rng(seed)
    ci=(np.quantile([metrics(random.integers(0,len(y),len(y))) for _ in range(bootstrap)],[.025,.975],axis=0)
        if bootstrap else np.full((2,2),np.nan))
    return {"n":len(y),"accuracy":float(point[0]),"accuracy_ci95":ci[:,0].tolist(),
            "macro_f1":float(point[1]),"macro_f1_ci95":ci[:,1].tolist(),
            "classes":{name:{"n":y.count(name),"under_5":y.count(name)<5} for name in targets}}

def public_name_guess(name, prior):
    rules=[
        (r"(^|[-_])(auth|security|verification-code)($|[-_])","security"),
        (r"frontend|front-end|gateway|dashboard|^ts-admin","edge-api"),
        (r"mongo|mysql|redis|(^|-)db($|-)","data"),
        (r"rabbitmq|queue","messaging"),
        (r"exporter|notification|loadgenerator|config|news","support"),
        (r"catalog|cart|order|checkout|payment|shipping|travel|route|station|train|food|seat|preserve|ticket|currency|recommendation|consign","business"),
    ]
    return next((label for pattern,label in rules if re.search(pattern,name)),prior)

def labeled_ids(truth):
    return [i for i,(l1,l2) in enumerate(truth) if l1!="unknown" and l2!="unknown"]

def load_graph(root,seal,system,allowed,cases,catalog,decisions,key):
    if system not in allowed:
        raise ValueError("Attempt to load outer held system")
    public={name:canon for (sys,name),canon in decisions.items() if sys==system and canon}
    observations=defaultdict(list)
    edges=set()
    for row in cases:
        if row["system"]!=system:
            continue
        case=row["case"]
        graph=read(verified(root,seal,f"graphs/{case}.json"))
        values=read(verified(root,seal,f"inputs/{case}.json"))
        lookup={opaque(key,f"{case}:{name}"):canon for name,canon in public.items()}
        for node in values["nodes"]:
            canon=lookup.get(node["id"])
            if canon:
                observations[canon].append([np.nan if x is None else x for x in node["anchor"]])
        for a,b,*_ in graph["edges"]:
            u,v=lookup.get(a),lookup.get(b)
            if u and v and u!=v: edges.add((u,v))
    names=sorted(observations)
    index={name:i for i,name in enumerate(names)}
    vectors=[]
    for name in names:
        a=np.array(observations[name],dtype=float)
        finite=np.isfinite(a)
        count=finite.sum(axis=0)
        vectors.append(np.divide(np.nansum(a,axis=0),count,out=np.full(a.shape[1],np.nan),where=count>0))
    truth=[catalog[system,name] for name in names]
    return names,np.array(vectors),[(index[a],index[b]) for a,b in sorted(edges)],truth

def fit(train,valid,depth,seed,mode,condition,output):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch_geometric.nn import GATv2Conv

    x,y,edge_train,truth=train
    names,z,edge_valid,_=valid
    del x,names
    idx=labeled_ids(truth)
    if not idx:
        raise ValueError("Development train system has no verified labels")
    selected=y[idx]
    finite=np.isfinite(selected)
    count=finite.sum(axis=0)
    center=np.divide(np.nansum(selected,axis=0),count,out=np.zeros(selected.shape[1]),where=count>0)
    residual=np.where(finite,selected-center,0)
    scale=np.sqrt(np.divide((residual**2).sum(axis=0),count,out=np.ones_like(center),where=count>0))
    scale=np.maximum(scale,1e-6)
    def features(a):
        mask=np.isfinite(a)
        return torch.tensor(np.concatenate([np.where(mask,(a-center)/scale,0),mask],axis=1),dtype=torch.float32)
    def index(pair):
        return torch.tensor(pair,dtype=torch.long).reshape(-1,2).T.contiguous()
    def conditioned(pairs,salt):
        if condition=="edge-free":
            return []
        if condition=="shuffled" and pairs:
            source,target=zip(*pairs)
            return list(zip(source,np.random.default_rng(seed+salt).permutation(target).tolist()))
        return pairs
    a,b=features(y),features(z)
    e,f=index(conditioned(edge_train,0)),index(conditioned(edge_valid,10000))
    l1=sorted({truth[i][0] for i in idx})
    l2=sorted({truth[i][1] for i in idx})
    parent={truth[i][1]:truth[i][0] for i in idx}
    a_targets=torch.tensor([l1.index(truth[i][0]) for i in idx])
    b_targets=torch.tensor([l2.index(truth[i][1]) for i in idx])
    permitted=torch.tensor([[parent[k]==j for k in l2] for j in l1])
    torch.manual_seed(seed)
    layers=nn.ModuleList(GATv2Conv(a.shape[1] if i==0 else 32,32,heads=1) for i in range(depth))
    top=nn.Linear(32,len(l1))
    bottom=nn.Linear(32,len(l2))
    params=list(layers.parameters())+list(bottom.parameters())+(list(top.parameters()) if mode=="hierarchical" else [])
    optimizer=torch.optim.AdamW(params,lr=.015,weight_decay=.001)
    def encode(x,edges):
        for layer in layers:
            x=F.elu(layer(x,edges))
        return x
    for _ in range(35):
        guard(output)
        optimizer.zero_grad()
        h=encode(a,e)[idx]
        logits=bottom(h)
        if mode=="hierarchical":
            loss=F.cross_entropy(top(h),a_targets)+F.cross_entropy(logits.masked_fill(~permitted[a_targets],-1e9),b_targets)
        else:
            loss=F.cross_entropy(logits,b_targets)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        h=encode(b,f)
        logits=bottom(h)
        if mode=="hierarchical":
            family=top(h).argmax(dim=1)
            logits=logits.masked_fill(~permitted[family],-1e9)
        predictions=[l2[i] for i in logits.argmax(dim=1).tolist()]
    return [(parent[k],k) for k in predictions]

def train_dev(root,out):
    import torch
    guard(out)
    spec=read(out/"SPEC.json")
    if (digest(out/"SPEC.json")!=(out/"SPEC.sha256").read_text().strip()
            or spec["implementation_sha256"]!=digest(Path(__file__))):
        raise ValueError("Training specification changed")
    seal=manifest(root)
    if digest(root/"SEAL.json")!=spec["source_seal_sha256"]:
        raise ValueError("Source seal changed since the GNN0 registration")
    graph_cases=rows(verified(root,seal,"TIMING_METADATA.csv"))
    key=verified(root,seal,"scorer-key").read_bytes()
    catalog={(r["system"],r["canonical"]):(r["L1"],r["L2"]) for r in rows(out/"CLEAN_IDENTITIES.csv")}
    decisions={(r["system"],r["raw"]):r["canonical"] for r in rows(out/"IDENTITY_AUDIT.csv")}
    torch.set_num_threads(1)
    result=[]
    def record(held,train,validation,method,depth,seed,actual,pred,condition="none"):
        names,_,_,truth=actual
        result.append({"outer_held":held,"inner_train":train,"inner_validation":validation,
                       "method":method,"condition":condition,"depth":depth,"seed":seed,
                       "L1":scores([(n,y[0],p[0]) for n,y,p in zip(names,truth,pred)],seed),
                       "L2_descriptive":scores([(n,y[1],p[1]) for n,y,p in zip(names,truth,pred)],seed,0)["accuracy"]})
    for outer in SYSTEMS:
        allowed=tuple(s for s in SYSTEMS if s!=outer)
        dev={s:load_graph(root,seal,s,allowed,graph_cases,catalog,decisions,key) for s in allowed}
        for validation in allowed:
            train=next(s for s in allowed if s!=validation)
            actual=dev[validation]
            known=[t for t in dev[train][3] if "unknown" not in t]
            frequency=Counter(a for a,_ in known)
            prior=min(frequency,key=lambda x:(-frequency[x],x))
            children=Counter(known)
            def child(parent):
                options=[(pair,n) for pair,n in children.items() if pair[0]==parent]
                return min(options,key=lambda x:(-x[1],x[0]))[0][1] if options else "unknown"
            record(outer,train,validation,"prior",None,1305,actual,[(prior,child(prior)) for _ in actual[0]])
            guesses=[public_name_guess(n,prior) for n in actual[0]]
            record(outer,train,validation,"name-rule",None,1305,actual,[(a,child(a)) for a in guesses])
            for depth in DEPTHS:
                for mode in ("flat","hierarchical"):
                    for condition in SPEC["edge_conditions"]:
                        for seed in SEEDS:
                            pred=fit(dev[train],actual,depth,seed,mode,condition,out)
                            record(outer,train,validation,mode,depth,seed,actual,pred,condition)
            print(f"outer sealed {outer}: inner {train} -> {validation} complete",flush=True)
    write_json(out/"DEV_SCORES.json",result)
    csv_out(out/"DEV_SCORES.csv",
            ("outer_held","inner_train","inner_validation","method","condition","depth","seed","n","L1_accuracy","acc_CI_low","acc_CI_high",
             "L1_macro_F1","F1_CI_low","F1_CI_high","L2_accuracy_descriptive"),
            [(v["outer_held"],v["inner_train"],v["inner_validation"],v["method"],v["condition"],v["depth"],v["seed"],v["L1"]["n"],
              v["L1"]["accuracy"],*v["L1"]["accuracy_ci95"],v["L1"]["macro_f1"],*v["L1"]["macro_f1_ci95"],v["L2_descriptive"])
             for v in result])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("audit","train-dev"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    (audit if a.command=="audit" else train_dev)(a.root,a.out)
