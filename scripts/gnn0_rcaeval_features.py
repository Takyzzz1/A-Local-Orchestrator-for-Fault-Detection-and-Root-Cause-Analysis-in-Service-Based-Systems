"""GNN0 development-only non-name feature comparison."""
import argparse,re,json
from collections import Counter,defaultdict,deque
from pathlib import Path
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import gnn0_rcaeval_dev as old
import prepare_rcaeval_phase1 as prep

PROT=("HTTP","gRPC","AMQP","MongoDB","MySQL","unknown")
OPS={"http_read":r"(?i)(?:^|[ /])(?:get|head|options)(?:$|[ /])",
     "http_write":r"(?i)(?:^|[ /])(?:post|put|patch|delete)(?:$|[ /])",
     "rpc":r"(?i)(?:^|[ /])grpc[./ ]|[a-z0-9]+service/[a-z]",
     "storage":r"(?i)(?:^|[ /])(?:find|insert|update|select|redis|mongo|sql)(?:$|[ /._:-])",
     "messaging":r"(?i)(?:^|[ /])(?:publish|consume|deliver|enqueue|dequeue)(?:$|[ /._:-])"}
FEATURES=["in_degree","out_degree","entry_min_directed_hops",
          *(f"{side}_{p}" for side in ("in","out") for p in PROT),
          "metric_db_present","metric_queue_present","metric_cpu_present","metric_memory_present",
          *("operation_"+x for x in OPS)]
SPEC={"features":FEATURES,"anchor":"Retain registered pre-injection anchor channels, followed by listed structural/measurement flags.",
      "protocol":"Documented edge attributes, directed one-hot presence. Degree from unique canonical endpoints.",
      "depth":"Directed shortest distance from nodes with indegree=0 and outdegree>0; unreachable masked.",
      "db_queue":"Match metric suffix tokens only, never entity prefix; require finite pre-injection sample.",
      "operations":"Fixed regex classes from pre-injection completed spans; raw operation text and identities never enter tensors.",
      "scope":"Two nested dev directions for each of the three sealed outer system folds. Baselines reused from GNN0 clean prior/name results.",
      "seeds":old.SEEDS,"GATv2":"Fixed flat depth 2/3, graph, edge-free and shuffled; 35 epochs as prior protocol.",
      "diagnostics":"RF(48 trees, depth 5), LR(C=1, max_iter=500), no held-out tuning.",
      "formula_changes":"No changes to flat supervised objective or CI. Feature functions above amend the old 7-channel anchor design only."}

def raw_indicators(root,system,key,decisions):
    out=defaultdict(set)
    for file in sorted(root.glob(f"parquet-*-{system}/validation.json")):
        for c in old.read(file)["cases"]:
            old.guard(root)
            ident=c["case_id"]
            folder=file.parent/f'dataset={c["dataset"]}'/f'system={system}'/f'case_id={ident}'
            injection=c["inject_time_unix_s"]
            p=folder/("data.parquet" if c["dataset"]=="RE1" else "metrics.parquet")
            schema=pq.ParquetFile(p).schema_arrow.names
            boundary=next((i for i,v in enumerate(schema) if v.startswith("time__")),len(schema))
            selected={}
            for col in schema[:boundary]:
                name,sep,suffix=col.partition("_")
                canon=decisions.get((system,prep.canonical(system,name)))
                if sep and canon:
                    for kind,pat in (("db",r"(?:^|[-_.])(db|mongo(?:db)?|mysql|redis|sql)(?:$|[-_.])"),
                                     ("queue",r"(?:^|[-_.])(queue|rabbitmq|amqp|broker)(?:$|[-_.])")):
                        if re.search(pat,suffix,re.I): selected[col]=(canon,kind)
            if selected:
                t=pq.ParquetFile(p).read(columns=["time",*selected])
                before=t["time"].to_numpy()<injection
                for col,(canon,kind) in selected.items():
                    if np.isfinite(t[col].to_numpy()[before]).any(): out[canon].add("metric_"+kind+"_present")
            trace=folder/"traces.parquet"
            if trace.is_file():
                spans=(pl.scan_parquet(trace).select("serviceName","methodName","operationName","startTime","duration")
                       .filter((pl.col("duration")>=0)&((pl.col("startTime")+pl.col("duration"))<injection*1_000_000)))
                opname=pl.concat_str(pl.col("methodName").fill_null(""),pl.col("operationName").fill_null(""),separator=" ")
                signals=spans.group_by("serviceName").agg(*(opname.str.contains(regex).any().alias(k) for k,regex in OPS.items())).collect(engine="streaming")
                for row in signals.iter_rows(named=True):
                    raw=row.pop("serviceName")
                    canon=decisions.get((system,prep.canonical(system,raw))) if raw else None
                    if canon:
                        out[canon].update("operation_"+k for k,v in row.items() if v)
    return out

def build_features(source,seal,raw,system,allowed,cases,catalog,decisions,key):
    names,anchor,pairs,truth=old.load_graph(source,seal,system,allowed,cases,catalog,decisions,key)
    known=set(names)
    signals=raw_indicators(raw,system,key,decisions)
    incoming=defaultdict(set); outgoing=defaultdict(set)
    keys={old.opaque(key,f"{row['case']}:{name}"):canon for row in [] for name,canon in []}
    lookup={name:canon for (s,name),canon in decisions.items() if s==system and canon}
    for row in cases:
        if row["system"]!=system: continue
        case=row["case"]
        graph=old.read(old.verified(source,seal,f"graphs/{case}.json"))
        identifiers={old.opaque(key,f"{case}:{name}"):canon for name,canon in lookup.items()}
        for a,b,_,protocol,_ in graph["edges"]:
            u,v=identifiers.get(a),identifiers.get(b)
            if u in known and v in known and u!=v:
                p=protocol if protocol in PROT else "unknown"
                outgoing[u].add(p)
                incoming[v].add(p)
    ins=Counter(v for _,v in pairs); outs=Counter(u for u,_ in pairs)
    adj=defaultdict(list)
    for u,v in pairs:adj[u].append(v)
    depth={i:0 for i in range(len(names)) if not ins[i] and outs[i]}
    q=deque(depth)
    while q:
        u=q.popleft()
        for v in adj[u]:
            if v not in depth: depth[v]=depth[u]+1;q.append(v)
    vectors=[]
    for i,name in enumerate(names):
        x=signals[name]
        vectors.append([ins[i],outs[i],depth.get(i,np.nan),*(p in incoming[name] for p in PROT),
                        *(p in outgoing[name] for p in PROT),"metric_db_present" in x,"metric_queue_present" in x,
                        np.isfinite(anchor[i,3]),np.isfinite(anchor[i,4]),*("operation_"+k in x for k in OPS)])
    return names,np.column_stack((anchor,np.asarray(vectors,dtype=float))),pairs,truth

def run(root):
    import torch
    out=root/"gnn0-feature-dev"
    old.guard(root)
    out.mkdir()
    src=root/"phase1-taxonomy"; clean=root/"gnn0-clean-dev"
    seal=old.manifest(src)
    spec={**SPEC,"implementation_sha256":old.digest(Path(__file__)),"trainer_sha256":old.digest(Path(old.__file__)),
          "clean_identities_sha256":old.digest(clean/"CLEAN_IDENTITIES.csv")}
    old.write_json(out/"FEATURE_SPEC.json",spec)
    (out/"FEATURE_SPEC.sha256").write_text(old.digest(out/"FEATURE_SPEC.json")+"\n")
    cases=old.rows(old.verified(src,seal,"TIMING_METADATA.csv"))
    key=old.verified(src,seal,"scorer-key").read_bytes()
    catalog={(r["system"],r["canonical"]):(r["L1"],r["L2"]) for r in old.rows(clean/"CLEAN_IDENTITIES.csv")}
    decisions={(r["system"],r["raw"]):r["canonical"] for r in old.rows(clean/"IDENTITY_AUDIT.csv")}
    torch.set_num_threads(1)
    result=[]
    cache={}
    def record(outer,fit,val,method,depth,cond,seed,frame,pred):
        names,_,_,labels=frame
        p=[x[0] if isinstance(x,tuple) else str(x) for x in pred]
        score=old.scores([(n,y[0],z) for n,y,z in zip(names,labels,p)],seed)
        result.append(dict(outer=outer,fit=fit,validation=val,method=method,depth=depth,condition=cond,seed=seed,**score))
    for outer in old.SYSTEMS:
        allow=tuple(s for s in old.SYSTEMS if s!=outer)
        dev={}
        for s in allow:
            if s not in cache:
                cache[s]=build_features(src,seal,root,s,allow,cases,catalog,decisions,key)
            dev[s]=cache[s]
        for val in allow:
            fit=next(s for s in allow if s!=val)
            tr,va=dev[fit],dev[val]
            indices=old.labeled_ids(tr[3])
            a=np.nan_to_num(tr[1][indices],nan=0)
            b=np.nan_to_num(va[1],nan=0)
            y=[tr[3][i][0] for i in indices]
            scaler=StandardScaler().fit(a)
            for seed in old.SEEDS:
                for method,clf in (("RF",RandomForestClassifier(n_estimators=48,max_depth=5,random_state=seed,n_jobs=1)),
                                    ("LR",LogisticRegression(C=1,max_iter=500,random_state=seed))):
                    old.guard(root)
                    clf.fit(scaler.transform(a),y)
                    record(outer,fit,val,method,None,"none",seed,va,clf.predict(scaler.transform(b)))
                for depth in old.DEPTHS:
                    for cond in ("graph","edge-free","shuffled"):
                        pred=old.fit(tr,va,depth,seed,"flat",cond,out)
                        record(outer,fit,val,"GATv2-flat",depth,cond,seed,va,pred)
            print(f"B dev {fit}->{val}; outer {outer} sealed",flush=True)
    old.write_json(out/"RESULTS.json",result)
    old.csv_out(out/"RESULTS.csv",["outer","fit","validation","method","depth","condition","seed","n","accuracy","accuracy_lo","accuracy_hi","macro_f1","f1_lo","f1_hi"],
        [(r["outer"],r["fit"],r["validation"],r["method"],r["depth"],r["condition"],r["seed"],r["n"],r["accuracy"],*r["accuracy_ci95"],r["macro_f1"],*r["macro_f1_ci95"]) for r in result])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
