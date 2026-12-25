"""Build RCAEval temporal sequences on one immutable pre-injection DKG per case."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from cryptography.fernet import Fernet

import prepare_rcaeval_phase1 as base
from rcaeval_disk_guard import check_resources

ANCHOR = (-180, -60)
OBS = 60
WIDTHS = (15, 30)
LATE = ((61, 91), (91, 121), (121, 151), (151, 181))
SPEC = {
    "anchor_seconds": ANCHOR,
    "t_obs_seconds_from_inject": OBS,
    "frame_seconds_and_K": {w:OBS//w for w in WIDTHS},
    "windows": "Boundaries are half-open. Normal frames partition [-60,0); fault frames partition [0,60). The same anchor precedes both traces. The anchor contributes robust normalization and its measurable-channel vector.",
    "structure": "One complete available system graph per case. Retain all service IDs evidenced pre-injection, including isolated nodes. Never prune around root or rebuild per frame. Both observed span endpoints must complete strictly before injection. SS uses documented edges only.",
    "input_cutoff": "All metric samples consumed by a frame precede its end; normal samples precede injection; all post-injection input samples precede t_obs. Post-t_obs samples feed label generation only.",
    "impact": "Only root-reachable non-root nodes. Fixed late windows after t_obs, shared by both widths. Two consecutive scored bins with max standardized deviation >=3; onset is the first bin in the first pair; tied onsets share dense rank. Unmeasurable nodes are masked.",
    "late_seconds": LATE,
    "metrics": base.SPEC["metrics"],
    "robust_scale": base.SPEC["robust_scale"],
    "anchor_vector": "For each service/channel, maximum across its series of log1p(abs(anchor median)); a window with no samples is null and has a missing bit of 1. Frame vectors retain max absolute standardized deviations with the same channel ordering; no imputation.",
    "low_resolution": "Sparse metric cases remain. A nonempty frame uses the median of its observed samples; an empty frame is null with missing=1. Each case records metric_resolution_s as median distinct-timestamp spacing in [-180,+60).",
    "gnn1_control": "Exactly the same K and frame duration as the corresponding injected window, in the same case and system. Both sequences refer to the same graph. Slot order randomized, no absolute time, injection offset or label in predictor features.",
    "position_baseline": "Fixed higher elapsed capture time predicts injected, evaluated on eligible matched pairs. Report pooled case AUC within each system and paired win rate. Descriptive sensitivity only; no fitting or choice using held-out evaluations.",
    "duration_metadata": "Only use explicit duration or injection end from source metadata; telemetry tail span is recorded separately. Unknown if missing.",
    "depth": base.SPEC["depth"],
    "selection": "Development inner LOFO only. No width selected here. Default L2 when paired CI includes zero.",
}

def csv_out(p, fields, rows):
    with p.open("w", newline="", encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)

def canonical(system, name):
    """Canonicalize known RCAEval systems; preserve literal service IDs for new systems."""
    value=(name or "").strip().lower()
    if system in base.ALIASES:
        return base.canonical(system,value)
    return value

def documented_role(system, name):
    """Return only roles supported by the RCAEval role catalog."""
    if system not in base.ROLES and system!="TT":
        return None
    return base.role(system,name)

def load(p):
    return json.loads(p.read_text(encoding="utf-8"))

def column_medians(values, minimum=1):
    """Compute finite per-column medians with one axis sort per window."""
    if not len(values):
        return np.full(values.shape[1],np.nan)
    finite=np.isfinite(values)
    counts=finite.sum(axis=0)
    sorted_values=np.sort(np.where(finite,values,np.inf),axis=0)
    left=np.maximum((counts-1)//2,0)
    right=counts//2
    indices=np.arange(values.shape[1])
    middle=(sorted_values[left,indices]+sorted_values[right,indices])/2
    return np.where(counts>=minimum,middle,np.nan)

def temporal_metrics(path, system, injection):
    parquet=pq.ParquetFile(path)
    schema=parquet.schema_arrow
    columns=schema.names
    boundary=next((i for i,c in enumerate(columns) if c.startswith("time__")),len(columns))
    mapping={}
    for field in list(schema)[:boundary]:
        col=field.name
        service,sep,metric=col.partition("_")
        channel=base.kind(metric)
        dtype=field.type
        if sep and (pa.types.is_floating(dtype) or pa.types.is_integer(dtype)) and not service.startswith(("gke-","worker-","k8s-")):
            mapping[col]=(service,canonical(system,service),channel,metric.endswith(("-total","_total")))
    table=parquet.read(columns=["time",*mapping])
    time=table["time"].to_numpy()-injection
    finite_time=np.sort(np.unique(time[np.isfinite(time)]))
    diff=np.diff(finite_time)
    cadence=float(np.median(diff)) if len(diff) else None
    bins={("late",0):LATE}
    for width in WIDTHS:
        bins["fault",width]=[(i,i+width) for i in range(0,OBS,width)]
        bins["normal",width]=[(i,i+width) for i in range(-OBS,0,width)]
    masks={key:[(time>=a)&(time<b) for a,b in bounds] for key,bounds in bins.items()}
    anchor_mask=(time>=ANCHOR[0])&(time<ANCHOR[1])
    result={key:defaultdict(dict) for key in bins}
    anchors=defaultdict(dict)
    columns_info=list(mapping.values())
    if mapping:
        selected=table.select(list(mapping)).combine_chunks()
        raw=np.column_stack([
            np.asarray(selected[col].cast(pa.float64()).fill_null(float("nan")).to_numpy(),dtype=float)
            for col in mapping
        ])
    else:
        raw=np.empty((len(time),0))
    present=np.any(np.isfinite(raw[time<0]),axis=0)
    aliases={(raw_name,node,"metric") for seen,(raw_name,node,_,_) in zip(present,columns_info) if seen}
    keep=[i for i,(_,_,channel,_) in enumerate(columns_info) if channel is not None]
    values=raw[:,keep]
    fields=[columns_info[i] for i in keep]
    counters=[i for i,(_,_,_,counter) in enumerate(fields) if counter]
    if counters:
        dy=np.diff(values[:,counters],axis=0,prepend=np.nan)
        dt=np.diff(time,prepend=np.nan)[:,None]
        values[:,counters]=np.divide(dy,dt,out=np.full_like(dy,np.nan),where=(dt>0)&(dy>=0))
    observed_times=np.sort(np.unique(time[(time>=ANCHOR[0])&(time<OBS)&np.any(np.isfinite(values),axis=1)]))
    observed_diffs=np.diff(observed_times)
    metric_resolution=float(np.median(observed_diffs)) if len(observed_diffs) else None
    reference=values[anchor_mask]
    center=column_medians(reference,minimum=1)
    scale=np.maximum(np.maximum(1.4826*column_medians(np.abs(reference-center),minimum=1),.01*np.abs(center)),1e-9)
    for i in np.flatnonzero(np.isfinite(center)):
        _,node,channel,_=fields[i]
        magnitude=float(np.log1p(abs(center[i])))
        anchors[node][channel]=max(magnitude,anchors[node].get(channel,0))
    for key,frames in masks.items():
        for i,mask in enumerate(frames):
            z=np.minimum(30,np.abs(column_medians(values[mask],minimum=1)-center)/scale)
            for j in np.flatnonzero(np.isfinite(z)):
                _,node,channel,_=fields[j]
                vertex=result[key][node]
                vertex[i,channel]=max(float(z[j]),vertex.get((i,channel),0))
    audit={}
    for key, frames in masks.items():
        audit[key]=[(int(m.sum()),float(time[m].max()) if m.any() else None) for m in frames]
    audit["anchor",0]=[(int(anchor_mask.sum()),float(time[anchor_mask].max()) if anchor_mask.any() else None)]
    return aliases,anchors,result,audit,cadence,finite_time,metric_resolution

def injection_duration(case):
    for key in ("injection_duration_seconds","fault_duration_seconds","inject_duration_seconds"):
        if isinstance(case.get(key),(int,float)) and case[key]>0:
            return case[key],key
    for key in ("inject_end_time_unix_s","fault_end_time_unix_s"):
        if isinstance(case.get(key),(int,float)) and case[key]>case["inject_time_unix_s"]:
            return case[key]-case["inject_time_unix_s"],key
    return None,"missing"

def run(root, previous, out, *, data_only=False):
    import hashlib
    import hmac
    check_resources(out)
    if not data_only and base.digest(previous/"SPEC.json")!=(previous/"SPEC.sha256").read_text().strip():
        raise ValueError("Previous phase-1 specification mismatch")
    reg=root/("data-registration" if data_only else "lofo-registration")
    upstream={name:base.digest(root/name) for name in ("documented-edges.csv","tt-protocol-evidence.csv")}
    prior=({"phase2":{"status":"not-run-data-only"},
            "model_outputs":{"status":"not-created"},
            "gnn0":{"status":"not-created"}} if data_only else load(previous/"SPEC.json"))
    spec={**{name:prior[name] for name in ("phase2","model_outputs","gnn0")},**SPEC,
          "mode":"external-data-only-no-training-or-scoring" if data_only else "RCAEval-temporal",
          "supersedes_sha256":None if data_only else base.digest(previous/"SPEC.json"),
          "implementation_sha256":base.digest(Path(__file__)),
          "feature_helpers_sha256":base.digest(Path(base.__file__)),
          "scorer_sha256":base.digest(Path(__file__).with_name("score_rcaeval_phase1.py")),
          "evidence_sha256":upstream,
          "lofo_sha256":None if data_only else base.digest(reg/"PREREGISTERED_LOFO.json"),
          "data_registration_sha256":base.digest(reg/"DATA_ONLY_REGISTRATION.json") if data_only else None}
    out.mkdir()
    base.write_json(out/"SPEC.json",spec)
    (out/"SPEC.sha256").write_text(base.digest(out/"SPEC.json")+"\n",encoding="ascii")
    changes=[
        ("Shared graph at inject−60 s","One full available graph built strictly before inject_time","Keep system topology separate from input frames"),
        ("Single pre-injection feature window","Anchor [−180,−60), then K post-injection frames through +60 s","Detect observed fault rather than forecast intervention"),
        ("Anchor used as a normalization reference","Add the masked maximum channel log1p(abs(anchor median)) alongside the robust normalized sequence","Expose anchor information to GNN-P without including late telemetry"),
        ("Prospective positive window","Matched same-case pre-injection and injected sequences","Control system and frame extent"),
        ("Late labels [60,180)","Late labels [61,181), anchored and reachable with onset order","Ensure labels start strictly after t_obs"),
    ]
    (out/"CHANGES.md").write_text("# Thay đổi so với bản cũ\n\n| Cũ | Mới | Lý do |\n| --- | --- | --- |\n"+
        "".join("| "+" | ".join(row)+" |\n" for row in changes),encoding="utf-8")
    key=Fernet.generate_key()
    (out/"scorer-key").write_bytes(key)
    cipher=Fernet(key)
    for name in ("graphs","inputs","gnn1-inputs","sealed-targets"):
        (out/name).mkdir()
    docs=base.rows(root/"documented-edges.csv")
    tt={(r["src"],r["dst"]):r["protocol"] for r in base.rows(root/"tt-protocol-evidence.csv")}
    mapping={}
    alias_rows=set()
    role_rows=set()
    timeline=[]
    audits=[]
    stats=defaultdict(Counter)
    timing=defaultdict(list)
    for path in sorted(root.glob("parquet-*/validation.json")):
        for case in load(path)["cases"]:
            check_resources(out)
            dataset,system,ident=case["dataset"],case["system"],case["case_id"]
            token=base.opaque(key,ident)
            mapping[ident]=token
            injection=case["inject_time_unix_s"]
            folder=path.parent/f"dataset={dataset}"/f"system={system}"/f"case_id={ident}"
            aliases,anchor,values,audit,cadence,times,metric_resolution=temporal_metrics(
                folder/("data.parquet" if dataset=="RE1" else "metrics.parquet"),system,injection)
            duration,duration_source=injection_duration(case)
            capture_start=float(times.min()) if len(times) else None
            capture_end=float(times.max()) if len(times) else None
            timeline.append((token,dataset,system,cadence,metric_resolution,capture_start,capture_end,duration,duration_source))
            pre_edges,spans,last=base.edges_before(folder/"traces.parquet",injection)
            aliases.update((x,canonical(system,x),"span") for x in spans)
            rawlog=folder/"logs.parquet"
            if rawlog.is_file():
                for x in (pl.scan_parquet(rawlog).filter(pl.col("timestamp")<injection*10**9)
                          .select("container_name").unique().collect(engine="streaming")["container_name"].to_list()):
                    if x and x.strip():
                        aliases.add((x,canonical(system,x),"log"))
            if (folder/"logts.parquet").exists():
                for name in pq.ParquetFile(folder/"logts.parquet").schema_arrow.names:
                    if re.search(r"_\d+$",name):
                        stem=name.rsplit("_",1)[0]
                        aliases.add((stem,canonical(system,stem),"log-template-schema"))
            alias_rows.update((system,*x) for x in aliases)
            edges=Counter()
            for a,b,n,_ in pre_edges:
                u,v=canonical(system,a),canonical(system,b)
                if u!=v and system!="SS":
                    prot=("gRPC" if system=="OB" and u in base.ROLES["OB"] and v in base.ROLES["OB"]
                          else tt.get((u,v),"unknown") if system=="TT" else "unknown")
                    edges[u,v,"observed",prot]+=n
            if system=="SS":
                edges.update({(r["src"],r["dst"],"documented",r["protocol"] or "unknown"):1 for r in docs if r["system"]==system})
            graph=nx.DiGraph()
            graph.add_nodes_from(name for _,name,mod in aliases if mod!="log-template-schema")
            graph.add_edges_from((u,v) for u,v,_,_ in edges)
            nodes={name:base.opaque(key,f"{token}:{name}") for name in graph}
            topology=sorted((nodes[u],nodes[v],source,prot,n) for (u,v,source,prot),n in edges.items())
            root_name=canonical(system,case.get("root_service",""))
            distances=nx.single_source_shortest_path_length(graph,root_name) if root_name in graph else {}
            impact={}
            late=values["late",0]
            for name,hops in distances.items():
                if not hops or any(not any((i,ch) in late.get(name,{}) for ch in base.CHANNELS) for i in range(len(LATE))):
                    continue
                scores=[max(late[name].get((i,ch),0) for ch in base.CHANNELS) for i in range(len(LATE))]
                onset=next((LATE[i][0] for i in range(len(LATE)-1) if min(scores[i:i+2])>=3),None)
                impact[nodes[name]]={"affected":onset is not None,"onset_seconds":onset,"hops":hops,"label_source":"measured-from-metrics"}
            ranks={t:i+1 for i,t in enumerate(sorted({x["onset_seconds"] for x in impact.values() if x["affected"]}))}
            for x in impact.values():
                x["onset_order"]=ranks.get(x["onset_seconds"])
            roles={}
            for name,nid in nodes.items():
                role=documented_role(system,name)
                if role:
                    roles[nid]={"architecture":role[0],"function":role[1],"source_url":role[2],"label_source":"documented-architecture"}
                    role_rows.add((system,name,*role,"documented-architecture"))
            order=("normal","fault") if hmac.digest(key,token.encode(),hashlib.sha256)[0]%2==0 else ("fault","normal")
            incident=[]
            pair=[]
            valid_widths={}
            def frame_seq(name,side,width):
                features=values[side,width].get(name,{})
                return [[features.get((i,ch)) for ch in base.CHANNELS] for i in range(OBS//width)]
            def frame_missing(name,side,width):
                features=values[side,width].get(name,{})
                return [[int(features.get((i,ch)) is None) for ch in base.CHANNELS] for i in range(OBS//width)]
            for name,nid in sorted(nodes.items(),key=lambda item:item[1]):
                center=[anchor.get(name,{}).get(ch) for ch in base.CHANNELS]
                center_missing=[int(x is None) for x in center]
                incident.append({"id":nid,"anchor":center,"anchor_missing":center_missing,
                                 "frames":{str(w):frame_seq(name,"fault",w) for w in WIDTHS},
                                 "missing":{str(w):frame_missing(name,"fault",w) for w in WIDTHS}})
                pair.append({"id":nid,"anchor":center,
                             "anchor_missing":center_missing,
                             "values":{str(w):[frame_seq(name,side,w) for side in order] for w in WIDTHS},
                             "missing":{str(w):[frame_missing(name,side,w) for side in order] for w in WIDTHS}})
            for width in WIDTHS:
                k=OBS//width
                obs=stats[system,width]
                obs.update(cases=1,nodes=len(nodes),edges=len(edges),complete_impact=sum(x["affected"] for x in impact.values()))
                ready={}
                for side in ("normal","fault"):
                    stop=0 if side=="normal" else OBS
                    first=stop-OBS
                    eligible=[values[side,width].get(name,{}) for name in nodes]
                    cover=[sum(any((i,ch) in f for ch in base.CHANNELS) for f in eligible) for i in range(k)]
                    ready[side]=all(cover)
                    impossible=sum(n for i,(n,tail) in enumerate(audit[side,width]) if tail is not None and tail>=first+(i+1)*width)
                    if impossible or (last is not None and last>=injection*1_000_000):
                        raise ValueError(f"Temporal overlap in case {ident}")
                    audits.append((token,system,dataset,width,side,sum(n for n,_ in audit[side,width]),
                                   max((x for _,x in audit[side,width] if x is not None),default=None),impossible))
                    obs[f"{side}_node_frames_observed"]+=sum(cover)
                    obs[f"{side}_node_frames_above_3"]+=sum(
                        any(f.get((i,ch),0)>=3 for ch in base.CHANNELS) for i in range(k) for f in eligible
                    )
                    obs[f"{side}_node_frames_possible"]+=len(nodes)*k
                    obs[f"{side}_node_sequences_complete"]+=sum(all(any((i,ch) in f for ch in base.CHANNELS) for i in range(k)) for f in eligible)
                valid_widths[str(width)]=all(ready.values())
                obs["paired_cases"]+=int(valid_widths[str(width)])
                if valid_widths[str(width)] and capture_start is not None:
                    timing[system,width].append((-30-capture_start,30-capture_start))
            graph_ref=f"graphs/{token}.json"
            n,tail=audit["anchor",0][0]
            if tail is not None and tail >= ANCHOR[1]:
                raise ValueError(f"Anchor overlap in case {ident}")
            audits.append((token,system,dataset,0,"anchor",n,tail,0))
            base.write_json(out/graph_ref,{"case":token,"nodes":sorted(nodes.values()),"edges":topology})
            base.write_json(out/"inputs"/f"{token}.json",{"case":token,"graph":graph_ref,"nodes":incident})
            base.write_json(out/"gnn1-inputs"/f"{token}.json",{"case":token,"graph":graph_ref,"nodes":pair})
            target={"case":token,"gnn0":roles,"gnn1":[int(side=="fault") for side in order],
                    "gnn1_eligible_by_width":valid_widths,"gnn2":nodes.get(root_name),"gnn_p":impact}
            (out/"sealed-targets"/f"{token}.bin").write_bytes(cipher.encrypt(json.dumps(target).encode()))
        print(path.parent.name,"prepared",flush=True)
    csv_out(out/"ALIASES.csv",["system","raw","canonical","modality"],sorted(alias_rows))
    csv_out(out/"ROLES.csv",["system","canonical","architecture","function","source_url","label_source"],sorted(role_rows))
    csv_out(out/"TIMING_METADATA.csv",["case","dataset","system","median_metric_period_s","metric_resolution_s","first_metric_relative_s","last_metric_relative_s","injection_duration_s","duration_source"],timeline)
    csv_out(out/"CUTOFF_AUDIT.csv",["case","system","dataset","width_seconds","side","input_rows","last_input_relative_s","violations"],audits)
    split_path=reg/"SPLITS.csv"
    split_rows=base.rows(split_path) if split_path.exists() else []
    csv_out(out/"FOLDS.csv",["axis","family","case","partition"],
            [(r["axis"],r["held_family"],mapping[r["case_id"]],r["partition"]) for r in split_rows])
    summary=[]
    for (system,width),x in sorted(stats.items()):
        p=np.array(timing[system,width])
        if data_only:
            summary.append({"system":system,"width_seconds":width,"K":OBS//width,**x,
                            "position_auc":None,"position_paired_win":None,
                            "position_metrics_status":"not-computed-data-only"})
        else:
            win= (p[:,1,None]>p[None,:,0]).mean() if len(p) else None
            tie= (p[:,1,None]==p[None,:,0]).mean() if len(p) else None
            summary.append({"system":system,"width_seconds":width,"K":OBS//width,**x,
                            "position_auc":float(win+.5*tie) if len(p) else None,
                            "position_paired_win": float((p[:,1]>p[:,0]).mean()) if len(p) else None})
    base.write_json(out/"SUMMARY.json",{"sensitivity":summary,"violations":sum(r[-1] for r in audits),
                   "no_width_selected":True,"missing_injection_duration":sum(r[-2] is None for r in timeline)})
    files=[f for f in out.rglob("*") if f.is_file()]
    base.write_json(out/"SEAL.json",{f.relative_to(out).as_posix():base.digest(f) for f in files})
    (out/"SEAL.sha256").write_text(base.digest(out/"SEAL.json")+"\n",encoding="ascii")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("previous",type=Path,nargs="?",default=Path("."))
    p.add_argument("out",type=Path)
    p.add_argument("--data-only",action="store_true",help="Prepare external snapshots without a fold assignment")
    a=p.parse_args()
    run(a.root,a.previous,a.out,data_only=a.data_only)
