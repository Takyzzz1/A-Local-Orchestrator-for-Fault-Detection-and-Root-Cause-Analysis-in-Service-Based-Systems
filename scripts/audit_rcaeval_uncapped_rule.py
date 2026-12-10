"""Uncapped per-channel max-z RCAEval development rule."""
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from cryptography.fernet import Fernet
from sklearn.model_selection import GroupKFold

import audit_rcaeval_rf as a
import prepare_rcaeval_temporal as temporal
import run_rcaeval_nested_dev as p


def z_by_channel(path, inj, system, width, side):
    source = pq.ParquetFile(path)
    schema = source.schema_arrow
    columns = {}
    for field in schema:
        if field.name.startswith("time__"):
            break
        service, sep, metric = field.name.partition("_")
        channel = a.phase.kind(metric)
        if (sep and channel in a.CHANNELS and not service.startswith(("gke-","worker-","k8s-"))
                and (pa.types.is_floating(field.type) or pa.types.is_integer(field.type))):
            columns[field.name] = (a.phase.canonical(system, service), a.CHANNELS.index(channel),
                                   metric.endswith(("-total","_total")))
    table = source.read(columns=["time",*columns])
    time = table["time"].to_numpy()-inj
    values = table.select(list(columns)).to_pandas(split_blocks=True).to_numpy(dtype=float)
    counters = [i for i, (_,_,counter) in enumerate(columns.values()) if counter]
    if counters:
        dy = np.diff(values[:,counters],axis=0,prepend=np.nan)
        dt = np.diff(time,prepend=np.nan)[:,None]
        values[:,counters] = np.divide(dy,dt,out=np.full_like(dy,np.nan),where=(dt>0)&(dy>=0))
    ref = values[(time>=-180)&(time<-60)]
    median = temporal.column_medians(ref)
    scale = np.maximum(np.maximum(1.4826*temporal.column_medians(np.abs(ref-median)),.01*np.abs(median)),1e-9)
    result = defaultdict(lambda: np.full((60//width,7), np.nan))
    for i,start in enumerate(range(side, side+60, width)):
        score = np.abs(temporal.column_medians(values[(time>=start)&(time<start+width)])-median)/scale
        for j,(name,channel,_) in enumerate(columns.values()):
            if np.isfinite(score[j]):
                result[name][i,channel]=np.fmax(result[name][i,channel],score[j])
    return result


def run():
    base = a.BASE
    root = base/"phase1-taxonomy"
    seal = p.common.manifest(root)
    key = p.common.verified(root,seal,"scorer-key").read_bytes()
    cipher=Fernet(key)
    meta=a.repeat_groups(base,key)
    mapping=defaultdict(set)
    for row in p.common.rows(p.common.verified(root,seal,"FOLDS.csv")):
        if row["partition"]=="holdout":
            mapping[row["axis"],row["family"]].add(row["case"])
    output=base/"rf-leakage-audit"
    spec={"code_sha256":p.common.digest(Path(__file__)), "baseline":"Uncapped robust absolute z maximum across matched observation frames. Per-channel or pooled maximum/persistence chosen only on GroupKFold train.", "width":30}
    p.common.write_json(output/"UNCAPPED_SPEC.json",spec)
    (output/"UNCAPPED_SPEC.sha256").write_text(p.common.digest(output/"UNCAPPED_SPEC.json")+"\n")
    cache={}
    summary=[]
    for (axis,outer), excluded in sorted(mapping.items()):
        allowed=set(meta)-excluded
        for c in sorted(allowed-cache.keys()):
            p.check_resources(base)
            group,path,inj=meta[c]
            records=p.load_case(root,seal,c,allowed,cipher,"GNN2")
            if not records:
                cache[c]=None
                continue
            z=z_by_channel(path,inj,group[0],30,0)
            by_id={a.phase.opaque(key,f"{c}:{service}"): seq for service,seq in z.items()}
            view=p.common.read(p.common.verified(root,seal,f"inputs/{c}.json"))
            r=records[0]
            value=np.asarray([by_id.get(n["id"],np.full((2,7),np.nan)) for n in view["nodes"]])
            clipped=np.minimum(value,30)
            if not np.allclose(clipped,r[4],rtol=1e-6,atol=1e-6,equal_nan=True):
                raise ValueError("Uncapped rule does not reproduce sealed clipped features")
            cache[c]=(*r[:4],value,r[-1])
        cases=[c for c in sorted(allowed) if cache[c] is not None]
        group_ids={g:i for i,g in enumerate(sorted({meta[c][0] for c in cases}))}
        groups=[group_ids[meta[c][0]] for c in cases]
        configs=[(tuple(range(7)),"max"),(tuple(range(7)),"persistent")]
        configs.extend(((i,),agg) for i in range(7) for agg in ("max","persistent"))
        for inner,(fit,val) in enumerate(GroupKFold(5).split(cases,groups=groups)):
            raise_if_overlap=set(groups[i] for i in fit)&set(groups[i] for i in val)
            assert not raise_if_overlap
            train=[cache[cases[i]] for i in fit]
            dev=[cache[cases[i]] for i in val]
            winner=max(configs,key=lambda cfg:a.score(train,a.rule_predictions(train,"GNN2",*cfg),"GNN2"))
            summary.append([axis,outer,inner,len(val),str(winner),
                            a.score(dev,a.rule_predictions(dev,"GNN2",*configs[0]),"GNN2"),
                            a.score(dev,a.rule_predictions(dev,"GNN2",*winner),"GNN2")])
        with (output/"UNCAPPED_RULE.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f)
            writer.writerow(["axis","outer","inner","count","selected_rule","all_max_hit1","selected_hit1"])
            writer.writerows(summary)
        print(axis,outer,len(cache),flush=True)


if __name__=="__main__":
    run()
