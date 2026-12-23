"""CPU-only GNN1 shortcut audit on a single frozen outer-dev split plan."""
from collections import Counter, defaultdict
import csv
import hashlib
import hmac
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from audit_rcaeval_rf import repeat_groups
import run_rcaeval_nested_dev as pilot

BASE=Path("runs/rcaeval-v2")
SRC=BASE/"phase1-taxonomy"
OUT=BASE/"gnn12-phaseA"
SEED=1305
WIDTH=30
ATTRS=("inject_mid_offset_s","elapsed_mid_s","elapsed_mid_fraction","window_duration_s",
       "timestamp_count","missing_cell_fraction")


def put(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,sort_keys=True)
        f.write("\n")


def csv_out(name,rows):
    with (OUT/name).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def assert_cutoff(timing):
    assert len(timing)==5
    for r in timing:
        end={"normal":0,"fault":60,"anchor":-60}[r["side"]]
        assert int(r["violations"])==0 and r["last_input_relative_s"]
        assert float(r["last_input_relative_s"])<end


def features(src,seal,key,case,allowed,timing,clock):
    if case not in allowed:
        raise ValueError("Outside scoped development partition")
    assert_cutoff(clock[case])
    go=pilot.common.read(pilot.common.verified(src,seal,f"graphs/{case}.json"))
    view=pilot.common.read(pilot.common.verified(src,seal,f"gnn1-inputs/{case}.json"))
    assert set(view)=={"case","graph","nodes"}
    nodes=view["nodes"]
    assert nodes and all(set(n)=={"id","anchor","values"} and set(n["values"])=={"15","30"} for n in nodes)
    index={n["id"]:i for i,n in enumerate(nodes)}
    edges=sorted({(index[a],index[b]) for a,b,*_ in go["edges"] if a in index and b in index})
    anchor=np.asarray([n["anchor"] for n in nodes],dtype=float)
    r=timing[case]
    first,last=float(r["first_metric_relative_s"]),float(r["last_metric_relative_s"])
    labels=(0,1) if hmac.digest(key,case.encode(),hashlib.sha256)[0]%2==0 else (1,0)
    clock_by_side={r["side"]:r for r in clock[case] if int(r["width_seconds"])==WIDTH}
    output=[]
    for slot,y in enumerate(labels):
        frame=np.asarray([n["values"][str(WIDTH)][slot] for n in nodes],dtype=float)
        if not np.isfinite(frame).any(axis=(0,2)).all():
            return []
        record=(case,y,edges,anchor,frame,None)
        diagnostic=pilot.diagnostic_features(record,"GNN1")[0][0]
        offset=30 if y else -30
        elapsed=offset-first
        attrs=(offset,elapsed,elapsed/(last-first),60,
               int(clock_by_side["fault" if y else "normal"]["input_rows"]),
               1-float(np.isfinite(frame).mean()))
        output.append((case,y,r["system"],attrs,diagnostic))
    return output


def make_splits(seal,key,timing):
    meta=repeat_groups(BASE,key)
    memberships=defaultdict(set)
    for r in pilot.common.rows(pilot.common.verified(SRC,seal,"FOLDS.csv")):
        if r["partition"]=="holdout":
            memberships[r["axis"],r["family"]].add(r["case"])
    assert len(memberships)==14 and set(meta)==set(timing)
    splits=[]
    for (axis,family),excluded in sorted(memberships.items()):
        allowed=sorted(set(timing)-excluded)
        groups={g:i for i,g in enumerate(sorted({meta[c][0] for c in allowed}))}
        ids=[groups[meta[c][0]] for c in allowed]
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(allowed,groups=ids))
        assert not {ids[i] for i in a} & {ids[i] for i in b}
        splits.append(dict(axis=axis,outer=family,outer_count=len(excluded),fit=[allowed[i] for i in a],val=[allowed[i] for i in b]))
    result={"seed":SEED,"splitter":"GroupShuffleSplit, one validation split per outer dev, 20% of repeat groups",
            "groups":"system + injection family + canonical injected service",
            "fold_source_sha256":pilot.common.digest(SRC/"FOLDS.csv"),"folds":splits}
    put(OUT/"SPLITS.json",result)
    (OUT/"SPLITS.sha256").write_text(pilot.common.digest(OUT/"SPLITS.json")+"\n",encoding="ascii")
    return splits


def evaluate(splits,seal,key,timing,clock):
    results=[]
    windows=[]
    cache={}
    for s in splits:
        allowed=set(s["fit"])|set(s["val"])
        for c in sorted(allowed):
            if c not in cache:
                pilot.check_resources(BASE)
                cache[c]=features(SRC,seal,key,c,allowed,timing,clock)
                assert cache[c], "No eligible pair in the registered 30-second data"
        fit=[item for c in s["fit"] for item in cache[c]]
        val=[item for c in s["val"] for item in cache[c]]
        a=np.asarray([r[3] for r in fit]); b=np.asarray([r[3] for r in val])
        x=np.asarray([r[4] for r in fit]); z=np.asarray([r[4] for r in val])
        labels=np.asarray([r[1] for r in fit]); truth=np.asarray([r[1] for r in val])
        specs={"RF_all":(np.column_stack([x,a]),np.column_stack([z,b])),
               "RF_no_position_time_length_counts":(x,z),
               "RF_position":(a[:,:3],b[:,:3]),
               "RF_capture_position_only":(a[:,1:3],b[:,1:3])}
        estimates={col:b[:,i] for i,col in enumerate(ATTRS)}
        for name,(u,v) in specs.items():
            rf=RandomForestClassifier(n_estimators=48,max_depth=5,n_jobs=1,random_state=SEED).fit(u,labels)
            estimates[name]=rf.predict_proba(v)[:,1]
        for sys in ["all",*sorted({r[2] for r in val})]:
            ix=np.asarray([i for i,r in enumerate(val) if sys=="all" or r[2]==sys])
            for name,p in estimates.items():
                q=truth[ix]
                auc=float(roc_auc_score(q,p[ix]))
                far=float(np.mean(p[ix][q==0]>=.5)) if name.startswith("RF_") else ""
                results.append(dict(axis=s["axis"],outer=s["outer"],system=sys,method=name,fit_cases=len(fit)//2,
                                    val_cases=len(ix)//2,auc=auc,auc_oriented=max(auc,1-auc),far=far))
            for y in (0,1):
                data=b[ix[truth[ix]==y]]
                for i,name in enumerate(ATTRS):
                    values=data[:,i]
                    windows.append(dict(axis=s["axis"],outer=s["outer"],system=sys,label=y,attribute=name,count=len(values),
                                        minimum=float(values.min()),median=float(np.median(values)),maximum=float(values.max()),
                                        mean=float(values.mean())))
        print(s["axis"],s["outer"],len(fit)//2,len(val)//2,flush=True)
    csv_out("GNN1_SHORTCUT.csv",results)
    csv_out("GNN1_WINDOWS.csv",windows)
    aggregates=[]
    for key in sorted({(r["system"],r["method"]) for r in results}):
        subset=[r for r in results if (r["system"],r["method"])==key]
        o=dict(system=key[0],method=key[1],folds=len(subset))
        for m in ("auc","auc_oriented","far"):
            y=[r[m] for r in subset if r[m]!=""]
            o[m+"_mean"]=float(np.mean(y)) if y else ""
            o[m+"_sd"]=float(np.std(y,ddof=1)) if len(y)>1 else ""
        aggregates.append(o)
    csv_out("GNN1_SHORTCUT_AGGREGATE.csv",aggregates)


def matching_feasibility(splits,timing):
    rows=[]
    for s in splits:
        for part in ("fit","val"):
            group=defaultdict(list)
            for case in s[part]:
                r=timing[case]
                group[r["system"],r["dataset"]].append(-float(r["first_metric_relative_s"]))
            for (system,dataset),lead in sorted(group.items()):
                # A positive starts at capture age lead_i. Negative at that age needs
                # all 60 monitored seconds to end before the other case's injection.
                eligible=sum(age>=180 and any(other>=age+60 for other in lead) for age in lead)
                rows.append(dict(axis=s["axis"],outer=s["outer"],partition=part,system=system,dataset=dataset,
                                 positive_windows=len(lead),upper_bound_matchable_positive=eligible,
                                 earliest_inject_age_s=min(lead),latest_inject_age_s=max(lead)))
    csv_out("MATCHED_WINDOW_FEASIBILITY.csv",rows)
    return rows


def main():
    pilot.check_resources(BASE)
    OUT.mkdir()
    seal=pilot.common.manifest(SRC)
    key=pilot.common.verified(SRC,seal,"scorer-key").read_bytes()
    timing={r["case"]:r for r in pilot.common.rows(pilot.common.verified(SRC,seal,"TIMING_METADATA.csv"))}
    clock=defaultdict(list)
    for r in pilot.common.rows(pilot.common.verified(SRC,seal,"CUTOFF_AUDIT.csv")):
        clock[r["case"]].append(r)
    splits=make_splits(seal,key,timing)
    evaluate(splits,seal,key,timing,clock)
    match=matching_feasibility(splits,timing)
    if any(x["system"]=="SS" and x["upper_bound_matchable_positive"] for x in match):
        raise ValueError("Unexpected Sock Shop overlap: review the counterfactual gate")
    put(OUT/"GATE.json",{"gnn1_position_gate":"stopped","reason":"No position-matched 60-second pre-injection controls within Sock Shop release strata; changing reference time does not change capture position or actual injection offset.","gnn2_run":False,"gatv2_timing_run":False})


if __name__=="__main__":
    main()
