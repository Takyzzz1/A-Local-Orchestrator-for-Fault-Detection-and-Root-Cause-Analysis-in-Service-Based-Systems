"""Build label-free RCAEval views for the temporal LogRCA application stages."""
import json
import pickle
from collections import defaultdict

import numpy as np

import replay_rcaeval_blind_dev as blind
import prepare_rcaeval_temporal as temporal
from prepare_rcaeval_phase1 import canonical, opaque
from pretrain_rcaeval_gnn_app import OUT

CACHE=OUT/"TEMPORAL_FEATURES.pkl"


def encode(anchor, f30, f15):
    anchor=np.asarray(anchor,dtype=float)
    f30=np.asarray(f30,dtype=float)
    f15=np.asarray(f15,dtype=float)
    first=np.where((f15>=3).any(axis=2),np.arange(4)[None,:],4).min(axis=1)
    any_=np.isfinite(f15).any(axis=(1,2))
    max_z=np.max(np.where(np.isfinite(f30),f30,0),axis=1)
    mask=np.isfinite(f30).any(axis=1)
    return np.column_stack((np.log1p(max_z),mask,np.nan_to_num(anchor,nan=0),np.isfinite(anchor),
        np.log1p(np.nan_to_num(f30,nan=0)).reshape(len(anchor),-1),np.isfinite(f30).reshape(len(anchor),-1),
        first/4,first<4,any_)).astype(np.float32)


def prepare():
    folds=blind.read(blind.PHASE/"SPLITS.json")["folds"]
    cases={c for item in folds for name in ("fit","val") for c in item[name]}
    seal=blind.phase.pilot.common.manifest(blind.SOURCE)
    key=blind.phase.pilot.common.verified(blind.SOURCE,seal,"scorer-key").read_bytes()
    index=blind.observation_index(key,cases)
    clock=defaultdict(list)
    for row in blind.rows(blind.phase.pilot.common.verified(blind.SOURCE,seal,"CUTOFF_AUDIT.csv")):
        clock[row["case"]].append(row)
    result={}
    for case,obs in index.items():
        blind.phase.pilot.check_resources(blind.BASE)
        ids,early=blind.build_inputs(case,obs,key,seal,clock[case])
        s=blind.SOURCE
        view=blind.read(blind.phase.pilot.common.verified(s,seal,f"inputs/{case}.json"))
        paired=blind.read(blind.phase.pilot.common.verified(s,seal,f"gnn1-inputs/{case}.json"))
        lookup={n["id"]:n for n in paired["nodes"]}
        a=np.asarray([lookup[i]["anchor"] for i in ids],dtype=float)
        fault=[]
        legacy=[]
        for slot in (0,1):
            f30=np.asarray([lookup[i]["values"]["30"][slot] for i in ids],dtype=float)
            f15=np.asarray([lookup[i]["values"]["15"][slot] for i in ids],dtype=float)
            assert np.isfinite(f30).any(axis=(0,2)).all()
            fault.append(encode(a,f30,f15))
            legacy.append(blind.phase.pilot.diagnostic_features((case,0,early["edges"],a,f30,None),"GNN1")[0][0])
        z_key=obs.injection-120
        _,anchor,values,audit,_,_=temporal.temporal_metrics(obs.metrics,obs.system,z_key)
        p_anchor={opaque(key,f"{case}:{n}"):v for n,v in anchor.items()}
        anc=np.asarray([[p_anchor.get(i,{}).get(ch,np.nan) for ch in blind.phase.CHANNELS] for i in ids])
        placebo=[]
        for kind in ("normal","fault"):
            def windows(w):
                last=audit[kind,w]
                assert all(t is None or t+(z_key-obs.injection)<-60 for _,t in last)
                by={opaque(key,f"{case}:{n}"):v for n,v in values[kind,w].items()}
                return [[[by.get(i,{}).get((j,c),np.nan) for c in blind.phase.CHANNELS] for j in range(60//w)] for i in ids]
            f30=windows(30)
            placebo.append(encode(anc,f30,windows(15)) if np.isfinite(f30).any(axis=(0,2)).all() else None)
        f15=np.asarray([n["frames"]["15"] for n in view["nodes"]],dtype=float)
        f30=early["frames"]
        anchor=early["anchor"]
        old=blind.phase.pilot.diagnostic_features((case,0,early["edges"],anchor,f30,None),"GNN2")[0]
        result[case]=dict(ids=ids,system=obs.system,edges=early["edges"],fault=fault,placebo=placebo,
            legacy_fault=legacy,root=encode(anchor,f30,f15),anchor=anchor,frames=f30,static=early["static"],
            old_root=np.column_stack((old[:,:21],old[:,-1],early["static"])),
            max_z=np.max(np.where(np.isfinite(early["uncapped"]),early["uncapped"],-1),axis=(1,2)))
        if len(result)%100==0:print(f"Unlabeled temporal input: {len(result)} cases",flush=True)
    return result


def cache():
    if not CACHE.exists():
        data=prepare()
        with CACHE.open("xb") as f:
            pickle.dump(data,f)
        CACHE.with_suffix(".sha256").write_text(blind.digest(CACHE)+"\n",encoding="ascii")
    if blind.digest(CACHE)!=CACHE.with_suffix(".sha256").read_text().strip():
        raise ValueError("Prediction cache digest mismatch")
    # This cache is local, built above, and checked against its stored digest before decoding.
    with CACHE.open("rb") as f:
        return pickle.load(f)
