"""Train listwise root ranking and the authoritative-class sequential comparator."""
import json
from collections import Counter

import numpy as np
import torch
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

from run_dec04_gnn2_nested import candidate_features, fit_ranker, rank_scores, summary
from run_dec04_gnn1_nested import CONFIGS, temporal_floor, prepare, train_model
from split_v2_sprint_common import DATASET, RUNS, SCOPE, check_deadline, counts, csv_write, family, finish, key, load_split, read, status, write
from train_gnn2_dkg_26_proxy import RootGATv2, anomaly_inputs_for_root
from train_split_v2_gnn0 import enrich, infer as gnn0_infer, predict_mlp, resolve, structural_frames, train_mlp, vectorize
from train_split_v2_gnn1 import SEEDS, inputs

OUT=RUNS/"split-v2-gnn2-v1"


def build_candidates(records,classes,base):
    cases={}
    for i,(r,a) in enumerate(records):
        if a["proposed_label"]!="fault" or a["label_pointer"]!="/phases/fault/confirmed":
            continue
        descriptor=anomaly_inputs_for_root(DATASET,r,classes,base)
        if descriptor is not None:
            cases[i]=descriptor
    if len({records[i][0]["group_id"] for i in cases})!=len(cases):
        raise ValueError("Candidate set contains repeated incident groups")
    return cases


def case_proposals(records,descriptors):
    batch=[]
    offsets={}
    for i,d in descriptors.items():
        r,a=records[i]
        first=len(batch)
        for uid in d["candidate_ids"]:
            batch.append(({**r,"target_entity_id":uid,"target_entity_class":d["candidate_classes"][uid]},a))
        offsets[i]=slice(first,len(batch))
    return batch,offsets


def candidate_type_scores(train,records,descriptors,checkpoint,fit_only=False):
    batch,offsets=case_proposals(records,descriptors)
    rows=[r for r,_ in batch]
    classes=checkpoint["classes"]
    if not fit_only:
        raw,p,(_,_,verified,_)=gnn0_infer(batch,checkpoint)
    else:
        source=[r for r,_ in train]
        frames,_=structural_frames(source+rows)
        eligible=enrich(source,frames[:len(source)])
        transformed=enrich(rows,frames[len(source):])
        target=np.array([classes.index(r["target_entity_class"]) for r in eligible])
        group=np.array([key(r["group_id"]) for r in eligible])
        raw=np.zeros((len(rows),len(classes)))
        eligible_ids=np.arange(len(source))
        for fit,hold in GroupKFold(5).split(eligible_ids,target,group):
            held_keys=set(group[hold])
            ix=np.array([j for j,r in enumerate(rows) if key(r["group_id"]) in held_keys],dtype=int)
            if not len(ix):
                continue
            vocab=sorted({v for i in fit for v in eligible[i]["structural_paths"]})
            x=vectorize(eligible,vocab)
            mlps=[train_mlp(x[fit],target[fit],s,len(classes))[0] for s in SEEDS]
            raw[ix]=predict_mlp(mlps,vectorize([transformed[j] for j in ix],vocab))
        p=softmax(raw/checkpoint["temperature"],axis=1)
        _,_,verified,_=resolve(rows,classes)
    assigned=np.where(verified>=0,verified,np.where(p.max(1)>=checkpoint["confidence"],p.argmax(1),-1))
    return {i:{"logits":raw[ix],"resolver_or_model":assigned[ix],"resolver":verified[ix]}
            for i,ix in offsets.items()}


def enrich_case(case,r,types):
    c={**case,"candidate_logits":types["logits"],"classes_authoritative":types["resolver_or_model"],
       "key":key(r["group_id"]),"family":family(r["source_bundle"]),"prediction_time":r["prediction_time"],
       "cutoff":r["windows"][-1]["cutoff"]}
    return c


def x_for_seq(c,count):
    x=np.zeros((len(c["classes"]),count),dtype=np.float32)
    indices=c["classes_authoritative"]
    known=np.flatnonzero(indices>=0)
    x[known,indices[known]]=1.
    return torch.column_stack((c["x"],torch.from_numpy(x)))


def scores_for_ranker(models,c,seq,classes):
    x=x_for_seq(c,len(classes)) if seq else c["x"]
    with torch.inference_mode():
        return np.mean([m(x,c["edges"]).numpy() for m in models],axis=0)


def instantiate(states,width):
    models=[]
    for state in states:
        m=RootGATv2(width,hidden=24)
        m.load_state_dict(state)
        m.eval()
        models.append(m)
    return models


def evaluate(cases,base,seq,prior,classes):
    items=[]
    raw=[]
    for c in cases:
        primary=scores_for_ranker(base,c,False,classes)
        sequential=scores_for_ranker(seq,c,True,classes)
        all_scores={"P0_listwise":primary,"Sequential":sequential,
                "class_prior":np.array([prior.get(k,0) for k in c["classes"]]),"anomaly_only":c["anomaly"],
                "symptom_distance_only":c["distance"],"random":np.zeros(len(c["classes"]))}
        raw.append((primary,sequential))
        items.append({**c,"root_class":c["classes"][c["root"]],
                      "metrics":{name:rank_scores(p,c["root"]).tolist() for name,p in all_scores.items()}})
    return items,raw


def aggregate(items,train_keys,legacy_keys):
    def section(rr):
        if not rr:
            return {"status":"NOT ESTIMABLE","incidents":0}
        return {**summary(rr),"keys":len({r["key"] for r in rr}),"bundles":len({r["bundle"] for r in rr}),
                "families":len({r["family"] for r in rr}),
                "root_classes":len({r["root_class"] for r in rr}),
                "mean_candidates":float(np.mean([len(r["classes"]) for r in rr]))}
    return {"all":section(items),"v2_key_seen":section([c for c in items if c["key"] in train_keys]),
            "v2_key_unseen":section([c for c in items if c["key"] not in train_keys]),
            "legacy_key_seen":section([c for c in items if c["key"] in legacy_keys]),
            "legacy_key_unseen":section([c for c in items if c["key"] not in legacy_keys])}


def fixed_case_inputs(records,gnn0,g1):
    base=len(read(DATASET/"report.json")["model_feature_columns"])
    desc=build_candidates(records,gnn0["classes"],base)
    if not desc:
        return [],desc
    typed=candidate_type_scores([],records,desc,gnn0)
    cases=[enrich_case(candidate_features(d,records[i][0],g1["outer"],g1["config"],g1["temperature"],base),
                       records[i][0],typed[i]) for i,d in desc.items()]
    return cases,desc


def main():
    check_deadline()
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(1)
    assert (RUNS/"split-v2-gnn1-v1/manifest.json").is_file()
    train,val=(load_split(s) for s in ("train","validation"))
    gnn0=torch.load(RUNS/"split-v2-gnn0-v1/checkpoint.pt",weights_only=True)
    g1=torch.load(RUNS/"split-v2-gnn1-v1/telemetry_only.pt",weights_only=True)
    classes=gnn0["classes"]
    base_width=len(read(DATASET/"report.json")["model_feature_columns"])
    desc=build_candidates(train,classes,base_width)
    typed=candidate_type_scores(train,train,desc,gnn0,True)
    oof=[{i:m for m in models for i in m["indices"]} for models in g1["inner"]]
    indexed={i:enrich_case(candidate_features(d,train[i][0],[m[i] for m in oof],g1["config"],g1["temperature"],base_width),
                           train[i][0],typed[i]) for i,d in desc.items()}
    train_cases=list(indexed.values())
    val_cases,val_desc=fixed_case_inputs(val,gnn0,g1)
    prior=Counter(c["classes"][c["root"]] for c in train_cases)
    fit_models=[fit_ranker(train_cases,s,False) for s in SEEDS]
    seq_models=[fit_ranker([{**c,"x":x_for_seq(c,len(classes))} for c in train_cases],s,False) for s in SEEDS]
    evaluations,val_scores=evaluate(val_cases,fit_models,seq_models,prior,classes)
    histories,y,_,_=inputs(train)
    group=np.array([key(r["group_id"]) for r,_ in train])
    outer=list(GroupKFold(3).split(group,y,group))
    # Recreate detector scoring inside each ranker fit. The outer held key never enters its fit.
    rank_oof={}
    oof_config=CONFIGS[0]
    for train_idx,hold_idx in outer:
        check_deadline()
        nested_held=[i for i in hold_idx if i in desc]
        if not nested_held:
            continue
        own_fit={}
        for a,b in GroupKFold(2).split(train_idx,y[train_idx],group[train_idx]):
            a,b=train_idx[a],train_idx[b]
            floor=temporal_floor(histories,a,base_width)
            transformed={i:prepare(histories[i],train[i][0],base_width,floor,"telemetry_only") for i in a}
            # Fixed fit budget for the OOF ranking diagnostic, predeclared without consulting held labels.
            models=[train_model(transformed,y,a,None,s,oof_config,4)[0] for s in SEEDS]
            ck=[{"floor":floor,"state":m.state_dict()} for m in models]
            for i in b:
                if i in desc:
                    own_fit[i]=candidate_features(desc[i],train[i][0],ck,oof_config,1.,base_width)
        models=[fit_ranker(list(own_fit.values()),s,False) for s in SEEDS]
        floor=temporal_floor(histories,train_idx,base_width)
        transformed={i:prepare(histories[i],train[i][0],base_width,floor,"telemetry_only") for i in train_idx}
        models1=[train_model(transformed,y,train_idx,None,s,oof_config,4)[0] for s in SEEDS]
        ck=[{"floor":floor,"state":m.state_dict()} for m in models1]
        for i in nested_held:
            c=candidate_features(desc[i],train[i][0],ck,oof_config,1.,base_width)
            rank_oof[i]=scores_for_ranker(models,c,False,classes)
        print("root OOF fold",len(nested_held),flush=True)
    assert set(rank_oof)==set(desc)
    legacy=torch.load(RUNS/"gnn1-gnn2-gnn0-context-v1/rank-cases.pt",weights_only=True)
    legacy_keys={key(c["group_id"]) for c in legacy["train"]}
    train_keys={c["key"] for c in train_cases}
    OUT.mkdir()
    torch.save({"models":[m.state_dict() for m in fit_models],"seq":[m.state_dict() for m in seq_models],
                "prior":dict(prior),"classes":classes,"width":train_cases[0]["x"].shape[1],
                "train_keys":sorted(train_keys),"legacy_keys":sorted(legacy_keys)},OUT/"checkpoint.pt")
    with (OUT/"fusion-cases.json").open("x",encoding="utf-8") as f:
        packed={}
        for split,cs,ds,ss in (("train_oof",train_cases,desc,[(rank_oof[i],None) for i in desc]),
                               ("validation",val_cases,val_desc,val_scores)):
            packed[split]=[{"key":c["key"],"group":c["group"],"bundle":c["bundle"],"cutoff":c["cutoff"],
                           "prediction_time":c["prediction_time"],
                           "root":c["root"],"candidate_ids":d["candidate_ids"],"candidate_logits":c["candidate_logits"].tolist(),
                           "gnn1_raw":c["anomaly_raw"].tolist(),"gnn1_probability":c["anomaly"].tolist(),"x":c["x"].tolist(),
                           "p0_raw":p.tolist(),"p0_probability":softmax(p).tolist(),"p0_predicted_index":int(p.argmax()),
                           "sequential_raw":q.tolist() if q is not None else None} for c,d,(p,q) in zip(cs,ds.values(),ss,strict=True)]
        json.dump(packed,f)
    train_diag=[]
    for i,c in indexed.items():
        train_diag.append({**c,"root_class":c["classes"][c["root"]],
                    "metrics":{"P0_listwise":rank_scores(rank_oof[i],c["root"]).tolist()}})
    write(OUT/"report.json",{"status":"RAN","scope":SCOPE,"seeds":SEEDS,"protocol":"Train normalized-key grouped OOF for the ranker; Validation v2 uses three Train-fit GATv2 rankers. Listwise CE, 20 fixed epochs. Train candidate scores from GNN1 OOF; Train case diagnostic refits detector nested at four epochs.",
          "features":"Latest-to-earliest detector scores and onset, cutoff graph distance to measured timing excursion, neighbor anomaly, degree. Sequential uses resolved source class first, calibrated GNN0 otherwise.",
          "validation":aggregate(evaluations,train_keys,legacy_keys),"train_cv":aggregate(train_diag,set(),legacy_keys)})
    finish(OUT)
    status("C4 RAN · GNN2 listwise, bốn baseline, comparator tuần tự và lineage candidate; chuyển P0–P3.")


if __name__=="__main__":
    main()
