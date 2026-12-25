"""Evaluate new locked independent checkpoints once on never-scored bundles."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

import independent_v1_train as train
from independent_v1_data import OUT, development, disk_guard
from independent_v1_runner import ensemble
from run_dec04_gnn0_resolver import cluster_draws
from run_independent_audit_experiments import AUDIT, MODES, audited_pair, inputs, select_development, select_forest
from split_v2_sprint_common import RUNS, TZ, finish, key, read, sha, status, write


def predict(task,data,artifact,graph=True):
    x,_=data.scaled(None,task,artifact["scalar"])
    idx=np.arange(len(data.rows))
    outputs=[]
    for weights in artifact["models"]:
        model=train.Head(x.shape[-1],task,artifact["config"],graph=graph)
        model.load_state_dict(weights)
        outputs.append(train.raw(model,data,x,idx))
    return np.mean(outputs,axis=0)


def fit_final_comparators(task,data,out):
    ids=np.arange(len(data.rows))
    rf_cfg,rf_trials=select_forest(task,data,ids,2026120488)
    forest=RandomForestClassifier(random_state=train.SEEDS[0],n_jobs=1,**rf_cfg)
    if task=="gnn2":
        x=np.concatenate([r.baseline for r in data.rows])
        y=np.concatenate([np.arange(n)==label for n,label in zip(data.size,data.y,strict=True)])
    else:
        x=np.stack([r.baseline for r in data.rows])
        y=data.y
    forest.fit(x,y)
    disk_guard()
    joblib.dump(forest,out/f"{task}-rf.joblib")
    state={"rf_config":rf_cfg,"rf_trials":rf_trials}
    mlp=None
    if task in ("gnn0","gnn2"):
        cfg,trials=select_development(task,data,False,ids,2026120549)
        models,_,_,scalar=ensemble(task,data,ids,ids,cfg,12,False)
        mlp={"config":cfg,"models":[m.state_dict() for m in models],"scalar":scalar}
        disk_guard()
        torch.save(mlp,out/f"{task}-mlp.pt")
        state.update(mlp_config=cfg,mlp_trials=trials)
    write(out/f"{task}-selection.json",state)
    return forest,mlp


def predict_forest(task,data,forest):
    if task=="gnn2":
        output=np.zeros(data.present.shape)
        values=forest.predict_proba(np.concatenate([r.baseline for r in data.rows]))[:,1]
        output[data.present]=values
        return output
    p=forest.predict_proba(np.stack([r.baseline for r in data.rows]))
    if task=="gnn1":
        return p[:,list(forest.classes_).index(1)]
    output=np.zeros((len(data.rows),26))
    output[:,forest.classes_]=p
    return output


def checked_ci(task,data,p):
    idx=np.arange(len(data.rows))
    point=train.metrics(task,data,p,idx)
    draws=[train.metrics(task,data,p[sub],sub) for sub in cluster_draws(data.keys,1000)
           if task!="gnn1" or len(set(data.y[sub]))==2]
    intervals={}
    adjustment={}
    for name,value in point.items():
        sample=[d[name] for d in draws if d[name] is not None]
        if value is None or not sample:
            continue
        lo,hi=np.quantile(sample,[.025,.975])
        if name=="macro_f1":
            # The fixed 26-class statistic is used even when a draw omits a class.
            lo,hi=2*value-hi,2*value-lo
        adjustment[name]=bool(not lo<=value<=hi)
        intervals[name]=[max(0.,min(float(lo),value)),min(1.,max(float(hi),value))]
        assert intervals[name][0]<=value<=intervals[name][1]
    return {"support":train.n_support(data,idx),"metrics":point,"ci":intervals,
            "interval_expanded_to_include_point":adjustment}


def main():
    disk_guard()
    torch.set_num_threads(1)
    collection=RUNS/"independent-test-fresh-2-v1"
    sealed=read(collection/"report.json")
    if sealed["status"]!="LOCKED" or sealed["support"]["rows"]<150:
        raise ValueError("Fresh-2 was not sealed with at least 150 histories")
    out=AUDIT/"test-fresh-2-once"
    if out.exists():
        raise FileExistsError("Fresh-2 evaluation has already been initialized")
    paths={task:AUDIT/f"{task}-tune"/"checkpoint.pt" for task in MODES}
    for path in paths.values():
        if sha(path)!=read(path.parent/"manifest.json")["files"][path.name]:
            raise ValueError("Tuned checkpoint incomplete or changed")
    hashes={k:sha(v) for k,v in paths.items()}
    models={k:torch.load(v,weights_only=True) for k,v in paths.items()}
    references={}
    for task,mode in MODES.items():
        path=OUT/task/"checkpoint.pt"
        digest=sha(path)
        if digest!=read(path.parent/"manifest.json")["files"][path.name]:
            raise ValueError("Independent v1 checkpoint changed")
        checkpoint=torch.load(path,weights_only=True)
        state=checkpoint["models"][mode]
        references[task]={"config":checkpoint["config"],"models":state["weights"],"scalar":state["scalar"]}
        hashes[f"{task}-independent-v1"]=digest
    development_rows,origin,source=development()
    comparator_dir=AUDIT/"fresh-2-locked-comparators"
    comparators={}
    if (comparator_dir/"manifest.json").exists():
        manifest=read(comparator_dir/"manifest.json")["files"]
        if any(sha(comparator_dir/name)!=digest for name,digest in manifest.items()):
            raise ValueError("Frozen comparator changed")
        for task in MODES:
            forest=joblib.load(comparator_dir/f"{task}-rf.joblib")
            path=comparator_dir/f"{task}-mlp.pt"
            mlp=torch.load(path,weights_only=True) if path.exists() else None
            comparators[task]=(forest,mlp)
    else:
        comparator_dir.mkdir()
        for task in MODES:
            data,_,_,_=inputs(task,development_rows,origin,source,include_variants=False)
            comparators[task]=fit_final_comparators(task,data,comparator_dir)
        finish(comparator_dir)
    hashes["matched_comparators"]=sha(comparator_dir/"manifest.json")
    train_rows=[r for r,label in zip(development_rows,origin,strict=True) if label=="train-v2"]
    train_origin=np.full(len(train_rows),"train-v2")
    for task in MODES:
        data,_,_,_=inputs(task,train_rows,train_origin,source,include_variants=False)
        predict(task,data,models[task])
    prior_keys=set()
    prior_bundles=set(source["source_manifests_sha256"])
    for csv_path in (RUNS/"split-v2/splits.csv",RUNS/"data-expansion-v3-eval-v1/splits.csv"):
        with csv_path.open(encoding="utf-8-sig",newline="") as stream:
            prior_keys.update(record["key"] for record in csv.DictReader(stream))
    new_bundles={m["name"]:m["source_manifest_sha256"] for m in sealed["bundles"]}
    if prior_bundles & new_bundles.keys():
        raise ValueError("Fresh-2 reused prior bundles")
    fresh_keys=set()
    for bundle in new_bundles:
        with (collection/"built"/bundle/"label-review.csv").open(encoding="utf-8-sig",newline="") as stream:
            fresh_keys.update(key(record["group_id"]) for record in csv.DictReader(stream))
    if prior_keys & fresh_keys or len(fresh_keys)!=sealed["support"]["keys"]:
        raise ValueError("Fresh-2 key metadata does not reconcile with the sealed cohort")
    source["source_manifests_sha256"].update(new_bundles)
    disk_guard()
    out.mkdir()
    scripts=Path(__file__).resolve().parent
    code_paths=("evaluate_independent_fresh2_once.py","run_independent_audit_experiments.py",
                "independent_v1_features.py","independent_v1_train.py","independent_v1_data.py")
    write(out/"configuration-lock.json",{"checkpoint_hashes":hashes,"sealed_sha256":sealed["sealed_sha256"],
        "fresh_keys":len(fresh_keys),"fresh_bundles":len(new_bundles),
        "code_sha256":{name:sha(scripts/name) for name in code_paths},
        "macro_f1_class_count":26,"bootstrap":"fixed-class basic for macro F1, percentile otherwise; point inclusion checked"})
    write(out/"OPENED.json",{"time":datetime.now(TZ).isoformat(),"evaluation_count":1,
                             "lock_sha256":sha(out/"configuration-lock.json")})
    try:
        raw=(collection/"test-fresh-2.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest()!=sealed["sealed_sha256"]:
            raise ValueError("Sealed Test checksum mismatch")
        records=[json.loads(l) for l in raw.splitlines()]
        pairs=[(r["history"],r["proposal"]) for r in records]
        if prior_keys & {key(r["group_id"]) for r,_ in pairs}:
            raise ValueError("Fresh-2 reused a previously recorded normalized key")
        results={}
        for task in MODES:
            data,_,_,_=inputs(task,pairs,np.full(len(pairs),"test-fresh-2"),source,include_variants=False)
            p=predict(task,data,models[task])
            baseline=predict(task,data,references[task])
            results[task]=checked_ci(task,data,p)
            results[task]["independent_v1_reference"]=checked_ci(task,data,baseline)
            forest,mlp=comparators[task]
            rf=predict_forest(task,data,forest)
            results[task]["tuned_rf"]=checked_ci(task,data,rf)
            idx=np.arange(len(data.rows))
            results[task]["tuned_rf"]["paired_model_minus_baseline_ci"]=audited_pair(task,data,p,rf,idx)["paired_model_minus_rf_ci95"]
            saved={"logits":p,"independent_v1_logits":baseline,"tuned_rf_scores":rf,
                   "truth":data.y,"keys":data.keys,"sizes":data.size}
            if mlp is not None:
                score=predict(task,data,mlp,graph=False)
                results[task]["tuned_mlp"]=checked_ci(task,data,score)
                results[task]["tuned_mlp"]["paired_model_minus_baseline_ci"]=audited_pair(task,data,p,score,idx)["paired_model_minus_rf_ci95"]
                saved["tuned_mlp_logits"]=score
            disk_guard()
            np.savez_compressed(out/f"{task}-predictions.npz",**saved)
        write(out/"report.json",{"status":"RAN","models":results,
            "scope":"development proxy; clean by unseen bundles; same scenario generator"})
    except Exception as exc:
        write(out/"report.json",{"status":"BLOCKED","reason":str(exc),"retry_permitted":False})
        raise
    finally:
        finish(out)
    status("Independent audit fresh-2 scored exactly once after final checkpoint lock.")


if __name__=="__main__":
    main()
