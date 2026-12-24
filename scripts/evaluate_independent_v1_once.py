"""Score both previously viewed Test partitions once, only after model/config freeze."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.special import expit, logit, softmax
from sklearn.ensemble import RandomForestClassifier

from calibrate_independent_v1 import confidence_scores, cp, grid_resolver
from evaluate_fresh_frozen_v2 import COLLECTION
from fuse_independent_v1 import BASE_MODE, FUSION, MODES, FusionHead, Joint, align, padded
from independent_v1_data import OUT, SEEDS, development, disk_guard, edge_audit, graph_inputs
from independent_v1_features import task_inputs
from independent_v1_train import Head, Packed, index_record, n_support, paired, raw
from run_dec04_gnn0_resolver import cluster_draws
from split_v2_sprint_common import SPLIT, TZ, finish, read, sha, status, write
from train_split_v2_gnn1 import score_report

RESULT=OUT/"test-second-look"
INFERENCE_SOURCES=("evaluate_independent_v1_once.py","independent_v1_data.py",
                   "independent_v1_features.py","independent_v1_train.py",
                   "calibrate_independent_v1.py","fuse_independent_v1.py")


def read_test_once(split,path,expected):
    marker=RESULT/f"OPENED-{split}.json"
    write(marker,{"time":datetime.now(TZ).isoformat(),"split":split,
                  "evaluation_count_for_checkpoint":1,"historical_view_count":1,
                  "configuration_sha256":sha(RESULT/"configuration-lock.json")})
    raw_bytes=path.read_bytes()
    if hashlib.sha256(raw_bytes).hexdigest()!=expected:
        raise ValueError("Test source checksum mismatch")
    values=[json.loads(line) for line in raw_bytes.splitlines()]
    return [(r["history"],r["proposal"]) for r in values]


def rf_fit(task,s):
    model=RandomForestClassifier(n_estimators=120,min_samples_leaf=3,random_state=SEEDS[0],n_jobs=1)
    if task=="gnn2":
        x=np.concatenate([r.baseline for r in s.rows])
        y=np.concatenate([np.arange(n)==label for n,label in zip(s.size,s.y,strict=True)])
    else:
        x=np.stack([r.baseline for r in s.rows])
        y=s.y
    return model.fit(x,y)


def rf_predict(task,s,m):
    if task=="gnn2":
        out=np.full((len(s.rows),s.x.shape[1]),-1e6)
        for i,r in enumerate(s.rows):
            out[i,:s.size[i]]=m.predict_proba(r.baseline)[:,1]
        return out
    p=m.predict_proba(np.stack([r.baseline for r in s.rows]))
    if task=="gnn1":
        return p[:,list(m.classes_).index(1)]
    out=np.zeros((len(p),26))
    out[:,m.classes_]=p
    return out


def p0_scores(task,s,artifact,mode,replacement=None):
    state=artifact["models"][mode]
    x,_=s.scaled(None,task,state["scalar"])
    all_z=[]
    for j,weights in enumerate(state["weights"]):
        graph=mode not in ("mlp","no_graph")
        model=Head(s.x.shape[-1],task,artifact["config"],graph=graph)
        model.load_state_dict(weights)
        if replacement is not None:
            model.out.load_state_dict(replacement[j])
        all_z.append(raw(model,s,x,np.arange(len(s.rows))))
    return np.asarray(all_z)


def p3_score(weights,x,arch,task):
    z=[]
    with torch.inference_mode():
        x=torch.as_tensor(x,dtype=torch.float32)
        for v in weights:
            model=FusionHead(x.shape[-1],arch,26 if task=="gnn0" else 1)
            model.load_state_dict(v)
            z.append(model.eval()(x).numpy())
    return np.mean(z,0)


def task_outputs(part,source,artifacts,rf,fusion,calibration):
    origin=np.full(len(part),"second-look")
    from independent_v1_features import graph_inputs as prior
    import independent_v1_features as adapters
    shared=graph_inputs(part,source)
    adapters.graph_inputs=lambda rows,source:shared
    modes={"gnn0":("gatv2","mlp"),"gnn1":("full","no_context","telemetry_only"),"gnn2":("gatv2","no_graph")}
    out={"scope":"development proxy; đã xem lần hai, chỉ tham khảo", "models":{},
         "dkg":edge_audit(part,shared[0])}
    packs={}; zbase={}
    for task, modeset in modes.items():
        out["models"][task]={}
        variants={}
        for name in modeset:
            s=Packed(task_inputs(task,part,origin,source,name)[0])
            z=p0_scores(task,s,artifacts[task],name).mean(0)
            variants[name]=z
            out["models"][task][name]={"support":n_support(s,np.arange(len(s.rows))),
                **paired(task,s,z,rf_predict(task,s,rf[task]),np.arange(len(s.rows)))}
            if task=="gnn1":
                a=calibration["gnn1"][name]
                out["models"][task][name]["far"]=score_report(part,s.y,shared[2],expit(z/a["temperature"]),a["thresholds"])
            if name==BASE_MODE[MODES.index(task)]:
                packs[task]=s
                zbase[task]=z
        matched=packs[task]
        same_task=(variants[modeset[0]]+variants[modeset[1]])/2
        idx=np.arange(len(matched.rows))
        out["models"][task]["same_task_logit_ablation"]={
            "variants":list(modeset[:2]),"weights":[.5,.5],"support":n_support(matched,idx),
            **paired(task,matched,same_task,rf_predict(task,matched,rf[task]),idx)}
    adapters.graph_inputs=prior
    a0,a1,a2=(packs[k] for k in MODES)
    anchor=align([index_record(r) for r in a0.rows],[index_record(r) for r in a2.rows])
    z0,z1,z2=(zbase[k] for k in MODES)
    rf_cal=calibration["gnn1"]["rf"]
    rf_logit=logit(np.clip(rf_predict("gnn1",a1,rf["gnn1"]),1e-7,1-1e-7))
    out["gnn1_rf_operating"]=score_report(part,a1.y,shared[2],expit(rf_logit/rf_cal["temperature"]),
                                          rf_cal["thresholds"])
    adj=calibration["gnn0"]
    class_p=softmax(z0/adj["temperature"],axis=1)
    resolver=grid_resolver(part,artifacts["gnn0"]["classes"],source)
    covered=resolver>=0
    f=(~covered)&(confidence_scores(class_p)[calibration["chosen_gnn0_fallback"]]>=adj["fallback"]["threshold"]) if adj["fallback"] else np.zeros(len(part),bool)
    pred=np.where(covered,resolver,np.where(f,class_p.argmax(1),-1))
    good=pred==a0.y
    accuracy=pred>=0
    groups=np.unique(a0.keys[covered])
    ci=cp(sum(bool((resolver[covered&(a0.keys==k)]==a0.y[covered&(a0.keys==k)]).all()) for k in groups),len(groups))
    draws=cluster_draws(a0.keys,500)
    out["hybrid"]={"resolver_coverage":float(covered.mean()),"resolver_accuracy":float((resolver[covered]==a0.y[covered]).mean()) if covered.any() else None,
                   "resolver_ci_exact_all_correct_keys":ci,"fallback_rows":int(f.sum()),"hybrid_coverage":float(accuracy.mean()),
                   "model_only_on_resolver_abstain":float((class_p[~covered].argmax(1)==a0.y[~covered]).mean()) if (~covered).any() else None,
                   "hybrid_accuracy_abstain_wrong":float(good.mean()),
                   "hybrid_accuracy_group_ci":np.quantile([good[ix].mean() for ix in draws],[.025,.975]).tolist()}
    entity=np.column_stack((z0,z1))
    root=padded(z2,entity[anchor])
    present=a2.present
    root_ohe=np.eye(26)[np.maximum(pred,0)]*(pred>=0)[:,None]
    seq=padded(z2,np.column_stack((root_ohe,z1))[anchor])
    result={}
    for mode in ("cnn","dense"):
        result[mode]={"gnn0":p3_score(fusion[mode]["gnn0"],entity,mode,"gnn0"),
                      "gnn1":p3_score(fusion[mode]["gnn1"],entity,mode,"gnn1"),
                      "gnn2":np.where(present,p3_score(fusion[mode]["gnn2"],root,mode,"gnn2"),-1e6)}
    result["sequential"]={"gnn2":np.where(present,p3_score(fusion["sequential"],seq,"dense","gnn2"),-1e6)}
    p2_inputs={k:p0_scores(k,packs[k],artifacts[k],mode,
                           [m["task_heads"][k] for m in fusion["p2"]])
               for k,mode in zip(MODES,BASE_MODE,strict=True)}
    pp={k:[] for k in MODES}
    with torch.inference_mode():
        for i,state in enumerate(fusion["p2"]):
            m=Joint().eval()
            m.load_state_dict(state["shared"])
            z=[torch.as_tensor(p2_inputs[k][i]) for k in MODES]
            first,second,h=m.entity(z[0],z[1])
            third=m.root(z[2],h[anchor],torch.as_tensor(present))
            for k,scores in zip(MODES,(first,second,third),strict=True):
                pp[k].append(scores.numpy())
    result["p2"]={k:np.mean(v,axis=0) for k,v in pp.items()}
    out["fusion"]={}
    for name,group in result.items():
        out["fusion"][name]={}
        for task,scores in group.items():
            s=packs[task]
            idx=np.arange(len(s.rows))
            out["fusion"][name][task]={"support":n_support(s,idx),**paired(task,s,scores,zbase[task],idx)}
    return out


def main():
    disk_guard()
    if (RESULT/"manifest.json").exists():
        raise FileExistsError("Second-look output already completed")
    rows,split,source=development()
    torch.set_num_threads(1)
    artifacts={}
    baselines={}
    hashes={}
    for task,mode in zip(MODES,BASE_MODE,strict=True):
        path=OUT/task/"checkpoint.pt"
        hashes[str(path.relative_to(OUT))]=sha(path)
        artifacts[task]=torch.load(path,weights_only=True)
    fp=FUSION/"checkpoint.pt"
    cp=OUT/"calibration.json"
    fusion=torch.load(fp,weights_only=True)
    calibration=read(cp)
    hashes[str(fp.relative_to(OUT))]=sha(fp)
    hashes[cp.name]=sha(cp)
    scripts=Path(__file__).resolve().parent
    code_hashes={name:sha(scripts/name) for name in INFERENCE_SOURCES}
    lock=RESULT/"configuration-lock.json"
    if lock.exists():
        for task in MODES:
            path=RESULT/f"{task}-rf.joblib"
            hashes[str(path.relative_to(OUT))]=sha(path)
        frozen=read(lock)
        if frozen["weights_and_calibration"]!=hashes or frozen["inference_code_sha256"]!=code_hashes:
            raise ValueError("Cannot resume with changed configuration")
        for task in MODES:
            baselines[task]=joblib.load(RESULT/f"{task}-rf.joblib")
    else:
        if RESULT.exists():
            raise FileExistsError("Incomplete lock initialization; Test has not opened")
        for task,mode in zip(MODES,BASE_MODE,strict=True):
            baselines[task]=rf_fit(task,Packed(task_inputs(task,rows,split,source,mode)[0]))
        # Exercise the frozen inference adapters before acquiring either Test lease.
        train_part=[row for row,origin in zip(rows,split,strict=True) if origin=="train-v2"]
        task_outputs(train_part,source,artifacts,baselines,fusion,calibration)
        disk_guard()
        RESULT.mkdir()
        for task,model in baselines.items():
            path=RESULT/f"{task}-rf.joblib"
            joblib.dump(model,path)
            hashes[str(path.relative_to(OUT))]=sha(path)
        write(lock,{"weights_and_calibration":hashes,"inference_code_sha256":code_hashes,"no_test_tuning":True})
    carved=read(SPLIT/"split-manifest.json")["files"]["test-carved.jsonl"]
    fresh=read(COLLECTION/"report.json")["files"]["test-fresh"]
    reports={}
    for name,path,expected in (("test-carved",SPLIT/"test-carved.jsonl",carved),
                                ("test-fresh",COLLECTION/"test-fresh.jsonl",fresh)):
        report_path=RESULT/f"{name}.json"
        if report_path.exists():
            report=read(report_path)
        elif (RESULT/f"OPENED-{name}.json").exists():
            report={"status":"BLOCKED","reason":"Interrupted after acquiring the one-shot lease","retry_permitted":False}
            write(report_path,report)
        else:
            disk_guard()
            status(f"Independent-v1 6 OPENED · {name} đã xem lần hai, một lần cho checkpoint mới.")
            try:
                part=read_test_once(name,path,expected)
                report=task_outputs(part,source,artifacts,baselines,fusion,calibration)
            except Exception as exc:
                report={"status":"BLOCKED","reason":str(exc),"retry_permitted":False}
            write(report_path,report)
        reports[name]={"status":report.get("status","RAN")}
    write(RESULT/"report.json",{"status":"RAN" if all(x["status"]=="RAN" for x in reports.values()) else "PARTIAL",
                                 "parts":reports,"fresh_2":"NOT RUN · optional; prioritize CPU/disk for nested study."})
    finish(RESULT)
    status("Independent-v1 6 đóng · Test second-look artifacts đã ghi, không chạy lại.")


if __name__=="__main__":
    main()
