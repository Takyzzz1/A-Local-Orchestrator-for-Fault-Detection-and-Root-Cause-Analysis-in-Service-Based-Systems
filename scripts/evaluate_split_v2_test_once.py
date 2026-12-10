"""Open the carved Test once after checkpoints and configuration have been locked."""
from datetime import datetime

import joblib
import numpy as np
import torch
from scipy.special import expit

from build_split_v2 import sha
from run_dec04_gnn2_nested import rank_scores
from split_v2_sprint_common import ROOT, RUNS, SCOPE, TZ, check_deadline, counts, family, finish, key, load_split, read, status, write
from train_split_v2_fusion import fault_metrics, predict, root_input, root_metrics
from train_split_v2_gnn0 import infer as gnn0_infer, metrics as gnn0_metrics
from train_split_v2_gnn1 import MODES, infer_neural, inputs, rf_features, rf_scores, score_report
from train_split_v2_gnn2 import aggregate, evaluate, fixed_case_inputs, instantiate

STAGES=("split-v2-gnn0-v1","split-v2-gnn1-v1","split-v2-gnn2-v1","mentor-protocol-p0-p3-v1")
OUT=RUNS/"final-test-v1"


def preflight():
    lock={}
    for stage in STAGES:
        d=RUNS/stage
        manifest=read(d/"manifest.json")
        for name,expected in manifest["files"].items():
            if sha(d/name)!=expected:
                raise ValueError(f"Frozen artifact changed: {stage}/{name}")
        lock[stage]={"manifest_sha256":sha(d/"manifest.json"),"artifact_digests":manifest["files"]}
    locked_code=("build_split_v2.py","split_v2_sprint_common.py","train_split_v2_gnn0.py",
                 "train_split_v2_gnn1.py","train_split_v2_gnn2.py","train_split_v2_fusion.py",
                 "run_dec04_gnn0_resolver.py","run_dec04_gnn0_structure.py","run_dec04_gnn1_nested.py",
                 "run_dec04_gnn2_nested.py","evaluate_split_v2_test_once.py")
    lock["code_sha256"]={name:sha(ROOT/"scripts"/name) for name in locked_code}
    return lock


def load_models():
    d0,d1,d2,df=[RUNS/n for n in STAGES]
    a=torch.load(d0/"checkpoint.pt",weights_only=True)
    b={mode:torch.load(d1/f"{mode}.pt",weights_only=True) for mode in MODES}
    rf=joblib.load(d1/"nonsemantic_rf.joblib")
    c=torch.load(d2/"checkpoint.pt",weights_only=True)
    p3=torch.load(df/"checkpoint.pt",weights_only=True)
    base=instantiate(c["models"],c["width"])
    seq=instantiate(c["seq"],c["width"]+len(c["classes"]))
    return a,b,rf,c,p3,base,seq


def evaluate_records(records,models):
    a,b,rf,c,p3,base,seq=models
    out={"counts":counts(records)}
    extra={}
    histories,y,context,width=inputs(records)
    z0,p0,(k,api,u,conflict),evidence=gnn0_infer(records,a,with_evidence=True)
    class_target=np.array([a["classes"].index(r["target_entity_class"]) for r,_ in records])
    out["gnn0"]=gnn0_metrics(records,class_target,p0,a["classes"],k,api,u,conflict,a["confidence"])
    out["gnn0"]["hard_evidence"]=evidence
    train_bundles={r["source_bundle"] for r,_ in load_split("train")}
    train_families={family(b) for b in train_bundles}
    out["gnn0"]["support_slices"]={}
    for name,ix in (
        ("bundle_unseen",np.array([i for i,(r,_) in enumerate(records) if r["source_bundle"] not in train_bundles],dtype=int)),
        ("family_unseen",np.array([i for i,(r,_) in enumerate(records) if family(r["source_bundle"]) not in train_families],dtype=int)),
    ):
        out["gnn0"]["support_slices"][name]=(gnn0_metrics([records[i] for i in ix],class_target[ix],p0[ix],
            a["classes"],k[ix],api[ix],u[ix],conflict[ix],a["confidence"]) if len(ix)
            else {"status":"NOT ESTIMABLE","counts":counts([])})
    out["gnn1"]={}
    for mode,state in b.items():
        z,p=infer_neural(records,histories,width,state,mode)
        extra[mode]=z
        out["gnn1"][mode]=score_report(records,y,context,p,state["thresholds"])
    z=rf_scores(rf["models"],rf_features([r for r,_ in records]))
    out["gnn1"]["nonsemantic_rf"]=score_report(records,y,context,expit(z/rf["temperature"]),rf["thresholds"])
    cases,_=fixed_case_inputs(records,a,b["telemetry_only"])
    ranked,_=evaluate(cases,base,seq,c["prior"],c["classes"])
    out["gnn2"]=aggregate(ranked,set(c["train_keys"]),set(c["legacy_keys"]))
    out["p3"]={}
    groups=np.array([key(r["group_id"]) for r,_ in records])
    root_keys=np.array([case["key"] for case in cases])
    for mode,state in p3.items():
        head={"fault":fault_metrics(y,predict(state["fault"],np.column_stack((z0,extra["telemetry_only"])),mode),groups)}
        if cases:
            rr=np.array([rank_scores(predict(state["root"],root_input(r["x"],r["candidate_logits"],r["anomaly_raw"]),
                                   mode),r["root"]) for r in cases])
            head["root"]=root_metrics(rr,root_keys)
        out["p3"][mode]=head
    return out


def main():
    check_deadline()
    if OUT.exists():
        raise FileExistsError("One-shot Test stage has already been opened or finalized")
    torch.set_num_threads(1)
    lock=preflight()
    models=load_models()
    # Contract-only rehearsal on Validation, used to catch deployment/schema faults before the lease.
    rehearsal=evaluate_records(load_split("validation"),models)
    if rehearsal["counts"]["rows"]!=255:
        raise ValueError("Reference schema rehearsal used unexpected data")
    check_deadline()
    if preflight()!=lock:
        raise ValueError("Artifacts changed during preflight")
    OUT.mkdir()
    write(OUT/"configuration-lock.json",lock)
    write(OUT/"OPENED.json",{"opened_at":datetime.now(TZ).isoformat(),"split":"test-carved","one_shot":True,
                            "configuration_sha256":sha(OUT/"configuration-lock.json")})
    status("D OPENED · cấu hình đã khóa; đọc Test-carved một lần.")
    try:
        test=load_split("test-carved",test_session=OUT)
        result=evaluate_records(test,models)
        check_deadline()
    except Exception as error:
        write(OUT/"report.json",{"status":"BLOCKED","scope":SCOPE,"error":f"{type(error).__name__}: {error}",
                                "opened":True,"retry_permitted":False})
        finish(OUT)
        status("D BLOCKED · đã dùng quyền mở một lần; không tự chạy lại sau lỗi.")
        raise
    write(OUT/"report.json",{"status":"RAN","scope":SCOPE,"opened_once":True,
          "test_carved_provenance":"Previously viewed in diagnostic audits; no split-v2 tuning used Test-carved.",
          "test_fresh":{"status":"BLOCKED","reason":"Collection hard gate yielded zero records"},
          "evaluated_at":datetime.now(TZ).isoformat(),"test_carved":result})
    finish(OUT)
    status("D RAN · Test-carved một lần, Test-fresh BLOCKED (0 dòng); đóng băng mọi cấu hình và chuyển báo cáo.")


if __name__=="__main__":
    main()
