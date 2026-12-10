"""Score a preregistered RCAEval holdout fold once, after prediction freeze."""
import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from cryptography.fernet import Fernet
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from prepare_rcaeval_phase1 import digest, write_json
from rcaeval_disk_guard import check_resources


def probability(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and 0<=value<=1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fold_cases(root, axis, family):
    with (root/"FOLDS.csv").open(newline="",encoding="utf-8") as f:
        return {row["case"] for row in csv.DictReader(f)
                if (row["axis"],row["family"],row["partition"]) == (axis,family,"holdout")}


def classification_report(pairs, small_limit=5):
    """Keep measured small classes visible and calculate a separate supported macro-F1."""
    if not pairs:
        return {"n":0,"accuracy":None,"macro_f1":None,"supported_macro_f1":None,"classes":{}}
    targets,predictions=zip(*pairs)
    labels=sorted(set(targets))
    scores=f1_score(targets,predictions,labels=labels,average=None,zero_division=0)
    classes={}
    for name,f1 in zip(labels,scores):
        count=targets.count(name)
        correct=sum(y==name and p==name for y,p in pairs)
        classes[name]={"n":count,"correct":correct,"f1":float(f1),"low_support":count<small_limit}
    supported=[v["f1"] for v in classes.values() if not v["low_support"]]
    return {"n":len(pairs),"accuracy":sum(y==p for y,p in pairs)/len(pairs),
            "macro_f1":float(scores.mean()),
            "supported_macro_f1":sum(supported)/len(supported) if supported else None,
            "classes":classes}


def score_fold(root, axis, family, prediction_path, lock_path):
    check_resources(root)
    if digest(root/"SPEC.json") != (root/"SPEC.sha256").read_text().strip():
        raise ValueError("Feature specification hash mismatch")
    if digest(root/"SEAL.json") != (root/"SEAL.sha256").read_text().strip():
        raise ValueError("Seal hash mismatch")
    seal = read_json(root/"SEAL.json")
    lock = read_json(lock_path)
    if (lock.get("axis"),lock.get("family"),lock.get("seal_sha256"),lock.get("predictions_sha256")) != (
        axis,family,digest(root/"SEAL.json"),digest(prediction_path)
    ):
        raise ValueError("Prediction freeze does not match the fold and seal")
    artifacts = lock.get("artifacts", {})
    if not artifacts or any(digest(lock_path.parent / path) != expected for path, expected in artifacts.items()):
        raise ValueError("Missing or changed frozen configuration/checkpoint")
    spec = read_json(root/"SPEC.json")
    taxonomy=spec.get("gnn0_taxonomy")
    if digest(Path(__file__)) != spec["scorer_sha256"]:
        raise ValueError("Scorer no longer matches the registration")

    def verify(file):
        path = root/file
        if digest(path) != seal[file]:
            raise ValueError(f"Changed sealed artifact: {file}")
    verify("SPEC.json")
    verify("FOLDS.csv")
    if "scorer-key" in seal:
        verify("scorer-key")
    cases = fold_cases(root,axis,family)
    predictions = read_json(prediction_path)
    thresholds = lock.get("fault_thresholds", {})
    widths = lock.get("frame_widths", {})
    if "frame_seconds_and_K" in spec and (
        set(widths) != set(predictions) or any(str(w) not in spec["frame_seconds_and_K"] for w in widths.values())
    ):
        raise ValueError("Every variant must lock a registered frame width before opening")
    if not cases or not predictions or set(predictions) != set(thresholds) or any(
        set(batch) != cases or not probability(thresholds[variant]) for variant,batch in predictions.items()
    ):
        raise ValueError("Every frozen variant must cover exactly the held cases and have a dev threshold")
    for case in cases:
        verify(f"inputs/{case}.json")
        verify(f"sealed-targets/{case}.bin")
        if taxonomy:
            verify(f"gnn0-targets/{case}.bin")
        blind_view=f"gnn1-inputs/{case}.json"
        if blind_view in seal:
            verify(blind_view)
        view=read_json(root/f"inputs/{case}.json")
        if "frame_seconds_and_K" in spec:
            graph=f"graphs/{case}.json"
            verify(graph)
            if view.get("graph")!=graph or read_json(root/blind_view).get("graph")!=graph:
                raise ValueError("Model views must reference the same sealed graph")
        nodes = {n["id"] for n in view["nodes"]}
        for batch in predictions.values():
            q=batch[case]
            if set(q)!={"gnn0","gnn1","gnn2","gnn_p"}:
                raise ValueError("Missing model prediction")
            if set(q["gnn0"])!=nodes or any(not isinstance(v,list) or len(v)!=2 or any(not isinstance(x,str) for x in v) for v in q["gnn0"].values()):
                raise ValueError("Expected two GNN0 labels per node")
            if taxonomy and any(l1 not in taxonomy["L1"]+["unknown"] or
                                (l2!="unknown" and (l1=="unknown" or l2 not in taxonomy["L2"].get(l1,[])))
                                for l1,l2 in q["gnn0"].values()):
                raise ValueError("GNN0 prediction does not follow the registered L1/L2 hierarchy")
            if len(q["gnn1"])!=2 or not all(probability(x) for x in q["gnn1"]):
                raise ValueError("Expected two ordered GNN1 scores")
            if len(q["gnn2"])!=len(nodes) or set(q["gnn2"])!=nodes:
                raise ValueError("GNN2 ranking must contain each node once")
            if set(q["gnn_p"])!=nodes or any(not isinstance(v,list) or len(v)!=2 or not probability(v[0]) or
                 (v[1] is not None and (not isinstance(v[1],(int,float)) or not math.isfinite(v[1]))) for v in q["gnn_p"].values()):
                raise ValueError("Expected impact score and onset prediction per node")
    output=root/"holdout-evaluation"/f"{axis}-{family}"
    output.mkdir(parents=True,exist_ok=True)
    with (output/"OPENED.json").open("x",encoding="utf-8") as marker:
        json.dump({"utc":datetime.now(timezone.utc).isoformat(),"axis":axis,"family":family,
                   "prediction_sha256":digest(prediction_path),"lock_sha256":digest(lock_path),
                   "seal_sha256":digest(root/"SEAL.json")},marker)
    cipher=Fernet((root/"scorer-key").read_bytes())
    accumulators={variant:defaultdict(list) for variant in predictions}
    for case in sorted(cases):
        check_resources(root)
        t=json.loads(cipher.decrypt((root/f"sealed-targets/{case}.bin").read_bytes()))
        if taxonomy:
            t["gnn0"]=json.loads(cipher.decrypt((root/f"gnn0-targets/{case}.bin").read_bytes()))
        for variant,batch in predictions.items():
            q=batch[case]
            values=accumulators[variant]
            for node,labels in t["gnn0"].items():
                arch,func=q["gnn0"][node]
                if taxonomy:
                    if labels["L1"]!="unknown":
                        values["L1"].append((labels["L1"],arch))
                    if labels["L2"]!="unknown":
                        values["L2"].append((labels["L2"],func))
                        if arch==labels["L1"]:
                            values["L2_given_L1"].append((labels["L2"],func))
                else:
                    values["architecture"].append(arch==labels["architecture"])
                    values["function"].append(func==labels["function"])
            if t["gnn1"] and ("frame_seconds_and_K" not in spec
                              or t["gnn1_eligible_by_width"][str(widths[variant])]):
                values["fault_y"].extend(t["gnn1"])
                values["fault_p"].extend(q["gnn1"])
            if t["gnn2"] is not None:
                values["rank"].append(q["gnn2"].index(t["gnn2"])+1)
            for node, label in t["gnn_p"].items():
                impact_score, onset=q["gnn_p"][node]
                values["impact_y"].append(label["affected"])
                values["impact_p"].append(impact_score)
                if label["affected"] and onset is not None:
                    values["onset_abs_error"].append(abs(onset-label["onset_seconds"]))
    def mean(seq):
        return sum(seq)/len(seq) if seq else None
    scores={}
    for variant,values in accumulators.items():
        scores[variant] = {
            "cases":len(cases),"architecture_accuracy":mean(values["architecture"]),"function_accuracy":mean(values["function"]),
            "AUC":roc_auc_score(values["fault_y"],values["fault_p"]) if len(set(values["fault_y"]))==2 else None,
            "FAR":mean([p >= thresholds[variant] for y,p in zip(values["fault_y"],values["fault_p"]) if y==0]),
            "Hit@1":mean([i<=1 for i in values["rank"]]),"Hit@3":mean([i<=3 for i in values["rank"]]),
            "MRR":mean([1/i for i in values["rank"]]),
            "impact_AP":average_precision_score(values["impact_y"],values["impact_p"]) if any(values["impact_y"]) else None,
            "onset_MAE_seconds":mean(values["onset_abs_error"]),
            "counts":{k:len(v) for k,v in values.items()},
        }
        if taxonomy:
            scores[variant]["GNN0"]={level:classification_report(values[level]) for level in ("L1","L2","L2_given_L1")}
    write_json(output/"SCORES.json", scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("axis",choices=("system","fault_type"))
    p.add_argument("family")
    p.add_argument("predictions",type=Path)
    p.add_argument("freeze",type=Path)
    a=p.parse_args()
    score_fold(a.root,a.axis,a.family,a.predictions,a.freeze)
