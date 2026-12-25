"""Aggregate the preregistered LOFO B8 controls and cached B2 adjustment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from report_gnn0_26_improvement import files, predictions, report
from run_gnn0_26_improvement import ROOT, SEEDS, configs, inner_folds, load_data, macro, save_json

LOFO = "leave-family-out"
MODES = {"base":"B1", "B2":"B2", "B2_shuffle":"B2", "B8":"B8", "B8_base":"B8",
         "B8_degree_control":"B8", "B8_label_control":"B8"}


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adjusted_b2(data, folds):
    def frequency(ids):
        counts = np.bincount(data["y"][ids], minlength=26) + 1
        return np.log(counts/counts.sum())

    roster = SimpleNamespace(keys=data["keys"], families=data["families"])
    pred = np.full(len(data["y"]), -1)
    choices = []
    for i, split in enumerate(folds):
        fit, held = np.array(split["fit"]), np.array(split["hold"])
        inner_fit, cal_ids = inner_folds(roster, fit, LOFO, 2026120400+i)[0]
        path = ROOT/"B2/B2"/f"{LOFO}-{i:02d}.npz"
        with np.load(path, allow_pickle=False) as fold:
            assert np.array_equal(fold["held"], held) and np.array_equal(fold["cal_ids"], cal_ids)
            alphas = [0, .25, .5, .75, 1]
            cal_prior = frequency(inner_fit)
            selected = max(alphas, key=lambda a: macro(data["y"][cal_ids], (fold["cal"] - a*cal_prior).argmax(1)))
            pred[held] = (fold["logits"].mean(0) - selected*frequency(fit)).argmax(1)
        choices.append({"fold":i,"alpha":selected,"sha256":hash_file(path)})
    assert np.all(pred >= 0)
    return pred, choices


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--posthoc-only", action="store_true")
    args=parser.parse_args()
    data=load_data()
    folds=json.loads((ROOT/"splits.json").read_bytes())["folds"][LOFO]
    assert len(folds)==19
    preds={}
    hashes={}
    for mode, block in MODES.items():
        if args.posthoc_only and mode not in ("base","B2"):
            continue
        paths=files(block,mode,LOFO,len(folds))
        assert paths,mode
        hashes[mode]={}
        for i,path in enumerate(paths):
            with np.load(path,allow_pickle=False) as fold:
                assert np.array_equal(fold["held"],folds[i]["hold"])
                assert fold["logits"].shape==(len(SEEDS),len(folds[i]["hold"]),26)
                assert np.isfinite(fold["logits"]).all()
            meta=json.loads(path.with_suffix(".json").read_bytes())
            assert meta["seeds"]==list(SEEDS)
            assert [x["config"] for x in meta["trials"]]==configs(mode,2026120400+i)
            assert [sum(any(r["budget"]==b for r in x["rungs"]) for x in meta["trials"]) for b in (1,3,8)]==[30,8,3]
            hashes[mode][path.name]=hash_file(path)
        preds[mode]=predictions(paths,len(data["y"]))
    preds["B2_posthoc"],choices=adjusted_b2(data,folds)
    summary={}
    support=np.bincount(data["y"],minlength=26)
    rare=np.flatnonzero(support==support.min())
    for mode,pred in preds.items():
        item=report(data,pred,preds["base"])
        item["predicted_class_counts"]=dict(zip(data["labels"].tolist(),np.bincount(pred,minlength=26).tolist()))
        item["zero_f1_classes"]=[name for name,value in item["per_class_f1"].items() if value==0]
        item["lowest_support_group"]={
            "classes":data["labels"][rare].tolist(),
            "each_support":int(support.min()),
            "actual":int(support[rare].sum()),
            "predicted":int(np.isin(pred,rare).sum()),
            "correct":int(np.count_nonzero(np.isin(pred,rare)&(pred==data["y"]))),
        }
        if mode not in ("base","B2"):
            comparator=report(data,pred,preds["B2"])
            item["paired_vs_B2"]={g:v["paired_macro_f1"] for g,v in comparator["bootstrap"].items()}
        summary[mode]=item
    output={"protocol":LOFO,"folds":19,"seeds":SEEDS,"scores":summary,"fold_sha256":hashes,"posthoc":choices,
            "preregistration_sha256":hash_file(ROOT/"preregistered-b8-controls.json")}
    path=ROOT/("B8-posthoc.json" if args.posthoc_only else "B8-controls-report.json")
    if not args.posthoc_only:
        value=summary["B8"]["macro_f1"]
        gain=value-summary["base"]["macro_f1"]
        losses={name:(value-summary[name]["macro_f1"])/gain if gain>0 else None
                for name in ("B8_degree_control","B8_label_control")}
        eligible_b8=(gain>0 and summary["B8"]["bootstrap"]["key"]["paired_macro_f1"]["interval"][0]>0
                     and summary["B8"]["worst_family"]>=summary["base"]["worst_family"]
                     and min(losses.values())>=.5)
        prior=json.loads((ROOT/"B7-report.json").read_bytes())["gate"]
        eligible=["B2"] if prior.get("B2")=="eligible" else []
        if eligible_b8:
            eligible.append("B8")
        output.update(loss_fraction=losses, eligible_B8=eligible_b8,
                      B2_shuffle_loss=(summary["B2"]["macro_f1"]-summary["B2_shuffle"]["macro_f1"])
                                      /(summary["B2"]["macro_f1"]-summary["base"]["macro_f1"]),
                      selected_for_hybrid=max(eligible,key=lambda x:summary[x]["macro_f1"]) if eligible else None)
        class_path=ROOT/"B8-controls-class-audit.csv"
        with class_path.open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["class","support",*[v for m in summary for v in (m+"_f1",m+"_predicted")]])
            for index, name in enumerate(data["labels"]):
                writer.writerow([name,int((data["y"]==index).sum()),
                                 *[v for row in summary.values() for v in (row["per_class_f1"][name],row["predicted_class_counts"][name])]])
    if not path.exists():
        save_json(path,output)
    for mode,item in summary.items():
        print(mode,round(item["macro_f1"],6),item["worst_family"],len(item["zero_f1_classes"]))
    if not args.posthoc_only:
        print(losses,output["selected_for_hybrid"])


if __name__=="__main__":
    main()
