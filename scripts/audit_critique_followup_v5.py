"""Follow-up diagnostics for GNN0 neighbor, GNN1 probe, and GNN2 key priors.

All results are development diagnostics over proxy labels and previously inspected
validation data; they are not acceptance metrics.
"""
from __future__ import annotations

import csv
import json
import re
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, accuracy_score, f1_score

from compare_gnn0_dkg_classical_models import build_features, fit_model, model_factories
from compare_gnn0_dkg_neighbor_context import extract_context
from train_gnn0_dkg_structural_adapter import FOLDS, SEEDS, load_shapes

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
RUNS = DATASET / "runs"
OUT = RUNS / "critique-followup-v5"


def norm_key(value):
    return re.sub(r"-(train|validation)-", "-", str(value), count=1)


def bmetrics(y, score):
    return {"n": int(len(y)), "positives": int(np.sum(y)),
            "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else None,
            "average_precision": float(average_precision_score(y, score)) if len(np.unique(y)) > 1 else None}


def gnn1_probe_audit():
    path = RUNS / "gnn1-missingness-audit-v2/validation-row-audit.csv"
    df = pd.read_csv(path)
    y = df.label.to_numpy(dtype=int)
    measures = {}
    for name, col in (("observed_context_sources_count", "observed_context_sources_count"),
                      ("precutoff_observed_windows", "precutoff_observed_windows"),
                      ("precutoff_observed_channel_window_count", "precutoff_observed_channel_window_count"),
                      ("any_probe", "precutoff_observed_windows")):
        x = df[col].to_numpy(dtype=float)
        if name == "any_probe":
            x = (x > 0).astype(float)
        measures[name] = bmetrics(y, x)
    bands = pd.cut(df.probability, [-np.inf, 0.211554, 0.5, np.inf],
                   labels=["below_0.211554", "0.211554_to_0.5", "at_least_0.5"], right=False)
    df = df.assign(score_band=bands.astype(str), key_match=df.normalized_key_matches_train.astype(bool))
    crosstabs = {}
    for feature in ("observed_context_sources_count", "precutoff_observed_windows", "coverage_pattern", "key_match"):
        counts = df.groupby(["score_band", feature, "label"], dropna=False).size().reset_index(name="n")
        crosstabs[feature] = counts.to_dict(orient="records")
    subsets = {}
    middle = df[(df.probability >= 0.211554) & (df.probability < .5)]
    stable = df[(df.probability < .211554) | (df.probability >= .5)]
    for name, part in (("middle_0.211554_to_0.5", middle), ("outside_middle", stable),
                       ("middle_matched_key", middle[middle.key_match]),
                       ("middle_unmatched_key", middle[~middle.key_match])):
        subsets[name] = {"n": int(len(part)), "normal": int((part.label == 0).sum()),
                         "fault": int((part.label == 1).sum()),
                         "probe_sources_count": {str(k): int(v) for k, v in part.observed_context_sources_count.value_counts().sort_index().items()},
                         "probe_windows_count": {str(k): int(v) for k, v in part.precutoff_observed_windows.value_counts().sort_index().items()}}
    report = json.loads((RUNS / "gnn1-direct-evaluation-v2/report.json").read_text(encoding="utf-8"))
    val_metrics=report["metrics"]["validation"]["threshold_0_5"]
    return {"split": "validation", "measurements": measures, "score_band_subsets": subsets,
            "crosstabs": crosstabs,
            "saved_gnn1_same_validation": {"average_precision": val_metrics["average_precision"],
                                            "roc_auc": val_metrics["roc_auc"]},
            "limitations": ["Probe-only scores are univariate raw counts, not a fitted model or group-CV result.",
                            "Validation labels have been inspected and remain sandbox proposals."]}


def gnn0_group_mean_audit():
    rows, source_report = load_shapes(DATASET)
    base_x, base_names = build_features(rows)
    contexts = extract_context(rows, source_report)
    train_idx = np.asarray([i for i, r in enumerate(rows) if r["split"] == "train"], dtype=np.int64)
    val_idx = np.asarray([i for i, r in enumerate(rows) if r["split"] == "validation"], dtype=np.int64)
    vocab = sorted({k for i, r in enumerate(rows) if r["split"] == "train"
                    for window in contexts[i] for k in window})
    nbr = np.zeros((len(rows), len(vocab) * 2), dtype=np.float32)
    for i, windows in enumerate(contexts):
        matrix = np.asarray([[w.get(k, 0) for k in vocab] for w in windows], dtype=np.float32)
        nbr[i, :len(vocab)] = matrix.mean(axis=0)
        nbr[i, len(vocab):] = matrix.max(axis=0)
    groupmean = nbr.copy()
    by_split_key = defaultdict(list)
    for i, row in enumerate(rows):
        by_split_key[(row["split"], norm_key(row["group_id"]))].append(i)
    for indices in by_split_key.values():
        groupmean[indices] = nbr[indices].mean(axis=0, keepdims=True)
    # Shuffle complete vectors only among rows in multi-class keys; single-class keys remain intact.
    shuffled = nbr.copy()
    key_rows = defaultdict(list)
    for i, row in enumerate(rows):
        key_rows[(row["split"], norm_key(row["group_id"]))].append(i)
    for (split, key), idx in key_rows.items():
        classes_here = {rows[i]["target_entity_class"] for i in idx}
        if len(classes_here) > 1:
            perm = idx.copy(); random.Random(f"{split}:{key}:9917").shuffle(perm)
            shuffled[idx] = nbr[perm]
    class_names = sorted(source_report["classes"])
    ci = {c: i for i, c in enumerate(class_names)}
    y = np.asarray([ci[r["target_entity_class"]] for r in rows], dtype=np.int64)
    features = {"base": base_x, "all_neighbor": np.concatenate((base_x, nbr), axis=1),
                "group_mean_neighbor": np.concatenate((base_x, groupmean), axis=1),
                "shuffle_multiclass_keys_only": np.concatenate((base_x, shuffled), axis=1)}
    train_groups = sorted({rows[i]["group_id"] for i in train_idx})
    overlap_keys = {norm_key(rows[i]["group_id"]) for i in train_idx} & {norm_key(rows[i]["group_id"]) for i in val_idx}
    val_match = np.asarray([norm_key(rows[i]["group_id"]) in overlap_keys for i in val_idx])
    covered = nbr[val_idx].sum(axis=1) > 0
    preds = {}
    output = {}
    for name, x in features.items():
        seeds_out=[]
        for seed in SEEDS:
            groups = train_groups.copy(); random.Random(seed).shuffle(groups)
            foldmap = {g: j % FOLDS for j,g in enumerate(groups)}
            oof=np.full(len(rows),-1,dtype=np.int64)
            for fold in range(FOLDS):
                held_groups={g for g in train_groups if foldmap[g]==fold}
                held=np.asarray([i for i in train_idx if rows[i]["group_id"] in held_groups],dtype=np.int64)
                fit=np.asarray([i for i in train_idx if rows[i]["group_id"] not in held_groups],dtype=np.int64)
                model=fit_model(model_factories(seed*10+fold)["random_forest_balanced"](),x,y,fit)
                oof[held]=model.predict(x[held])
            model=fit_model(model_factories(seed*10+9)["random_forest_balanced"](),x,y,train_idx)
            pred=model.predict(x[val_idx]); preds.setdefault(name,[]).append(pred)
            def m(mask):
                yy=y[val_idx][mask]; pp=pred[mask]
                return {"n":int(mask.sum()),"accuracy":float(accuracy_score(yy,pp)),
                        "macro_f1_all_26":float(f1_score(yy,pp,labels=np.arange(len(class_names)),average="macro",zero_division=0))}
            seeds_out.append({"seed":int(seed),"validation":m(np.ones(len(val_idx),dtype=bool)),
                              "matched_normalized_key":m(val_match),"unmatched_normalized_key":m(~val_match),
                              "with_neighbor":m(covered),"without_neighbor":m(~covered),
                              "per_class_f1":f1_score(y[val_idx],pred,labels=np.arange(len(class_names)),average=None,zero_division=0).tolist()})
        output[name]=seeds_out
    # Group-paired bootstrap for all-neighbor vs group-mean on saved prediction ensemble vote.
    p_all=np.stack(preds["all_neighbor"]).astype(int)
    p_mean=np.stack(preds["group_mean_neighbor"]).astype(int)
    # Use majority class across three seed predictions; paired group resampling.
    pa=np.apply_along_axis(lambda v: np.bincount(v,minlength=len(class_names)).argmax(),0,p_all)
    pm=np.apply_along_axis(lambda v: np.bincount(v,minlength=len(class_names)).argmax(),0,p_mean)
    grouped=defaultdict(list)
    for j,i in enumerate(val_idx): grouped[norm_key(rows[i]["group_id"])].append(j)
    keys=sorted(grouped); rng=np.random.default_rng(418); deltas=[]
    for _ in range(5000):
        chosen=rng.choice(len(keys),len(keys),replace=True); ix=[j for k in chosen for j in grouped[keys[int(k)]]]
        deltas.append(float(np.mean(pa[ix]==y[val_idx][ix])-np.mean(pm[ix]==y[val_idx][ix])))
    per_class={cls:{name:float(np.mean([s["per_class_f1"][ci[cls]] for s in seeds])) for name,seeds in output.items()} for cls in class_names}
    key_class_counts=Counter(norm_key(r["group_id"]) for r in rows if r["split"]=="validation")
    key_classes=defaultdict(set)
    for r in rows:
        if r["split"]=="validation": key_classes[norm_key(r["group_id"])].add(r["target_entity_class"])
    return {"status":"development_proxy_only", "rows":len(rows),"neighbor_feature_vocabulary":vocab,
            "key_overlap_validation_rows":int(val_match.sum()),"key_unmatched_validation_rows":int((~val_match).sum()),
            "multi_class_validation_keys":sum(len(v)>1 for v in key_classes.values()),
            "single_class_validation_keys":sum(len(v)==1 for v in key_classes.values()),
            "results_by_seed":output,"per_class_f1_mean":per_class,
            "paired_group_bootstrap_accuracy_delta_all_minus_groupmean_95ci":np.quantile(deltas,[.025,.975]).tolist(),
            "shuffle":"Only feature vectors within validation/train normalized keys containing >1 target class were permuted.",
            "limitations":["Group-mean features use only rows in the same split; they are a diagnostic requiring group-level inference context.",
                            "Train/Validation share normalized keys; this is not a clean held-key generalization estimate.",
                            "Proxy labels, inspected Validation, and no locked Test."]}


def gnn2_key_prior_audit():
    path=RUNS/"gnn1-gnn2-gnn0-context-v1/rank-cases.pt"
    cases=torch.load(path,map_location="cpu",weights_only=False)
    train=cases["train"]; valid=cases["validation"]
    train_key_classes=defaultdict(Counter); global_prior=Counter()
    for c in train:
        root_cls=c["candidate_classes"][c["root_index"]]
        train_key_classes[norm_key(c["group_id"])][root_cls]+=1; global_prior[root_cls]+=1
    def rank_with_priors(case,priors):
        order=sorted(range(len(case["candidate_ids"])),key=lambda i:(-priors[case["candidate_classes"][i]],case["candidate_ids"][i]))
        return order.index(case["root_index"])+1
    group_rows=[]
    for c in valid:
        key=norm_key(c["group_id"]); matched=key in train_key_classes
        local=train_key_classes.get(key,Counter())
        key_priors=local if local else global_prior
        global_rank=rank_with_priors(c,global_prior)
        key_rank=rank_with_priors(c,key_priors)
        group_rows.append({"group_id":c["group_id"],"normalized_key_matches_train":matched,
                           "root_class":c["candidate_classes"][c["root_index"]],"root_class_train_key_mode":local.most_common(1)[0][0] if local else None,
                           "root_class_mode_correct":bool(local and local.most_common(1)[0][0]==c["candidate_classes"][c["root_index"]]),
                           "global_class_prior_rank":global_rank,"key_class_prior_rank":key_rank,
                           "candidate_count":len(c["candidate_ids"])})
    valpred=pd.read_csv(RUNS/"gnn1-gnn2-gnn0-context-v1/validation-predictions.csv")
    valpred=valpred[valpred.model=="root-gatv2"]
    keymap={r["group_id"]:r["normalized_key_matches_train"] for r in group_rows}
    valpred["matched_key"]=valpred.group_id.map(keymap).fillna(False)
    def calc(rows):
        ranks=np.asarray(rows.root_rank,dtype=int)
        return {"n_incident_seed_rows":int(len(rows)),"hit_at_1":float(np.mean(ranks<=1)),"mrr":float(np.mean(1/ranks)),"incidents":int(rows.group_id.nunique())}
    stratified={}
    for name,mask in (("matched_key",valpred.matched_key),("unmatched_key",~valpred.matched_key)):
        stratified[name]={"gnn2":calc(valpred[mask])}
        base=[r for r in group_rows if r["normalized_key_matches_train"]== (name=="matched_key")]
        stratified[name]["global_class_prior"]={"incidents":len(base),"hit_at_1":float(np.mean([r["global_class_prior_rank"]==1 for r in base])) if base else None,
                                                  "mrr":float(np.mean([1/r["global_class_prior_rank"] for r in base])) if base else None}
        stratified[name]["key_class_prior"]={"incidents":len(base),"hit_at_1":float(np.mean([r["key_class_prior_rank"]==1 for r in base])) if base else None,
                                               "mrr":float(np.mean([1/r["key_class_prior_rank"] for r in base])) if base else None}
    class_rows=[r for r in group_rows if r["normalized_key_matches_train"]]
    return {"train_root_cases":len(train),"validation_incidents":len(valid),"matched_key_incidents":len(class_rows),"unmatched_key_incidents":len(valid)-len(class_rows),
            "matched_root_class_majority_accuracy":float(np.mean([r["root_class_mode_correct"] for r in class_rows])) if class_rows else None,
            "stratified_hit1_mrr":stratified,"incident_details":group_rows,
            "method":"For key-prior ranking, rank candidates by root-class frequency among training incidents sharing normalized group key; unmatched keys fall back to original global class prior. Ties by candidate ID.",
            "limitations":["Normalized key semantics are not formally documented; overlap may represent shared scenario templates, not same runtime system.",
                            "Validation incidents are proxy roots and previously inspected; no locked Test."]}


def main():
    if OUT.exists(): raise FileExistsError(f"Immutable output exists: {OUT}")
    report={"artifact":"Claude review follow-up diagnostics v5","status":"development_proxy_only",
            "gnn1_probe_only":gnn1_probe_audit(),"gnn0_groupmean_neighbor":gnn0_group_mean_audit(),
            "gnn2_normalized_key_root_prior":gnn2_key_prior_audit(),
            "label_status":"Sandbox proposed labels; 0/1400 independently reviewed; no locked Test.",
            "source_artifacts":["gnn1-missingness-audit-v2","gnn1-direct-evaluation-v2","gnn0-neighbor-context-audit-v1","gnn1-gnn2-gnn0-context-v1"]}
    OUT.mkdir(parents=True)
    (OUT/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    with (OUT/"gnn2-key-prior-incidents.csv").open("w",newline="",encoding="utf-8") as f:
        rows=report["gnn2_normalized_key_root_prior"]["incident_details"]
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({"output":str(OUT/"report.json"),
        "gnn1_probe":report["gnn1_probe_only"]["measurements"],
        "gnn0_summary":{n:{"acc":float(np.mean([s["validation"]["accuracy"] for s in v])),"macro_f1":float(np.mean([s["validation"]["macro_f1_all_26"] for s in v]))} for n,v in report["gnn0_groupmean_neighbor"]["results_by_seed"].items()},
        "gnn2":report["gnn2_normalized_key_root_prior"]["stratified_hit1_mrr"]},indent=2))

if __name__=="__main__": main()
