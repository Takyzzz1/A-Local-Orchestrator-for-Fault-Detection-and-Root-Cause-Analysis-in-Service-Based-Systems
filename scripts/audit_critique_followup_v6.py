"""Second-stage diagnostics: GNN1 context ablation, GNN2 key strata, GNN0 kind overlap."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "results/gnn012-common-dkg-26-v1"
RUNS = DATA / "runs"
OUT = RUNS / "critique-followup-v7"


def gnn1_ablation():
    from train_gnn1_dynamic_reviewed import DynamicEntityAnomalyModel
    from train_gnn2_dkg_26_proxy import build_gnn1_data, load_gnn0_class_scores
    from gnn1_precutoff_telemetry import (FEATURES as PRE, ACCESS_FEATURES, CONSUMER_FEATURES,
        HEALTH_FEATURES, RBAC_FEATURES, DEPENDENCY_FEATURES, JOINT_PROBE_FEATURES)
    from build_gnn1_joint_telemetry_history import encode_history

    cas=RUNS/"gnn1-gnn2-gnn0-context-v1"
    cas_report=json.loads((cas/"report.json").read_text(encoding="utf-8"))
    dkg_report=json.loads((DATA/"report.json").read_text(encoding="utf-8"))
    gnn0_csv=ROOT/cas_report["gnn0_source"]["run"]/"gnn0-dkg-class-scores.csv"
    class_scores,_,_=load_gnn0_class_scores(gnn0_csv,sorted(set(dkg_report["classes"])-{"Host"}),dkg_report["history_sha256"])
    data, histories, approved, source_report, _=build_gnn1_data(DATA,sorted(set(dkg_report["classes"])-{"Host"}),class_scores=class_scores)
    cp=torch.load(cas/"gnn1-gatv2-gru-train-only-validation.pt",map_location="cpu",weights_only=True)
    model=DynamicEntityAnomalyModel(int(cp["feature_width"]),use_graph=True);model.load_state_dict(cp["state"]);model.eval()
    # Feature layout is fixed by materialize: 14 source telemetry + 27 pre-cutoff +
    # six groups of 3 status features + 26 GNN0 class probabilities.
    feature_width=int(cp["feature_width"])
    base_width=len(source_report["model_feature_columns"])
    context_groups=[ACCESS_FEATURES,CONSUMER_FEATURES,HEALTH_FEATURES,RBAC_FEATURES,DEPENDENCY_FEATURES,JOINT_PROBE_FEATURES]
    cut_start=base_width; cut_end=cut_start+len(PRE)
    ctx_start=cut_end; ctx_end=ctx_start+sum(map(len,context_groups))
    if base_width+len(PRE)+sum(map(len,context_groups))+26 != feature_width:
        raise ValueError(f"Unexpected GNN1 feature layout: {base_width}+{len(PRE)}+context+26 != {feature_width}")
    # Keep observed/missing masks and own telemetry. Remove probe outcomes/counts/ages
    # and context state codes; this is a same-checkpoint feature intervention.
    pre_keep={cut_start+i for i,n in enumerate(PRE) if n.endswith("_observed")}
    ctx_keep=set();offset=ctx_start
    for group in context_groups:
        ctx_keep.add(offset)  # the *_missing indicator
        offset+=len(group)
    keep=set(range(base_width))|pre_keep|ctx_keep|set(range(ctx_end,feature_width))
    def alter(history, remove_pre, remove_context):
        frames=[]
        for frame in history:
            x=frame.node_features.clone()
            if remove_pre:
                for i in range(cut_start,cut_end):
                    if i not in pre_keep: x[:,i]=0
            if remove_context:
                for i in range(ctx_start,ctx_end):
                    if i not in ctx_keep: x[:,i]=0
            frames.append(replace(frame,node_features=x))
        return tuple(frames)
    val=[]
    for (item,approval),(history,label,group) in zip(
        [(it,ap) for it,ap in approved if it["split"]=="validation"],data["validation"],strict=True):
        if group!=item["group_id"]: raise ValueError("GNN1 row alignment changed")
        val.append((item,approval,history,int(label),group))
    thresholds={"0.5":.5,"train_oof_f1":.21155411005020142}
    probs={name:[] for name in ("full","remove_six_context_values","remove_all_context_values")}
    ys=[];groups=[];rows_meta=[]
    with torch.no_grad():
        for item,approval,hist,y,group in val:
            inputs={"full":hist,
                    "remove_six_context_values":alter(hist,False,True),
                    "remove_all_context_values":alter(hist,True,True)}
            for name,h in inputs.items(): probs[name].append(float(torch.sigmoid(model(h)).reshape(-1)[0]))
            ys.append(y);groups.append(group)
            rows_meta.append({"group_id":group,"label":y,"target_entity_class":item["target_entity_class"],
                              "target_entity_id":item["target_entity_id"]})
    y=np.asarray(ys,dtype=int); groups=np.asarray(groups); out={}
    audit=pd.read_csv(RUNS/"gnn1-missingness-audit-v2/validation-row-audit.csv")
    if len(audit)!=len(val): raise ValueError("GNN1 audit rows do not align with materialized Validation")
    if audit.group_id.tolist()!=[r[0]["group_id"] for r in val] or audit.label.tolist()!=y.tolist():
        raise ValueError("GNN1 audit row order/labels differ from exact materialized Validation")
    mask_middle=(audit.probability.to_numpy()>=.21155411005020142)&(audit.probability.to_numpy()<.5)
    mask_context=(audit.observed_context_sources_count.to_numpy()>0)
    mask_probe=(audit.precutoff_observed_windows.to_numpy()>0)
    subset_masks={"all_validation":np.ones(len(y),dtype=bool),"middle_band":mask_middle,
                  "any_six_source_context":mask_context,"no_six_source_context":~mask_context,
                  "probe_60_rows":mask_probe,"outside_middle":~mask_middle,
                  "outside_middle_with_context":(~mask_middle)&mask_context,
                  "outside_middle_without_context":(~mask_middle)&(~mask_context),
                  "outside_middle_with_probe":(~mask_middle)&mask_probe}
    for name,pv in probs.items():
        p=np.asarray(pv,dtype=float); part={}
        for sub,mask in subset_masks.items():
            yy=y[mask];pp=p[mask]
            part[sub]={"n":int(mask.sum()),"normal":int((yy==0).sum()),"fault":int((yy==1).sum()),
                       "average_precision":float(average_precision_score(yy,pp)) if len(np.unique(yy))>1 else None,
                       "roc_auc":float(roc_auc_score(yy,pp)) if len(np.unique(yy))>1 else None,
                       "by_threshold":{key:{"accuracy":float(accuracy_score(yy,pp>=thr)),
                                             "fault_f1":float(f1_score(yy,pp>=thr,zero_division=0)),
                                             "recall":float(recall_score(yy,pp>=thr,zero_division=0)),
                                             "precision":float(precision_score(yy,pp>=thr,zero_division=0))}
                                       for key,thr in thresholds.items()}}
        out[name]=part
    allmeta={"context_rows":int(mask_context.sum()),"no_context_rows":int((~mask_context).sum()),
             "probe_rows":int(mask_probe.sum()),"no_probe_rows":int((~mask_probe).sum()),
             "outside_middle_context_rows":int((mask_context&~mask_middle).sum()),
             "outside_middle_no_context_rows":int((~mask_context&~mask_middle).sum()),
             "outside_middle_probe_rows":int((mask_probe&~mask_middle).sum())}
    lineage={"source_bundle_counts":dict(Counter(r["source_bundle"] for r in dkg_report_rows())),
             "label_pointer_counts":dict(Counter(r["label_pointer"] for r in label_rows()))}
    return {"status":"development_proxy_only","layout":{"base_own_telemetry":base_width,"precutoff_channels":len(PRE),
        "six_source_status_channels":sum(map(len,context_groups)),"gnn0_class_scores":26,"feature_width":feature_width},
        "same_checkpoint_feature_intervention":True,"subgroups":allmeta,"results":out,"label_feature_lineage":lineage,
        "interpretation":"This measures dependence of the saved full model on evidence values while retaining missing/observed indicators; it is not a retrained no-context model.",
        "limitations":["Sandbox labels remain pending independent review.","All features and witness labels originate from the same source bundle; context values are cutoff-scoped, and the label pointer is the phase outcome witness.","Validation was used during prior model selection."]}


def dkg_report_rows():
    return [json.loads(x) for x in (DATA/"entity-histories.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]

def label_rows():
    with (DATA/"label-review.csv").open(newline="",encoding="utf-8-sig") as f:return list(csv.DictReader(f))


def bootstrap_ci(items, metric, reps=10000, seed=1927):
    by=defaultdict(list)
    for x in items:by[x["group_id"]].append(x)
    keys=sorted(by);rng=np.random.default_rng(seed);vals=[]
    for _ in range(reps):
        sel=rng.choice(len(keys),len(keys),replace=True);sample=[r for j in sel for r in by[keys[int(j)]]]
        vals.append(float(np.mean([metric(r) for r in sample])))
    return [float(x) for x in np.quantile(vals,[.025,.975])]


def gnn2_strata():
    cases=torch.load(RUNS/"gnn1-gnn2-gnn0-context-v1/rank-cases.pt",map_location="cpu",weights_only=False)
    train=cases["train"];valid=cases["validation"]
    def norm(s):return str(s).replace("-validation-","-",1).replace("-train-","-",1)
    key_counts=defaultdict(Counter);global_counts=Counter()
    for c in train:
        cl=c["candidate_classes"][c["root_index"]];key_counts[norm(c["group_id"])][cl]+=1;global_counts[cl]+=1
    def rank(c,counter):
        order=sorted(range(len(c["candidate_ids"])),key=lambda i:(-counter[c["candidate_classes"][i]],c["candidate_ids"][i]))
        return order.index(c["root_index"])+1
    case_rows=[]
    for c in valid:
        k=norm(c["group_id"]);matched=bool(key_counts[k]);kl=key_counts[k] if matched else global_counts
        n=len(c["candidate_ids"]);root=c["candidate_classes"][c["root_index"]]
        case_rows.append({"group_id":c["group_id"],"matched_key":matched,"candidate_count":n,"root_class":root,
            "global_prior_rank":rank(c,global_counts),"key_prior_rank":rank(c,kl),
            "root_class_mode_correct":bool(matched and key_counts[k].most_common(1)[0][0]==root)})
    pred=pd.read_csv(RUNS/"gnn1-gnn2-gnn0-context-v1/validation-predictions.csv")
    pred=pred[pred.model=="root-gatv2"].copy(); group_meta={r["group_id"]:r for r in case_rows}
    pred["matched_key"]=pred.group_id.map(lambda g:group_meta[g]["matched_key"])
    case_by={r["group_id"]:r for r in case_rows}
    out={}
    for label,match in (("matched_key",True),("unmatched_key",False)):
        one=[r for r in case_rows if r["matched_key"]==match];pp=pred[pred.matched_key==match]
        n=len(one);random_h1=float(np.mean([1/r["candidate_count"] for r in one]))
        random_mrr=float(np.mean([sum(1/j for j in range(1,r["candidate_count"]+1))/r["candidate_count"] for r in one]))
        def metrics(rows,rank_field):
            ranks=np.asarray([x[rank_field] for x in rows],dtype=int)
            return {"hit_at_1":float(np.mean(ranks==1)),"mrr":float(np.mean(1/ranks))}
        model_metrics={}
        for seed,sub in pp.groupby("seed"):
            ranks=sub.set_index("group_id").root_rank
            model_metrics[str(seed)]={"hit_at_1":float(np.mean(ranks==1)),"mrr":float(np.mean(1/ranks))}
        out[label]={"incidents":n,"mean_candidates":float(np.mean([r["candidate_count"] for r in one])),
            "candidate_count_median":float(np.median([r["candidate_count"] for r in one])),
            "random_expected":{"hit_at_1":random_h1,"mrr":random_mrr},
            "global_class_prior":metrics(one,"global_prior_rank"),"key_class_prior":metrics(one,"key_prior_rank"),
            "gnn2_by_seed":model_metrics,
            "gnn2_seed_mean":{"hit_at_1":float(np.mean([v["hit_at_1"] for v in model_metrics.values()])),
                              "mrr":float(np.mean([v["mrr"] for v in model_metrics.values()]))},
            "gnn2_group_bootstrap_95ci":{"hit_at_1":bootstrap_ci(pp.to_dict("records"),lambda r:float(r["root_rank"]==1)),
                "mrr":bootstrap_ci(pp.to_dict("records"),lambda r:1.0/float(r["root_rank"]))},
            "root_class_incidents":dict(Counter(r["root_class"] for r in one)),
            "key_prior_group_bootstrap_95ci":{"hit_at_1":bootstrap_ci(one,lambda r:float(r["key_prior_rank"]==1)),
                "mrr":bootstrap_ci(one,lambda r:1.0/float(r["key_prior_rank"]))},
            "root_class_key_mode_correct":sum(r["root_class_mode_correct"] for r in one)}
    return {"groups":out,"overall_weighted_seed_mean":{
            "hit_at_1":float(pred.root_rank.eq(1).mean()),"mrr":float((1/pred.root_rank).mean())},
            "limitations":["Group bootstrap resamples normalized group incident IDs; GNN2 seed rows remain clustered within incident.",
                            "Key class-prior is a deliberate lookup diagnostic and uses label-bearing training roots.",
                            "Candidate and root labels are sandbox proxies; validation was previously used for selection."]}


def gnn0_kind_crosstab():
    from train_gnn0_dkg_structural_adapter import load_shapes
    from compare_gnn0_dkg_neighbor_context import extract_context
    rows,rep=load_shapes(DATA);contexts=extract_context(rows,rep)
    val=[i for i,r in enumerate(rows) if r["split"]=="validation"]
    # Existing dataset's sparse neighbor feature coverage and whether the target kind
    # is already present in any resolved 1-hop/2-hop neighbor-kind feature.
    mat=[]
    byclass=defaultdict(Counter)
    group_vectors=defaultdict(list)
    for i in val:
        r=rows[i]; kinds=set()
        for window in contexts[i]:
            for feat,value in window.items():
                if value: kinds.add(feat.split(":",1)[1])
        has=bool(kinds); target_present=r["target_entity_class"] in kinds
        byclass[r["target_entity_class"]][(has,target_present)]+=1
        group_vectors[r["group_id"]].append((has,target_present))
        mat.append((r["target_entity_class"],has,target_present))
    # Group mean broadcasts a mean over every row in a normalized group, including
    # rows whose own neighbor vector is zero.
    from collections import defaultdict as dd
    key_members=dd(list)
    for i in val:
        r=rows[i];key=r["group_id"].replace("-validation-","-",1)
        key_members[key].append(bool(contexts[i][0] or contexts[i][1] or contexts[i][2]))
    raw=sum(1 for _kind,has,_present in mat if has);broadcast=sum(sum(vals)>0 for vals in key_members.values())
    broadcast_rows=sum(len(vals) for vals in key_members.values() if any(vals))
    return {"validation_rows":len(val),"has_neighbor_rows":raw,"no_neighbor_rows":len(val)-raw,
        "target_kind_present_among_neighbor_kinds":sum(p for _,h,p in mat if h),
        "has_neighbor_and_target_kind_present":sum(h and p for _,h,p in mat),
        "has_neighbor_and_target_kind_absent":sum(h and not p for _,h,p in mat),
        "crosstab_by_target_class":{cl:{f"neighbor={k[0]},target_kind_present={k[1]}":n for k,n in c.items()} for cl,c in byclass.items()},
        "groupmean_coverage":{"source_rows_with_any_neighbor":raw,"validation_groups_with_any_neighbor":broadcast,
                              "rows_receiving_broadcast_nonzero_groupmean":broadcast_rows,
                              "group_rows_including_zero_neighbor_rows":True},
        "feature_policy":"Neighbor kinds come from source JSON snapshots; the target kind itself is not supplied as a neighbor feature.",
        "limitations":["The kind crosstab is a representation overlap diagnostic, not a causal test.",
                        "Group mean broadcasts context from rows with neighbors to every row in that validation group."]}


def main():
    if OUT.exists():raise FileExistsError(f"Immutable output exists: {OUT}")
    report={"artifact":"Claude critique follow-up v6","status":"development_proxy_only",
        "gnn1_content_ablation":gnn1_ablation(),"gnn2_group_difficulty":gnn2_strata(),"gnn0_neighbor_kind_overlap":gnn0_kind_crosstab(),
        "source_bundle_count":len(json.loads((DATA/"report.json").read_text(encoding="utf-8"))["source_manifests_sha256"]),
        "label_status":"All 1400 sandbox proposal labels remain pending independent review; no locked Test."}
    OUT.mkdir(parents=True);(OUT/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(OUT/"report.json"),"gnn1_ablation":report["gnn1_content_ablation"]["results"],
        "gnn1_subgroups":report["gnn1_content_ablation"]["subgroups"],"gnn2":report["gnn2_group_difficulty"]["groups"],
        "gnn0":report["gnn0_neighbor_kind_overlap"],"bundle_count":report["source_bundle_count"]},indent=2))

if __name__=="__main__":main()
