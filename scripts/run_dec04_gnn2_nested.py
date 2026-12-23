"""Rank cutoff-scoped injected-root candidates with nested detector scores."""
import argparse
import json
from collections import Counter, deque

import numpy as np
import torch
from scipy.special import expit
from torch import nn

from audit_gnn0_bundle_family_cv import norm_group
from run_dec04_gnn0_resolver import STATUS, cluster_draws
from run_dec04_gnn1_nested import DATASET, DynamicEntityAnomalyModel, SEEDS, build_gnn1_data, prepare
from train_gnn2_dkg_26_proxy import RootGATv2, anomaly_inputs_for_root


def rank_scores(scores, root):
    """Expected metrics from uniform tie ordering; no UID-derived tie-breaker."""
    gt = int(np.sum(scores>scores[root]))
    eq = int(np.sum(scores==scores[root]))
    ranks = np.arange(gt+1,gt+eq+1)
    return np.array([(ranks<=1).mean(),(ranks<=3).mean(),np.mean(1/ranks)])


def distances(adjacency, anchors):
    n = len(adjacency)
    distance = np.full(n,n+1)
    queue = deque(anchors)
    distance[list(anchors)]=0
    while queue:
        i=queue.popleft()
        for j in adjacency[i]:
            if distance[j]>distance[i]+1:
                distance[j]=distance[i]+1
                queue.append(j)
    return distance


def candidate_features(case, row, checkpoints, cfg, temp, base):
    candidates=case["candidate_ids"]
    logits=[]
    for checkpoint in checkpoints:
        history=prepare(case["gnn1_history"],row,base,checkpoint["floor"],"telemetry_only",
                        candidate_ids=candidates)
        model=DynamicEntityAnomalyModel(history[0].node_features.shape[1],hidden=cfg["hidden"])
        model.load_state_dict(checkpoint["state"])
        model.eval()
        with torch.inference_mode():
            logits.append(np.stack([model(history[:t]).numpy() for t in range(1,4)]))
    mean_logits=np.mean(logits,axis=0)
    p=expit(mean_logits/temp)
    crossing=p>=.5
    onset=np.where(crossing.any(0),crossing.argmax(0),3)
    adj=[set() for _ in candidates]
    for a,b in case["edge_index"].T.tolist():
        adj[a].add(b)
        adj[b].add(a)
    # Symptom anchor is an observed timing excursion, separate from the injected root witness.
    anchors=set()
    excursion=np.zeros(len(candidates))
    for j,uid in enumerate(candidates):
        values=[w["telemetry_by_entity"].get(uid,{}).get("feature_values",{}).get("api_read_seconds")
                for w in row["windows"]]
        for before,now in zip(values,values[1:]):
            if before is not None and now is not None:
                excursion[j]=max(excursion[j],float(now-before))
                if now>1.5*before and now-before>=.001:
                    anchors.add(j)
    distance=distances(adj,anchors)
    z=p[-1]
    mean=np.array([np.mean(z[sorted(j)]) if j else 0. for j in adj])
    peak=np.array([max(z[sorted(j)]) if j else 0. for j in adj])
    count=len(candidates)
    x=np.column_stack((z,p[0],p[1],onset/3,distance/(count+1),distance<=count,mean,peak,
                       np.array([len(j) for j in adj])/count,np.full(count,bool(anchors))))
    return {"x":torch.as_tensor(x,dtype=torch.float32),"anomaly":z,"anomaly_raw":mean_logits[-1],"distance":-distance,
            "anchors":len(anchors),"edges":case["edge_index"],"root":case["root_index"],
            "classes":[case["candidate_classes"][uid] for uid in candidates],
            "group":row["group_id"],"bundle":row["source_bundle"],"split":row["split"]}


def fit_ranker(cases,seed,pairwise):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=RootGATv2(cases[0]["x"].shape[1],hidden=24)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    for _ in range(20):
        model.train()
        for j in rng.permutation(len(cases)):
            item=cases[j]
            scores=model(item["x"],item["edges"])
            root=item["root"]
            optimizer.zero_grad()
            loss=-scores.log_softmax(0)[root]
            if pairwise:
                others=torch.arange(len(scores))!=root
                loss=loss+.5*nn.functional.softplus(scores[others]-scores[root]).mean()
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def summary(items):
    names=("hit_at_1","hit_at_3","mrr")
    groups=np.array([i.get("key",i["group"]) for i in items])
    bundles=np.array([i["bundle"] for i in items])
    report={"incidents":len(items),"has_symptom_anchor":sum(i["anchors"]>0 for i in items),"models":{}}
    for mode in items[0]["metrics"]:
        values=np.array([i["metrics"][mode] for i in items])
        report["models"][mode]={"metrics":dict(zip(names,values.mean(0).tolist())),"by_root_class":{}}
        for unit,cluster in (("group",groups),("bundle",bundles)):
            draws=cluster_draws(cluster,500)
            bounds=np.quantile([values[ix].mean(0) for ix in draws],[.025,.975],axis=0).T
            report["models"][mode][f"{unit}_ci95"]=dict(zip(names,bounds.tolist()))
        for k in sorted({i["root_class"] for i in items}):
            used=[j for j,i in enumerate(items) if i["root_class"]==k]
            report["models"][mode]["by_root_class"][k]={"n":len(used),"hit_at_1":float(values[used,0].mean())}
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",default="dec04-gnn2-nested-ranking-v1")
    parser.add_argument("--detector",default="dec04-gnn1-nested-v1")
    parser.add_argument("--only-family",action="store_true")
    args=parser.parse_args()
    out=DATASET/"runs"/args.name
    detector=DATASET/"runs"/args.detector
    if out.exists() or out.parent!=DATASET/"runs" or detector.parent!=DATASET/"runs":
        raise ValueError("Choose a fresh run")
    torch.set_num_threads(1)
    source=json.loads((DATASET/"report.json").read_bytes())
    base=len(source["model_feature_columns"])
    classes=sorted(set(source["classes"])-{"Host"})
    _,_,approvals,_,_=build_gnn1_data(DATASET,classes)
    rows=[(row,a) for s in ("train","validation") for row,a in approvals if row["split"]==s]
    available={}
    for i,(row,label) in enumerate(rows):
        if label["proposed_label"]=="fault" and label["label_pointer"]=="/phases/fault/confirmed":
            descriptor=anomaly_inputs_for_root(DATASET,row,classes,base)
            if descriptor is not None:
                available[i]=descriptor
    original_train={norm_group(rows[i][0]["group_id"]) for i in available if rows[i][0]["split"]=="train"}
    report={"status":STATUS,"seeds":SEEDS,"protocol":"Same bundle holdout and frozen Validation reference as detector. Fit candidates use inner bundle-OOF telemetry detector; held-out candidates use only outer Train detector. GNN0 OOF not used or rebuilt.",
            "features":"Three prefix anomaly scores, first prefix crossing 0.5, undirected graph distances to observed API-read timing excursion anchors (>=1ms and >50% increase), mean/max neighboring anomaly and graph degree. Anchor is a cutoff proxy symptom rather than a causal diagnosis. No root witness, candidate kind, class, locator or UID in learned features.",
            "loss":"20 prespecified Train epochs, listwise CE versus listwise CE plus pairwise logistic margin; mean seed logits. No Validation selection.",
            "ci":"500 group/bundle bootstrap draws; random/tie expected ranks. Per-root-class Hit@1 with support.",
            "results":{}}
    protocols=("leave_family_out",) if args.only_family else ("bundle","validation_reference")
    for protocol in protocols:
        summary_path=detector/f"{protocol}.json"
        if not summary_path.exists():
            raise FileNotFoundError("Only finalized detector protocol files are accepted: "+str(summary_path))
        result=[]
        count=len(json.loads(summary_path.read_bytes())["folds"])
        for j in range(count):
            state=torch.load(detector/f"{protocol}-{j}-telemetry.pt",map_location="cpu",weights_only=True)
            mapping=[{index:model for model in per_seed for index in model["indices"]} for per_seed in state["inner"]]
            fit=[candidate_features(available[i],rows[i][0],[sample[i] for sample in mapping],
                                    state["config"],state["temperature"],base)
                 for i in state["fit"] if i in available]
            held=[candidate_features(available[i],rows[i][0],state["outer"],
                                     state["config"],state["temperature"],base)
                  for i in state["hold"] if i in available]
            if not held:
                continue
            prior=Counter(c["classes"][c["root"]] for c in fit)
            aligned={False:[fit_ranker(fit,s,False) for s in SEEDS],
                     True:[fit_ranker(fit,s,True) for s in SEEDS]}
            for c in held:
                root=c["root"]
                with torch.inference_mode():
                    scores={"listwise_plus_pairwise" if flag else "listwise":
                            np.mean([model(c["x"],c["edges"]).numpy() for model in models],axis=0)
                            for flag,models in aligned.items()}
                scores.update(random=np.zeros(len(c["classes"])),
                              class_prior=np.array([prior[k] for k in c["classes"]]),
                              anomaly_only=c["anomaly"],symptom_distance_only=c["distance"])
                result.append({"group":c["group"],"bundle":c["bundle"],"split":c["split"],
                               "root_class":c["classes"][root],"anchors":c["anchors"],
                               "original_matched":norm_group(c["group"]) in original_train,
                               "metrics":{name:rank_scores(p,root).tolist() for name,p in scores.items()}})
            print(protocol,j,len(fit),len(held),flush=True)
        ref=[c for c in result if c["split"]=="validation"]
        matching=[c for c in ref if c["original_matched"]]
        unmatched=[c for c in ref if not c["original_matched"]]
        assert (len(matching),len(unmatched))==(58,24),(len(matching),len(unmatched))
        report["results"][protocol]={"all":summary(result),"reference_key_match_58":summary(matching),
                                     "reference_key_unmatched_24":summary(unmatched)}
    out.mkdir()
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
