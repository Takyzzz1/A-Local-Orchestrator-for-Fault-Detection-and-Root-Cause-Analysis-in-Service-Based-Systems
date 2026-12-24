"""Fold-local root priors and a random baseline on the independent P0 cases."""
from collections import Counter, defaultdict

import numpy as np
import torch

import independent_v1_train as train
from independent_v1_data import OUT, development, disk_guard
from run_independent_audit_experiments import AUDIT, audited_pair, inputs
from split_v2_sprint_common import DATASET, finish, status, write
from train_gnn2_dkg_26_proxy import anomaly_inputs_for_root


def conditional_key(row):
    return row.symptom_proxy_class or "unresolved", len(row.candidate_ids)//4


def priors(data,fit,hold):
    marginal=Counter()
    condition=defaultdict(Counter)
    for i in fit:
        row=data.rows[i]
        cls=row.candidate_classes[data.y[i]]
        marginal[cls]+=1
        condition[conditional_key(row)][cls]+=1
    size=(len(hold),data.x.shape[1])
    random=np.zeros(size)
    basic=np.zeros(size)
    conditional=np.zeros(size)
    for i,j in enumerate(hold):
        row=data.rows[j]
        cond=condition[conditional_key(row)]
        n=len(row.candidate_ids)
        basic[i,:n]=[marginal[c] for c in row.candidate_classes]
        conditional[i,:n]=[cond[c]+8*marginal[c]/len(fit) for c in row.candidate_classes]
    return {"random":random,"class_prior":basic,"conditional_prior":conditional}


def main():
    disk_guard()
    torch.set_num_threads(1)
    rows,origin,source=development()
    data,_,_,classes=inputs("gnn2",rows,origin,source,include_variants=False)
    width=len(source["model_feature_columns"])
    for row in data.rows:
        desc=anomaly_inputs_for_root(DATASET,row.record,classes,width)
        if tuple(desc["candidate_ids"])!=tuple(row.candidate_ids):
            raise ValueError("Prior candidate lineage mismatch")
        row.candidate_classes=tuple(desc["candidate_classes"][uid] for uid in row.candidate_ids)
        last,previous=desc["gnn1_history"][-1],desc["gnn1_history"][-2]
        change=np.abs((last.node_features[last.target_rows,0]-previous.node_features[previous.target_rows,0]).numpy())
        winners=np.flatnonzero(change==change.max()) if change.max()>1e-5 else []
        row.symptom_proxy_class=row.candidate_classes[winners[0]] if len(winners)==1 else ""
    out=AUDIT/"gnn2-priors"
    out.mkdir(parents=True)
    for name,splits in train.outer_folds(data).items():
        with np.load(OUT/"gnn2"/f"{name}-oof.npz",allow_pickle=False) as s:
            idx=s["indices"]
            model=s["gatv2"].mean(0)
        matrices={mode:np.zeros((len(data.rows),data.x.shape[1])) for mode in ("random","class_prior","conditional_prior")}
        for fit,hold in splits:
            for mode,p in priors(data,fit,hold).items():
                matrices[mode][hold]=p
        report={mode:audited_pair("gnn2",data,model,p[idx],idx) for mode,p in matrices.items()}
        write(out/f"{name}.json",{"scope":"development proxy; case-matched independent P0",
              "support":train.n_support(data,idx),
              "conditional_definition":"Max absolute observed change candidate class if unique and nonzero plus floor(candidate count/4); backoff to class prior with strength 8; no learned anomaly or root class from held data.",
              "comparisons":report})
    finish(out)
    status("Independent audit root class, conditional and expected-random priors scored on saved development OOF.")


if __name__=="__main__":
    main()
