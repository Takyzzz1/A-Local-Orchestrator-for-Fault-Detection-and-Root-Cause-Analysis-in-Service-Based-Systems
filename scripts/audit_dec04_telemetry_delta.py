"""Compare telemetry-only and nonsemantic RF on identical held-out rows."""
import argparse
import csv
import json

import numpy as np
import torch
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from run_dec04_gnn0_resolver import STATUS, cluster_draws
from run_dec04_gnn1_nested import DATASET, DynamicEntityAnomalyModel, SEEDS, features, load, prepare, raw


def paired(y,a,b,clusters):
    def effect(idx):
        return [roc_auc_score(y[idx],a[idx])-roc_auc_score(y[idx],b[idx]),
                average_precision_score(y[idx],a[idx])-average_precision_score(y[idx],b[idx])]
    differences = [effect(ix) for ix in cluster_draws(clusters,500) if len(np.unique(y[ix]))==2]
    return np.quantile(differences,[.025,.975],axis=0).T.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="dec04-gnn1-telemetry-comparison-v1")
    parser.add_argument("--detector", default="dec04-gnn1-nested-v1")
    args = parser.parse_args()
    out=DATASET/"runs"/args.name
    detector=DATASET/"runs"/args.detector
    if out.exists() or out.parent!=DATASET/"runs" or detector.parent!=DATASET/"runs":
        raise ValueError("Choose a fresh run name")
    production=json.loads((detector/"report.json").read_bytes())
    torch.set_num_threads(1)
    rows,histories,y,context,base=load()
    assert production["orders"]==[[r["split"],r["group_id"],r["target_entity_id"],r["prediction_time"]] for r in rows]
    x=np.array([features(row) for row in rows])
    groups=np.array([r["group_id"] for r in rows])
    bundles=np.array([r["source_bundle"] for r in rows])
    report={"status":STATUS,"seeds":SEEDS,
            "protocol":"Same frozen detector folds and reproduced nonsemantic RF. Paired percentile bootstrap, 500 draws by group and bundle.",
            "results":{}}
    records=[]
    for protocol,info in production["results"].items():
        held=[]
        a=np.zeros(len(rows))
        b=np.zeros(len(rows))
        for j,fold in enumerate(info["folds"]):
            state=torch.load(detector/f"{protocol}-{j}-telemetry.pt",map_location="cpu",weights_only=True)
            fit,ix=state["fit"],state["hold"]
            logits=[]
            for s in state["outer"]:
                local={i:prepare(histories[i],rows[i],base,s["floor"],"telemetry_only") for i in ix}
                model=DynamicEntityAnomalyModel(local[ix[0]][0].node_features.shape[1],hidden=state["config"]["hidden"])
                model.load_state_dict(s["state"])
                logits.append(raw(model,local,ix))
            a[ix]=expit(np.mean(logits,axis=0)/state["temperature"])
            b[ix]=np.mean([RandomForestClassifier(300,min_samples_leaf=3,n_jobs=1,random_state=seed)
                           .fit(x[fit],y[fit]).predict_proba(x[ix])[:,1] for seed in SEEDS],axis=0)
            held.extend(ix)
        ix=np.asarray(held)
        metrics=info["models"]
        new_auc=roc_auc_score(y[ix],a[ix])
        rf_auc=roc_auc_score(y[ix],b[ix])
        assert abs(new_auc-metrics["telemetry_only"]["all"]["metrics"]["auc"])<1e-8
        assert abs(rf_auc-metrics["nonsemantic_rf"]["all"]["metrics"]["auc"])<1e-8
        report["results"][protocol]={"telemetry_auc":new_auc,"rf_auc":rf_auc,"delta_auc":new_auc-rf_auc,
               "delta_ap":average_precision_score(y[ix],a[ix])-average_precision_score(y[ix],b[ix]),
               "paired_group_ci_auc_ap":paired(y[ix],a[ix],b[ix],groups[ix]),
               "paired_bundle_ci_auc_ap":paired(y[ix],a[ix],b[ix],bundles[ix])}
        records.extend((protocol,i,groups[i],bundles[i],int(y[i]),bool(context[i]),a[i],b[i]) for i in ix)
    out.mkdir()
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    with (out/"predictions.csv").open("x",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["protocol","row","group","source_bundle","label","has_context","telemetry_score","rf_score"])
        writer.writerows(records)


if __name__=="__main__":
    main()
