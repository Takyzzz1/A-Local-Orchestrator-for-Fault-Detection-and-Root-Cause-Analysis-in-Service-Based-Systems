"""Paired cluster uncertainty and structural per-class metrics without opening Test."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from build_split_v2 import read_csv
from run_dec04_gnn0_resolver import cluster_draws
from split_v2_sprint_common import RUNS, SCOPE, check_deadline, finish, read, status, write


def metrics(y,z):
    return np.asarray([roc_auc_score(y,z),average_precision_score(y,z)])


def main():
    check_deadline()
    if (RUNS/"final-test-v1/OPENED.json").exists():
        raise RuntimeError("Paired diagnostics must finish before Test opens")
    out=RUNS/"split-v2-paired-audit-v1"
    d1=RUNS/"split-v2-gnn1-v1"
    d0=RUNS/"split-v2-gnn0-v1"
    if out.exists():
        raise FileExistsError(out)
    scores=read_csv(d1/"logits.csv")
    result={}
    for split in ("train_oof","validation"):
        rows=[r for r in scores if r["split_v2"]==split]
        y=np.array([int(r["label"]) for r in rows])
        groups=np.array([r["key"] for r in rows])
        a=np.array([float(r["telemetry_only_probability"]) for r in rows])
        b=np.array([float(r["nonsemantic_rf_probability"]) for r in rows])
        selected=[ix for ix in cluster_draws(groups,1200) if len(np.unique(y[ix]))==2]
        draws=[metrics(y[ix],a[ix])-metrics(y[ix],b[ix]) for ix in selected]
        result[split]={"rows":len(rows),"keys":len(set(groups)),"delta_auc_ap":(metrics(y,a)-metrics(y,b)).tolist(),
                       "paired_key_ci95":np.quantile(draws,[.025,.975],axis=0).T.tolist()}
    cls=read(d0/"report.json")
    tables={}
    for protocol,items in cls["cv"].items():
        tables[protocol]={}
        for model,values in items.items():
            matrix=np.asarray(values["all"]["confusion_with_abstain_last"])
            square=matrix[:,:len(cls["classes"])]
            diag=square.diagonal()
            support=matrix.sum(1)
            recall=diag/support.clip(min=1)
            precision=diag/square.sum(0).clip(min=1)
            f1=2*precision*recall/(precision+recall).clip(min=1e-12)
            tables[protocol][model]={"macro_f1":float(f1[support>0].mean()),
                "balanced_accuracy":float(recall[support>0].mean()),
                "classes":{name:{"support":int(support[i]),"precision":float(precision[i]),
                                 "recall":float(recall[i]),"f1":float(f1[i])} for i,name in enumerate(cls["classes"])}}
    out.mkdir()
    write(out/"report.json",{"scope":SCOPE,"status":"RAN","seeds":[1305,1306,1307],
         "method":"1,200 paired key-cluster bootstrap draws of original predictions. No fitting or Test access.",
         "gnn1_telemetry_minus_rf":result,"gnn0_structural_class_tables":tables})
    finish(out)
    status("C bổ sung RAN · CI ghép cặp telemetry–RF và precision/recall/F1 cấu trúc đã lưu.")


if __name__=="__main__":
    main()
