"""Separate deterministic source resolution from learned DKG class prediction."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from audit_gnn0_bundle_family_cv import DATASET, SEEDS, family, forest, load_shapes, make_features
from evaluate_gnn0_source_kind_fallback import exact_kinds

STATUS = "development proxy, không phải Test"
PLURALS = {
    "deployments": "Deployment", "statefulsets": "StatefulSet", "daemonsets": "DaemonSet",
    "jobs": "Job", "cronjobs": "CronJob", "services": "KubernetesService", "ingresses": "Ingress",
    "networkpolicies": "NetworkPolicy", "gateways": "Gateway", "httproutes": "Route", "routes": "Route",
    "horizontalpodautoscalers": "HorizontalPodAutoscaler", "serviceaccounts": "ServiceAccount",
    "roles": "Role", "rolebindings": "RoleBinding", "secrets": "Secret", "configmaps": "ConfigMap",
    "persistentvolumes": "PersistentVolume", "persistentvolumeclaims": "PersistentVolumeClaim",
    "storageclasses": "StorageClass", "certificates": "Certificate", "applications": "Application",
    "tasks": "Task", "namespaces": "Namespace",
}
API = re.compile(r"/(?:api/v[0-9]+|apis/[a-z0-9.-]+/v[0-9]+[a-z0-9]*)/(?:namespaces/[^/#?]+/)?([a-z]+)/[^/#?]+(?:#[^?]*)?")


def locator_class(locator):
    match = API.fullmatch(locator)
    return PLURALS.get(match[1]) if match and "#" not in locator else None


def row_locator(row):
    uid = row["target_entity_id"]
    locators = [entry["source_locator"] for w in row["windows"]
                if (entry := w["telemetry_by_entity"].get(uid)) and entry.get("source_locator")]
    choices = {locator_class(loc) for loc in locators}
    return next(iter(choices)) if len(choices) == 1 else None


def protocol_folds(rows):
    bundle = np.array([r["source_bundle"] for r in rows])
    families = np.array([family(b) for b in bundle])
    train = np.array([i for i,r in enumerate(rows) if r["split"] == "train"])
    val = np.array([i for i,r in enumerate(rows) if r["split"] == "validation"])
    return {"bundle": list(GroupKFold(5).split(bundle,groups=bundle)),
            "leave_family_out": [(np.flatnonzero(families!=f),np.flatnonzero(families==f))
                                 for f in sorted(set(families))],
            "validation_reference": [(train,val)]}


def fold_probabilities(x, y, fit, hold, seed, n_classes):
    model = forest(seed).fit(x[fit], y[fit])
    p = np.zeros((len(hold), n_classes))
    p[:,model.classes_] = model.predict_proba(x[hold])
    return p


def cluster_draws(groups, reps=500):
    rng = np.random.default_rng(1204)
    blocks = [np.flatnonzero(groups==g) for g in sorted(set(groups))]
    return [np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
            for _ in range(reps)]


def classification(y, pred, classes, groups):
    covered = pred >= 0
    correct = pred == y
    measures = {"coverage": covered, "all_row_accuracy": correct}
    point = {k:float(v.mean()) for k,v in measures.items()}
    point["conditional_accuracy"] = float(correct[covered].mean()) if covered.any() else None
    point["rows"] = len(y)
    point["resolved_rows"] = int(covered.sum())
    point["abstain_rows"] = int((~covered).sum())
    draws = cluster_draws(groups)
    intervals = {k: np.quantile([v[ix].mean() for ix in draws],[.025,.975]).tolist() for k,v in measures.items()}
    selected = [correct[ix][covered[ix]].mean() for ix in draws if covered[ix].any()]
    intervals["conditional_accuracy"] = np.quantile(selected,[.025,.975]).tolist() if selected else None
    point["group_ci95"] = intervals
    labels = np.arange(len(classes))
    support = np.bincount(y,minlength=len(classes))
    f1 = f1_score(y,pred,labels=labels,average=None,zero_division=0)
    point["per_class"] = {c: {"rows": int(support[i]), "covered": int((covered & (y==i)).sum()),
                              "correct": int((correct & (y==i)).sum()), "f1": float(f1[i]) if support[i] else None}
                          for i,c in enumerate(classes)}
    point["confusion_with_abstain_last"] = confusion_matrix(y,np.where(covered,pred,len(classes)),
                                                             labels=np.arange(len(classes)+1))[:-1].tolist()
    return point


def resolver_inputs():
    rows, metadata = load_shapes(DATASET)
    classes = sorted(metadata["classes"])
    kinds = exact_kinds(rows,DATASET,metadata)
    locators = [row_locator(r) for r in rows]
    k,p = (np.array([classes.index(c) if c in classes else -1 for c in resolved]) for resolved in (kinds,locators))
    conflict = (k>=0)&(p>=0)&(k!=p)
    union = np.where(conflict,-1,np.where(k>=0,k,p))
    y = np.array([classes.index(r["target_entity_class"]) for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    return rows, classes, y, groups, k, p, union, conflict


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--name",default="dec04-gnn0-resolver-v1")
    a = arg.parse_args()
    out = DATASET/"runs"/a.name
    if out.exists() or out.parent != DATASET/"runs":
        raise ValueError("Select an unused run name")
    rows,classes,y,groups,k,p,union,conflict = resolver_inputs()
    c = len(classes)
    report = {"status": STATUS, "seeds": SEEDS, "classes": classes, "plural_map": PLURALS,
              "api_policy": "Exact Kubernetes API object path; Pod paths and subobject fragments abstain.",
              "union_policy": "Agreement or one usable rule wins; disagreement abstains and routes to fallback.",
              "split": "Pooled 5-fold GroupKFold by bundle; exact leave-one-family-out with unseen classes disclosed; frozen Validation is reference.",
              "ci": "500 bootstrap draws by group, percentile 95%; rule has no RNG.",
              "results": {}}
    ledger = []
    for protocol, folds in protocol_folds(rows).items():
        probabilities = np.zeros((len(SEEDS),len(y),c))
        seen = np.zeros(len(y),dtype=bool)
        fold_rows = []
        for fit,hold in folds:
            seen[hold] = np.isin(y[hold],np.unique(y[fit]))
            xx, _, _ = make_features(rows,[[] for _ in rows],fit)
            x = xx["base"]
            for j,seed in enumerate(SEEDS):
                probabilities[j,hold] = fold_probabilities(x,y,fit,hold,seed,c)
            fold_rows.append({"held_bundles": sorted({rows[i]["source_bundle"] for i in hold}),
                              "fit_rows": len(fit), "held_rows": len(hold),
                              "absent_classes": [classes[t] for t in range(c) if t not in y[fit]]})
        ids = np.concatenate([hold for _,hold in folds])
        model = probabilities.mean(axis=0).argmax(axis=1)
        hybrid = np.where(union>=0,union,model)
        result = {"folds": fold_rows, "overlap": int(((k[ids]>=0)&(p[ids]>=0)).sum()),
                  "conflicts": int(conflict[ids].sum()),
                  "conflict_pairs": [{"kind": classes[k[i]],"api": classes[p[i]],"row":int(i)}
                                     for i in ids if conflict[i]],
                  "fallback_class_counts": {name:int(((y[ids]==j)&(union[ids]<0)).sum())
                                            for j,name in enumerate(classes)},
                  "slices": {}}
        modes = {"kind_only":k,"api_only":p,"union_resolver_only":union,"model_only":model,"hybrid":hybrid}
        for label,slice_ids in (("all",ids),("classes_seen_in_fit",ids[seen[ids]]),("fallback_only",ids[union[ids]<0])):
            result["slices"][label] = {name:classification(y[slice_ids],pred[slice_ids],classes,groups[slice_ids])
                                        for name,pred in modes.items()}
        result["model_accuracy_by_seed"] = {
            str(seed):float((probabilities[j,ids].argmax(1)==y[ids]).mean()) for j,seed in enumerate(SEEDS)}
        report["results"][protocol]=result
        ledger.extend({"protocol":protocol,"row":int(i),"group":groups[i],"bundle":rows[i]["source_bundle"],
                       "label":classes[y[i]],**{name:classes[pred[i]] if pred[i]>=0 else ""
                                                 for name,pred in modes.items()}} for i in ids)
        print(protocol, result["slices"]["all"]["union_resolver_only"]["resolved_rows"], flush=True)
    out.mkdir()
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    with (out/"predictions.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)


if __name__ == "__main__":
    main()
