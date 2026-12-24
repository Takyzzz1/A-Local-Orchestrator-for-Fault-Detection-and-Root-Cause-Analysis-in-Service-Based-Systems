"""Evaluate fixed GNN0 forests on bundle and scenario-family holdouts."""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from audit_gnn0_normalized_group_key_cv import DATASET, SEEDS, extract_context, load_shapes, make_features, norm_group


FAMILIES = ("joint-hpa-namespace", "joint-topology", "access", "config", "controller", "cronjob",
            "deployment", "gateway", "infra", "mount", "pod", "rbac", "route", "storage", "tls")


def family(bundle):
    stem = bundle.removeprefix("gnn12-")
    return next(name for name in FAMILIES if stem.startswith(name+"-"))


def local_means(neighbor, keys):
    means = neighbor.copy()
    for key in np.unique(keys):
        ids = np.flatnonzero(keys == key)
        means[ids] = neighbor[ids].mean(axis=0)
    return means


def feature_modes(rows, context, fit, keys):
    matrices, _, _ = make_features(rows, context, fit)
    base, joined = matrices["base"], matrices["base_plus_neighbor"]
    return {"rf_base": base, "rf_neighbor": joined,
            "rf_neighbor_group_mean": np.column_stack((base, local_means(joined[:, base.shape[1]:], keys)))}


def forest(seed):
    return RandomForestClassifier(160, min_samples_leaf=2, max_features="sqrt",
                                  class_weight="balanced_subsample", random_state=seed, n_jobs=1)


def measure(y, p, class_ids):
    return {"accuracy": float(np.mean(y == p)),
            "macro_f1": float(f1_score(y, p, labels=class_ids, average="macro", zero_division=0))}


def confidence(y, predictions, eligibility, cluster, num_classes):
    rng = np.random.default_rng(931)
    partitions = [np.flatnonzero(cluster == key) for key in np.unique(cluster)]
    by_seed = []
    for p in predictions:
        draws = []
        for _ in range(250):
            idx = np.concatenate([partitions[j] for j in rng.integers(len(partitions), size=len(partitions))])
            eligible = idx[eligibility[idx]]
            if not len(eligible):
                continue
            all_scores = measure(y[idx], p[idx], np.arange(num_classes))
            eligible_scores = measure(y[eligible], p[eligible], np.unique(y[eligible]))
            draws.append([*all_scores.values(), *eligible_scores.values()])
        by_seed.append(np.asarray(draws))
        rng = np.random.default_rng(931)
    keys = ("all_accuracy", "all_macro_f1", "seen_accuracy", "seen_macro_f1")
    return dict(zip(keys, np.quantile(np.mean(by_seed, axis=0), [.025,.975], axis=0).T.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="gnn0-bundle-family-cv-v1")
    args = parser.parse_args()
    out = DATASET / "runs" / args.output
    if out.exists() or out.parent != DATASET / "runs":
        raise ValueError("Choose a new run directory name")
    rows, source = load_shapes(DATASET)
    context = extract_context(rows, source)
    classes = sorted(source["classes"])
    classes_idx = np.arange(len(classes))
    y = np.array([classes.index(r["target_entity_class"]) for r in rows])
    bundles = np.array([r["source_bundle"] for r in rows])
    families = np.array([family(b) for b in bundles])
    keys = np.array([f"{r['split']}:{r['source_bundle']}:{norm_group(r['group_id'])}" for r in rows])
    mapping = {b: {"family": family(b), "classes": [classes[i] for i in np.unique(y[bundles == b])]}
               for b in np.unique(bundles)}
    family_classes = {f: [classes[i] for i in np.unique(y[families == f])] for f in np.unique(families)}
    assert len(mapping) == 36
    report = {"status": "development proxy, không phải Test",
              "split": "5-fold GroupKFold pooled Train+Validation by family or bundle. No hyperparameter tuning.",
              "seeds": SEEDS, "ci": "250 cluster bootstrap draws of fixed OOF predictions; average of three seeds.",
              "group_mean": "Within split and source bundle, repeated normalized group rows contribute an unlabeled aggregate. Uses held-out rows jointly; a retrospective diagnostic rather than an online feature.",
              "cv": {}}
    for level, groups in (("family", families), ("bundle", bundles)):
        pred = defaultdict(lambda: np.full((len(SEEDS),len(y)),-1))
        seen = np.zeros(len(y), dtype=bool)
        specs = []
        for fold, (fit, hold) in enumerate(GroupKFold(5).split(y, y, groups)):
            available = np.unique(y[fit])
            seen[hold] = np.isin(y[hold], available)
            lines = {"fold": fold, "holdout": sorted(set(groups[hold])), "fit_rows": len(fit), "held_rows": len(hold),
                     "seen_rows": int(seen[hold].sum()),
                     "classes_absent_from_fit": [classes[i] for i in classes_idx if i not in available],
                     "models": {}}
            for mode, x in feature_modes(rows, context, fit, keys).items():
                per_seed = []
                for j, seed in enumerate(SEEDS):
                    p = forest(seed).fit(x[fit], y[fit]).predict(x[hold])
                    pred[mode][j,hold] = p
                    eligible = seen[hold]
                    per_seed.append({"seed": seed, "all": measure(y[hold], p, classes_idx),
                                     "seen": measure(y[hold][eligible], p[eligible], np.unique(y[hold][eligible]))
                                     if eligible.any() else None})
                lines["models"][mode] = per_seed
            specs.append(lines)
        summary = {}
        for mode, predictions in pred.items():
            assert (predictions >= 0).all()
            point = [{"all": measure(y,p,classes_idx), "seen": measure(y[seen],p[seen],np.unique(y[seen]))}
                     for p in predictions]
            class_f1 = np.mean([f1_score(y,p,labels=classes_idx,average=None,zero_division=0)
                                for p in predictions], axis=0)
            summary[mode] = {"by_seed": point, "per_class_f1": dict(zip(classes,class_f1.tolist())),
                             "group_ci": confidence(y,predictions,seen,keys,len(classes)),
                             "bundle_ci": confidence(y,predictions,seen,bundles,len(classes))}
        report["cv"][level] = {"folds": specs, "seen_rows": int(seen.sum()), "models": summary}
        print(level, flush=True)
    va = np.array([i for i,r in enumerate(rows) if r["split"]=="validation"])
    tr = np.array([i for i,r in enumerate(rows) if r["split"]=="train"])
    kinds = [{t.split(":",1)[1] for w in weights for t,n in w.items() if n} for weights in context]
    by_key = defaultdict(set)
    for i in va:
        by_key[keys[i]].update(kinds[i])
    observed = [i for i in va if kinds[i]]
    broadcast = [i for i in va if not kinds[i] and by_key[keys[i]]]
    assert (len(observed),len(broadcast)) == (54,12)
    pred = {m: [forest(s).fit(x[tr],y[tr]).predict(x[va]) for s in SEEDS]
            for m,x in feature_modes(rows,context,tr,keys).items()}
    for name, subset in (("own_neighbor", observed),("broadcast_only",broadcast)):
        counts = defaultdict(Counter)
        for i in subset:
            counts[classes[y[i]]].update(kinds[i] if kinds[i] else by_key[keys[i]])
        ids = np.flatnonzero(np.isin(va, subset))
        support = np.unique(y[va[ids]])
        report[name] = {"rows": len(subset), "crosstab": {k:dict(v) for k,v in counts.items()},
                        "per_class_f1": {m:dict(zip((classes[i] for i in support),
                            np.mean([f1_score(y[va[ids]],p[ids],labels=support,average=None,zero_division=0)
                                     for p in ps],axis=0).tolist())) for m,ps in pred.items()}}
    followup = json.loads((DATASET/"runs/critique-followup-v7/report.json").read_bytes())
    prior = followup["gnn2_group_difficulty"]["groups"]["unmatched_key"]
    n = prior["incidents"]
    assert n == 24
    cp = binomtest(round(n*prior["global_class_prior"]["hit_at_1"]),n).proportion_ci(method="exact")
    report["gnn2_unmatched"] = {"incidents": n, "classes": prior["root_class_incidents"],
                               "class_prior": prior["global_class_prior"],"key_prior": prior["key_class_prior"],
                               "hit_at_1_clopper_pearson_95ci_both": [cp.low,cp.high],
                               "mrr_group_bootstrap_95ci_both": prior["key_prior_group_bootstrap_95ci"]["mrr"],
                               "note": "Deterministic Train priors; unseen keys fall back to the class prior. Exact binomial CI applies to Hit@1, not MRR."}
    out.mkdir()
    for name, item in (("families.json",{"bundles":mapping,"family_classes":family_classes}),("report.json",report)):
        (out/name).write_text(json.dumps(item,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    md = "# GNN0 – development proxy, không phải Test\n\n"+report["split"]+" "+report["ci"]+"\n\n"
    md += "| Holdout | Mô hình | Accuracy toàn bộ [CI group] | Macro-F1 toàn bộ | Accuracy lớp đã thấy | Macro-F1 lớp đã thấy |\n|---|---|---|---:|---:|---:|\n"
    for level,val in report["cv"].items():
        for mode, item in val["models"].items():
            mean = {scope:{metric:np.mean([s[scope][metric] for s in item["by_seed"]])
                           for metric in ("accuracy","macro_f1")} for scope in ("all","seen")}
            lo,hi = item["group_ci"]["all_accuracy"]
            md += f"| {level} | {mode} | {mean['all']['accuracy']:.3f} [{lo:.3f}, {hi:.3f}] | {mean['all']['macro_f1']:.3f} | {mean['seen']['accuracy']:.3f} | {mean['seen']['macro_f1']:.3f} |\n"
    md += "\nChi tiết lớp vắng ở từng fold, F1 từng lớp, CI group/bundle và hai crosstab (54 dòng có neighbor và 12 dòng broadcast-only) nằm trong [report.json](report.json).\n\n"
    md += f"GNN2 trên 24 incident khóa chưa thấy: hai prior cùng Hit@1 10/24 ({cp.low:.3f}–{cp.high:.3f}, CI Clopper–Pearson 95%) và MRR 0,625 (CI group 0,497–0,757). Key prior dùng class prior khi khóa chưa thấy.\n"
    (out/"REPORT.md").write_text(md,encoding="utf-8")


if __name__ == "__main__":
    main()
