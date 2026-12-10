"""Post-ladder GNN0 baselines, taxonomy, and cross-fitted L1 hybrid."""
import csv
from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from gnn0_rcaeval_ladder import OUT, ROOT, SEEDS, STRICT, combined, features, old, write_table

REPLICATES = 1000
RANDOM_SEED = 2541


def score(y, p):
    return f1_score(y, p, labels=sorted(set(y)), average="macro", zero_division=0)


def interval(samples):
    a=np.asarray(samples)
    return float(a.mean()),*map(float,np.quantile(a,[.025,.975]))


def baselines(catalog):
    parents={l2:l1 for l1,l2 in catalog.values()}
    compare=[]
    simulated={}
    for offset,system in enumerate(old.SYSTEMS):
        train=Counter(l2 for (s,_),(_,l2) in catalog.items() if s!=system)
        labels=[v for (s,_),v in sorted(catalog.items()) if s==system]
        y1,y2=zip(*labels)
        classes=sorted(train)
        prob=np.asarray([train[k] for k in classes])/train.total()
        rng=np.random.default_rng(RANDOM_SEED+offset)
        majority=[classes[int(prob.argmax())]]*len(y2)
        random=rng.choice(classes,size=(REPLICATES,len(y2)),p=prob)
        simulated[system]={}
        for method,predictions in (("majority",[majority]*REPLICATES),("frequency_random",random)):
            scores=np.asarray([(score(y1,[parents[p] for p in pred]),score(y2,pred)) for pred in predictions])
            simulated[system][method]=scores
    for system in (*old.SYSTEMS,"macro_system_mean"):
        for method in ("majority","frequency_random"):
            samples=(np.mean([simulated[s][method] for s in old.SYSTEMS],axis=0)
                     if system=="macro_system_mean" else simulated[system][method])
            a,b=interval(samples[:,0]),interval(samples[:,1])
            compare.append(dict(system=system,method=method,depth="",condition="none",n=REPLICATES,
                                interval_type="randomization_percentiles" if method=="frequency_random" else "deterministic",
                                macro_f1_L1=a[0],L1_low=a[1],L1_high=a[2],L1_seed_sd="",
                                macro_f1_L2=b[0],L2_low=b[1],L2_high=b[2],L2_seed_sd=""))
    model=defaultdict(list)
    for r in old.rows(OUT/"LADDER.csv"):
        if r["stage"]=="P2-STRICT" and r["method"] not in ("majority","frequency_random"):
            model[r["validation"],r["method"],r["depth"],r["condition"]].append(r)
    for key,samples in sorted(model.items()):
        system,method,depth,cond=key
        l1=[float(r["macro_f1_L1"]) for r in samples]
        l2=[float(r["macro_f1_L2"]) for r in samples]
        compare.append(dict(system=system,method=method,depth=depth,condition=cond,n=len(samples),
                            interval_type="seed_sd",macro_f1_L1=np.mean(l1),L1_low="",L1_high="",L1_seed_sd=np.std(l1,ddof=1),
                            macro_f1_L2=np.mean(l2),L2_low="",L2_high="",L2_seed_sd=np.std(l2,ddof=1)))
    for method,depth,cond in sorted({k[1:] for k in model}):
        per_seed=defaultdict(list)
        for s in old.SYSTEMS:
            for r in model[s,method,depth,cond]:
                per_seed[r["seed"]].append([float(r["macro_f1_L1"]),float(r["macro_f1_L2"])])
        a=np.asarray([np.mean(v,axis=0) for v in per_seed.values()])
        compare.append(dict(system="macro_system_mean",method=method,depth=depth,condition=cond,n=len(a),
                            interval_type="seed_sd",macro_f1_L1=a[:,0].mean(),L1_low="",L1_high="",L1_seed_sd=a[:,0].std(ddof=1),
                            macro_f1_L2=a[:,1].mean(),L2_low="",L2_high="",L2_seed_sd=a[:,1].std(ddof=1)))
    write_table("P2_COMPARISON.csv",compare)


def coarse(catalog):
    counts=defaultdict(Counter)
    parent={}
    for (sys,_),(l1,l2) in catalog.items():
        counts[l2][sys]+=1
        parent[l2]=l1
    mapping={k:k if len(counts[k])>=2 else v+"-other" for k,v in parent.items()}
    write_table("L2_COARSE_MAP.csv",[
        dict(L2=k,L1=parent[k],L2_COARSE=mapping[k],systems="|".join(sorted(n)),system_count=len(n),
             OB_services=n["OB"],SS_services=n["SS"],TT_services=n["TT"],services=n.total(),
             reason="shared_across_at_least_two_systems" if len(n)>=2 else "single_system_grouped_under_L1_parent")
        for k,n in sorted(counts.items())])
    folds=[]
    for s in old.SYSTEMS:
        before_test={l2 for (sys,_),(_,l2) in catalog.items() if sys==s}
        before_train={l2 for (sys,_),(_,l2) in catalog.items() if sys!=s}
        train={mapping[k] for k in before_train}
        valid={mapping[k] for k in before_test}
        missing=sorted(valid-train)
        folds.append(dict(system=s,train_classes=len(train),test_classes=len(valid),absent_before=len(before_test-before_train),
                          absent_after=len(missing),absent_L2_COARSE="|".join(missing)))
    write_table("L2_COARSE_FOLDS.csv",folds)
    print("coarse",len(counts),"to",len(set(mapping.values())),folds,flush=True)


def strict_dev(catalog):
    src=ROOT/"phase1-taxonomy"
    seal=old.manifest(src)
    cases=old.rows(old.verified(src,seal,"TIMING_METADATA.csv"))
    key=old.verified(src,seal,"scorer-key").read_bytes()
    audit=old.rows(ROOT/"gnn0-clean-dev/IDENTITY_AUDIT.csv")
    decisions={(r["system"],r["raw"]):r["canonical"] for r in audit}
    dev={}
    for outer in old.SYSTEMS:
        allowed=tuple(s for s in old.SYSTEMS if s!=outer)
        for s in allowed:
            if s not in dev:
                dev[s]=features.build_features(src,seal,ROOT,s,allowed,cases,catalog,decisions,key)
                print("prepared",s,len(dev[s][0]),flush=True)
    return dev


def rf_prob(dev, fit, target):
    assert target not in fit
    train=combined([dev[s] for s in fit],STRICT)
    test=combined([dev[target]],STRICT)
    indices=old.labeled_ids(train[3])
    y=[train[3][i][1] for i in indices]
    parents={l2:l1 for l1,l2 in train[3]}
    x=np.nan_to_num(train[1][indices],nan=0)
    z=np.nan_to_num(test[1],nan=0)
    scaler=StandardScaler().fit(x)
    a,b=scaler.transform(x),scaler.transform(z)
    l1=sorted(set(parents.values()))
    probability=np.zeros((len(z),len(l1)))
    for seed in SEEDS:
        clf=RandomForestClassifier(n_estimators=48,max_depth=5,random_state=seed,n_jobs=1)
        clf.fit(a,y)
        p=clf.predict_proba(b)
        for j,k in enumerate(clf.classes_):
            probability[:,l1.index(parents[k])]+=p[:,j]/len(SEEDS)
    return {name:(l1[int(i)],float(row[i])) for name,row,i in zip(test[0],probability,np.argmax(probability,axis=1))}


def hybrid(dev,catalog,teacher):
    rows=[]
    for system in old.SYSTEMS:
        fit=tuple(s for s in old.SYSTEMS if s!=system)
        calibration=[]
        for inner in fit:
            pred=rf_prob(dev,tuple(s for s in fit if s!=inner),inner)
            calibration.extend((p,guess==catalog[inner,name][0]) for name,(guess,p) in pred.items()
                               if not teacher[inner,name])
        thresholds={0.0,2.0,*(p for p,_ in calibration)}
        def utility(t):
            accepted=[correct for p,correct in calibration if p>=t]
            return sum(1 if c else -1 for c in accepted),len(accepted),-t
        threshold=max(thresholds,key=utility) if calibration else 2.0
        if threshold==2:
            threshold=1.01
        prediction=rf_prob(dev,fit,system)
        for (s,name),(truth,_) in sorted(catalog.items()):
            if s!=system:
                continue
            matches=teacher[s,name]
            if matches:
                guess=matches[0]
                candidate,confidence="",""
                source="first_match_review" if len(matches)>1 else "unique_match"
            else:
                candidate,confidence=prediction[name]
                guess=candidate if confidence>=threshold else "unknown"
                source="RF" if guess!="unknown" else "abstain"
            rows.append(dict(system=s,service=name,truth_L1=truth,predicted_L1=guess,source=source,
                             review=int(len(matches)>1),assigned=int(guess!="unknown"),correct=int(guess==truth),
                             rf_candidate=candidate,rf_confidence=confidence,threshold=threshold,
                             inner_unmatched_n=len(calibration),
                             inner_accepted_n=sum(p>=threshold for p,_ in calibration),
                             inner_correct_n=sum(p>=threshold and c for p,c in calibration)))
    write_table("HYBRID_L1.csv",rows)
    stats=[]
    for system in (*old.SYSTEMS,"pooled"):
        scope=[r for r in rows if system=="pooled" or r["system"]==system]
        counts=Counter(r["source"] for r in scope)
        n=len(scope)
        tagged=sum(r["assigned"] for r in scope)
        correct=sum(r["correct"] for r in scope)
        stats.append(dict(system=system,services=n,assigned=tagged,coverage=tagged/n,
                          correct=correct,assigned_accuracy=correct/tagged,review=sum(r["review"] for r in scope),
                          unmatched_count=counts["RF"]+counts["abstain"],RF_assigned=counts["RF"],
                          abstained=counts["abstain"],macro_f1_L1=score([r["truth_L1"] for r in scope],
                                                                     [r["predicted_L1"] for r in scope])))
    write_table("HYBRID_L1_SUMMARY.csv",stats)
    print("hybrid",stats,flush=True)


def main():
    old.guard(ROOT)
    catalog={(r["system"],r["canonical"]):(r["L1"],r["L2"]) for r in old.rows(ROOT/"gnn0-clean-dev/CLEAN_IDENTITIES.csv")}
    teacher={(r["system"],r["service"]):r["matches"].split("|") if r["matches"] else []
             for r in old.rows(OUT/"TEACHER_QUALITY.csv")}
    assert len(catalog)==89 and set(catalog)==set(teacher)
    spec=dict(random_seed=RANDOM_SEED,replicates=REPLICATES,
              RF="P2 RF, predict L2 then sum its probabilities for each L1, ensemble of five seeds",
              unknown_threshold="Nested LOSO using only rule-unmatched inner records. Maximize correct minus incorrect accepted predictions; break ties by coverage, then lower threshold.",
              coarse="Keep exact L2 if present in two or more systems; otherwise map to L1-other.",
              source_sha256=old.digest(__import__("pathlib").Path(__file__)))
    old.write_json(OUT/"POST_LADDER_SPEC.json",spec)
    (OUT/"POST_LADDER_SPEC.sha256").write_text(old.digest(OUT/"POST_LADDER_SPEC.json")+"\n")
    baselines(catalog)
    coarse(catalog)
    hybrid(strict_dev(catalog),catalog,teacher)


if __name__=="__main__":
    main()
