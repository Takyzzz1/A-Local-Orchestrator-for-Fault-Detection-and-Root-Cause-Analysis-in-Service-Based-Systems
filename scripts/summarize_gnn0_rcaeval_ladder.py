"""Summarize an already completed GNN0 ladder without fitting or opening data."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

OUT = Path("runs/rcaeval-v2/gnn0-teacher-dev")
METRICS = ("macro_f1_L1","macro_f1_L2")
CONFIG = ("stage","outer_or_dev_test","fit","validation","method","depth","condition")


def load(name):
    with (OUT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rows=load("LADDER.csv")
    grouped=defaultdict(list)
    index={}
    for r in rows:
        grouped[tuple(r[k] for k in CONFIG)].append(r)
        index[(r["stage"],r["validation"],r["method"],r["depth"],r["condition"],r["seed"],r["fit"])]=r
    if set(r["stage"] for r in rows)!={"P0","P1-STRICT","P1-LENIENT","P2-STRICT"}:
        raise ValueError("Partial ladder")
    means=[]
    for k,fold in sorted(grouped.items()):
        if len({r["seed"] for r in fold})!=5:
            raise ValueError(f"Incomplete seeds: {k}")
        item=dict(zip(CONFIG,k))
        for metric in METRICS:
            values=[float(r[metric]) for r in fold]
            item.update({metric+"_mean":mean(values),metric+"_sd":stdev(values)})
        item.update({k:fold[0][k] for k in ("n_train","n_val","absent_L1","absent_L2","absent_labels_L1","absent_labels_L2")})
        means.append(item)
    write("LADDER_SEED_SUMMARY.csv",means)
    contrasts=[]
    for left,right,left_condition,right_condition,caption in [
        ("P1-STRICT","P0",None,None,"STRICT vs old"),
        ("P1-LENIENT","P1-STRICT",None,None,"LENIENT vs STRICT"),
        ("P2-STRICT","P1-STRICT",None,None,"two fit systems vs one"),
        ("P2-STRICT","P2-STRICT","graph","edge-free","real edges vs edge-free"),
        ("P2-STRICT","P2-STRICT","graph","shuffled","real edges vs shuffled")]:
        buckets=defaultdict(lambda:defaultdict(list))
        for focal in rows:
            if focal["stage"]!=left or (left_condition and focal["condition"]!=left_condition):
                continue
            ref_condition=right_condition or focal["condition"]
            if left=="P2-STRICT" and right=="P1-STRICT":
                fits=focal["fit"].split("+")
                if focal["condition"]=="shuffled":
                    continue
            else:
                fits=[focal["fit"]]
            ref=[index[(right,focal["validation"],focal["method"],focal["depth"],ref_condition,focal["seed"],fit)] for fit in fits]
            for metric in METRICS:
                delta=float(focal[metric])-mean(float(r[metric]) for r in ref)
                buckets[(focal["method"],focal["depth"],focal["condition"],metric)][focal["fit"],focal["validation"]].append((focal["seed"],delta))
        for key,folds in sorted(buckets.items()):
            per_seed=defaultdict(list)
            fold_delta=[]
            for entries in folds.values():
                for seed,d in entries:
                    per_seed[seed].append(d)
                fold_delta.append(mean(d for _,d in entries))
            seed_delta=[mean(values) for values in per_seed.values()]
            d,sd=mean(seed_delta),stdev(seed_delta)
            win=sum(x>0 for x in fold_delta)
            contrasts.append(dict(contrast=caption,method=key[0],depth=key[1],condition=key[2],metric=key[3],
                                  mean_delta=d,sd_between_seeds=sd,folds_won=win,n_folds=len(folds),
                                  evidence=int(2*win>len(folds) and d>sd)))
    write("LADDER_CONTRASTS.csv",contrasts)
    teacher = load("TEACHER_QUALITY.csv")
    for row in teacher:
        row.pop("legacy_with_prior_L1", None)
        row.pop("legacy_correct", None)
    write("TEACHER_QUALITY.csv", teacher)
    inventory = load("RAW_INVENTORY.csv")
    for row in inventory:
        row["outside_after_selecting_canonical_representative"] = int((row["system"], row["raw"]) != ("OB", "redis"))
    write("RAW_INVENTORY.csv", inventory)

if __name__=="__main__":
    main()
