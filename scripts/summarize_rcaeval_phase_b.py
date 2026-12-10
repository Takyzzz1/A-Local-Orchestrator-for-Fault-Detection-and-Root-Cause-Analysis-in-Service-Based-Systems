"""Summarize saved Phase B predictions per fold/system and apply the locked gate."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

OUT=Path("runs/rcaeval-v2/gnn12-phaseA")
SCORES=("hit_at_1","hit_at_3","mrr")


def read(name):
    with (OUT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def dump(name,rows):
    with (OUT/name).open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def stats(values):
    return mean(values),stdev(values) if len(values)>1 else None


def per_fold(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in ("axis","outer","system","method"))].append(r)
    result=[]
    for k,v in sorted(grouped.items()):
        d=dict(zip(("axis","outer","system","method"),k),n_seeds=len(v),n_cases=int(v[0]["n_cases"]))
        for m in SCORES:
            d[m+"_mean"],d[m+"_seed_sd"]=stats([float(r[m]) for r in v])
        result.append(d)
    dump("GNN2_PHASEB_FOLD_SD.csv",result)
    return result


def aggregate(rows):
    data=defaultdict(lambda:defaultdict(list))
    for r in rows:
        data[r["method"],r["system"]][r["seed"]].append(r)
    result=[]
    for key,by_seed in sorted(data.items()):
        d=dict(method=key[0],system=key[1],n_seeds=len(by_seed),
               n_folds=len({(r["axis"],r["outer"]) for group in by_seed.values() for r in group}))
        for metric in SCORES:
            avg=[mean(float(r[metric]) for r in group) for group in by_seed.values()]
            d[metric+"_mean"],d[metric+"_seed_sd"]=stats(avg)
        result.append(d)
    dump("GNN2_PHASEB_SYSTEM_SUMMARY.csv",result)
    return result


def gate(rows,fold):
    keys=sorted({(r["axis"],r["outer"]) for r in rows})
    assert len(keys)==14
    per_seed={(r["axis"],r["outer"],r["method"],r["seed"]):float(r["hit_at_1"])
              for r in rows if r["system"]=="all"}
    per_fold={(r["axis"],r["outer"],r["method"]):r["hit_at_1_mean"] for r in fold if r["system"]=="all"}
    simple={}
    for real,shuffled,seeds in (("GATv2_real","GATv2_shuffled",[1305,1306,1307]),
                               ("RF_neighbor_real","RF_neighbor_shuffled",[1305,1306,1307,1308,1309])):
        a=[[per_seed[k+(real,str(seed if real=="GATv2_real" else 1305))] for k in keys] for seed in seeds]
        comparisons={}
        for ref in ("RF_full",shuffled):
            b=[[per_seed[k+(ref,str(seed if ref==shuffled else 1305))] for k in keys] for seed in seeds]
            diff=[[x-y for x,y in zip(p,q)] for p,q in zip(a,b)]
            seed_means=list(map(mean,diff))
            fold_delta=list(map(mean,zip(*diff)))
            comparisons[ref]=dict(folds_won=sum(x>0 for x in fold_delta),mean_delta=mean(seed_means),
                                  seed_sd=stdev(seed_means) if not (real=="RF_neighbor_real" and ref=="RF_full") else None)
        both=sum(per_fold[k+(real,)]>max(per_fold[k+("RF_full",)],per_fold[k+(shuffled,)]) for k in keys)
        evidence=(both>len(keys)/2 and all(d["seed_sd"] is not None and d["mean_delta"]>d["seed_sd"] for d in comparisons.values()))
        simple[real]=dict(comparisons=comparisons,both_won_in_folds=both,confirmed=evidence)
    gat=mean(per_fold[k+("GATv2_real",)] for k in keys)
    simple["gat_training_failure"]=gat<.776
    simple["gat_hit1"]=gat
    simple["mlp_threshold"]=.776
    with (OUT/"GNN2_PHASEB_GATE.json").open("x",encoding="utf-8") as f:
        json.dump(simple,f,indent=2)
    return simple


def main():
    rows=read("GNN2_PHASEB.csv")
    fold=per_fold(rows)
    agg=aggregate(rows)
    decision=gate(rows,fold)
    print(json.dumps(decision,indent=2))
    for r in agg:
        if r["system"]=="all":
            print(r["method"],r["n_seeds"],*[round(r[k+"_mean"],4) for k in SCORES],r["hit_at_1_seed_sd"])


if __name__=="__main__":
    main()
