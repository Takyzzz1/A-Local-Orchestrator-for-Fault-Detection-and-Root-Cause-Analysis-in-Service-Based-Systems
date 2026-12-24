"""CPU-only GNN0 feature and development split ladder."""
import ast
import csv
import importlib.metadata
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import gnn0_rcaeval_dev as old
import gnn0_rcaeval_features as features
from prepare_rcaeval_phase1 import CHANNELS

ROOT = Path("runs/rcaeval-v2")
OUT = ROOT/"gnn0-teacher-dev"
SEEDS = (1305, 1306, 1307, 1308, 1309)
FIELDS = (*CHANNELS, *features.FEATURES)
EXCLUDE = {"in_MongoDB","out_MongoDB","in_MySQL","out_MySQL","operation_storage",
           *CHANNELS,"metric_cpu_present","metric_memory_present"}
LENIENT = tuple(i for i,n in enumerate(FIELDS) if n not in EXCLUDE)
STRICT = tuple(i for i in LENIENT if FIELDS[i] not in {"metric_db_present","metric_queue_present"})


def write_table(name, rows):
    with (OUT/name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def shuffled(edges, seed):
    result = list(edges)
    seen = set(result)
    rng = np.random.default_rng(seed)
    if len(result) < 2:
        return result
    for _ in range(20*len(result)):
        i,j = rng.choice(len(result), size=2, replace=False)
        a,b = result[i]
        c,d = result[j]
        if a != c and b != d and a != d and c != b and (a,d) not in seen and (c,b) not in seen:
            seen.difference_update(((a,b),(c,d)))
            seen.update(((a,d),(c,b)))
            result[i],result[j] = (a,d),(c,b)
    assert Counter(a for a,_ in result) == Counter(a for a,_ in edges)
    assert Counter(b for _,b in result) == Counter(b for _,b in edges)
    return result


def combined(frames, indices, shuffle_seed=None):
    names, matrix, edges, labels = [], [], [], []
    for frame in frames:
        ids, x, pairs, y = frame
        if shuffle_seed is not None:
            pairs = shuffled(pairs, shuffle_seed + len(names))
        edges.extend((a+len(names),b+len(names)) for a,b in pairs)
        names.extend(ids)
        matrix.append(x[:,indices])
        labels.extend(y)
    return names,np.concatenate(matrix),edges,labels


def teacher_and_inventory(catalog, audit):
    tree = ast.parse(Path(old.__file__).read_text(encoding="utf-8"))
    teacher = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="public_name_guess")
    rules = ast.literal_eval(teacher.body[0].value)
    records = []
    for system in old.SYSTEMS:
        truths = Counter(v[0] for k,v in catalog.items() if k[0]==system)
        prior = min(truths,key=lambda label:(-truths[label],label))
        for (s,name),(target,_) in sorted(catalog.items()):
            if s != system:
                continue
            matches = [label for pattern,label in rules if re.search(pattern,name)]
            first = matches[0] if matches else prior
            records.append(dict(system=s,service=name,truth_L1=target,first_rule_L1=matches[0] if matches else "",
                                legacy_with_prior_L1=first,matches="|".join(matches),rule_count=len(matches),
                                first_correct=int(bool(matches) and matches[0]==target),
                                legacy_correct=int(first==target),contains_truth=int(target in matches)))
    write_table("TEACHER_QUALITY.csv",records)
    confusion=Counter((r["system"],r["truth_L1"],r["first_rule_L1"] or "unmatched") for r in records)
    write_table("TEACHER_CONFUSION.csv",[dict(system=s,truth_L1=y,predicted_L1=p,count=n) for (s,y,p),n in sorted(confusion.items())])
    retained=set(catalog)
    rows=[]
    for row in audit:
        s,n=row["system"],row["raw"]
        if (s,n) in retained:
            continue
        reason=row["reason"]
        if row["disposition"]=="alias":
            kind="alias_or_duplicate"
        elif row["disposition"]=="application-role-unconfirmed":
            kind="application_unlabeled"
        elif reason.startswith("Matches the other"):
            kind="other_unverified_membership"
        elif row["disposition"]=="non-application":
            kind="infrastructure_or_ambiguous"
        else:
            kind="other"
        rows.append(dict(system=s,raw=n,category=kind,mapped_canonical=row["canonical"],reason=reason,source_url=row["source_url"]))
    write_table("RAW_INVENTORY.csv",rows)
    for title, subset in [("all",records),("unique",[r for r in records if r["rule_count"]==1]),
                          ("multiple",[r for r in records if r["rule_count"]>1])]:
        print("teacher",title,len(subset),sum(r["first_correct"] for r in subset),
              sum(r["contains_truth"] for r in subset),sum(r["legacy_correct"] for r in subset),flush=True)
    print("inventory",len(rows),Counter(r["category"] for r in rows),flush=True)


def run():
    torch.set_num_threads(1)
    old.guard(ROOT)
    clean=ROOT/"gnn0-clean-dev"
    catalog={(r["system"],r["canonical"]):(r["L1"],r["L2"]) for r in old.rows(clean/"CLEAN_IDENTITIES.csv")}
    audit=old.rows(clean/"IDENTITY_AUDIT.csv")
    teacher_and_inventory(catalog,audit)
    audit_text=["# Kiểm toán cột GNN0","", "| Cột | STRICT | LENIENT | Lý do |","|---|---|---|---|"]
    for i,name in enumerate(FIELDS):
        if name in CHANNELS or name in {"metric_cpu_present","metric_memory_present"}:
            why="Neo đã tổng hợp. Không thể loại metric có hậu tố công nghệ sau khi tổng hợp."
        elif name.endswith(("MongoDB","MySQL")):
            why="Tiết lộ công nghệ trực tiếp."
        elif name=="operation_storage":
            why="Regex nhóm này khớp cả từ khóa Redis và Mongo."
        elif name in {"metric_db_present","metric_queue_present"}:
            why="Có thể suy ra từ hậu tố định danh công nghệ. Chỉ giữ cho phân tích LENIENT."
        else:
            why="Đặc trưng cấu trúc hoặc loại giao tiếp/thao tác khái quát. Không đưa chuỗi gốc vào mô hình."
        audit_text.append(f"| {name} | {'giữ' if i in STRICT else 'bỏ'} | {'giữ' if i in LENIENT else 'bỏ'} | {why} |")
    (OUT/"LEAKAGE_AUDIT.md").write_text("\n".join(audit_text)+"\n",encoding="utf-8")
    src=ROOT/"phase1-taxonomy"
    seal=old.manifest(src)
    cases=old.rows(old.verified(src,seal,"TIMING_METADATA.csv"))
    key=old.verified(src,seal,"scorer-key").read_bytes()
    decisions={(r["system"],r["raw"]):r["canonical"] for r in audit}
    spec={"seeds":SEEDS,"strict":[FIELDS[i] for i in STRICT],"lenient":[FIELDS[i] for i in LENIENT],
          "epochs":35,"depths":old.DEPTHS,"device":"cpu","implementation_sha256":old.digest(Path(__file__)),
          "reference_sha256":old.digest(Path(features.__file__)),"trainer_sha256":old.digest(Path(old.__file__)),
          "library_versions":{p:importlib.metadata.version(p) for p in ("torch","torch-geometric","scikit-learn","numpy","polars","pyarrow")},
          "p0_tolerance":.02,"training_scope":"P2 uses public dev service catalogue in cross-system validation; no sealed target access"}
    old.write_json(OUT/"LADDER_SPEC.json",spec)
    (OUT/"LADDER_SPEC.sha256").write_text(old.digest(OUT/"LADDER_SPEC.json")+"\n")
    nested=[(outer,(fit,),val) for outer in old.SYSTEMS for fit in old.SYSTEMS for val in old.SYSTEMS if len({outer,fit,val})==3]
    pooled=[(val,tuple(s for s in old.SYSTEMS if s!=val),val) for val in old.SYSTEMS]
    dev={}
    for outer,fit,val in nested:
        allowed=(*fit,val)
        for system in allowed:
            if system not in dev:
                dev[system]=features.build_features(src,seal,ROOT,system,allowed,cases,catalog,decisions,key)
                print("prepared dev",system,len(dev[system][0]),flush=True)
    data=[]
    for stage,idx,folds in (("P0",tuple(range(len(FIELDS))),nested),("P1-STRICT",STRICT,nested),
                            ("P1-LENIENT",LENIENT,nested),("P2-STRICT",STRICT,pooled)):
        for outer,fit,val in folds:
            old.guard(ROOT)
            tr=combined([dev[s] for s in fit],idx)
            va=combined([dev[val]],idx)
            assert val not in fit
            labels=old.labeled_ids(tr[3])
            y=[tr[3][i][1] for i in labels]
            parents={l2:l1 for l1,l2 in tr[3]}
            frequencies=Counter(y)
            classes=sorted(frequencies)
            probability=np.asarray([frequencies[c] for c in classes])/len(y)
            def record(method,depth,condition,seed,pred):
                rows=list(zip(va[0],va[3],pred))
                l1=old.scores([(n,t[0],parents[p]) for n,t,p in rows],seed,bootstrap=0)
                l2=old.scores([(n,t[1],p) for n,t,p in rows],seed,bootstrap=0)
                missing=[sorted({v[i] for v in va[3]}-{v[i] for v in tr[3]}) for i in (0,1)]
                data.append(dict(stage=stage,outer_or_dev_test=outer,fit="+".join(fit),validation=val,method=method,
                                 depth=depth,condition=condition,seed=seed,n_train=len(labels),n_val=len(rows),
                                 macro_f1_L1=l1["macro_f1"],macro_f1_L2=l2["macro_f1"],
                                 absent_L1=len(missing[0]),absent_L2=len(missing[1]),
                                 absent_labels_L1="|".join(missing[0]),absent_labels_L2="|".join(missing[1])))
            x=np.nan_to_num(tr[1][labels],nan=0)
            z=np.nan_to_num(va[1],nan=0)
            scaler=StandardScaler().fit(x)
            for seed in SEEDS:
                rf=RandomForestClassifier(n_estimators=48,max_depth=5,random_state=seed,n_jobs=1)
                rf.fit(scaler.transform(x),y)
                record("RF","","none",seed,rf.predict(scaler.transform(z)))
                record("majority","","none",seed,[classes[int(probability.argmax())]]*len(z))
                record("frequency_random","","none",seed,np.random.default_rng(seed).choice(classes,len(z),p=probability))
                if stage=="P0":
                    rf.fit(scaler.transform(x),[tr[3][i][0] for i in labels])
                    legacy_pred=rf.predict(scaler.transform(z))
                    data[-3]["legacy_rf_L1"]=old.scores(list(zip(va[0],[t[0] for t in va[3]],legacy_pred)),seed,bootstrap=0)["macro_f1"]
                for depth in old.DEPTHS:
                    for cond in ("graph","edge-free"):
                        pred=old.fit(tr,va,depth,seed,"flat",cond,OUT)
                        record("GATv2",depth,cond,seed,[p[1] for p in pred])
                    if stage=="P2-STRICT":
                        ts=combined([dev[s] for s in fit],idx,seed)
                        vs=(*va[:2],shuffled(va[2],seed+10000),va[3])
                        pred=old.fit(ts,vs,depth,seed,"flat","graph",OUT)
                        record("GATv2",depth,"shuffled",seed,[p[1] for p in pred])
            print(stage,"+".join(fit),"to",val,flush=True)
        for r in data:
            r.setdefault("legacy_rf_L1","")
        write_table("LADDER.csv",data)
        if stage=="P0":
            for seeds in (SEEDS[:3],SEEDS):
                measured=np.mean([r["macro_f1_L1"] for r in data if r["method"]=="GATv2" and r["condition"]=="graph" and r["depth"]==2 and r["seed"] in seeds])
                print("P0 L2-depth, L1",seeds,measured,flush=True)
                if abs(measured-.249)>.02:
                    raise RuntimeError("P0 reproduction gate failed")


if __name__=="__main__":
    run()
