"""Allocate frozen histories by atomic split-normalized group key."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

ROOT=Path(__file__).resolve().parents[1]
DATASET=ROOT/"results/gnn012-common-dkg-26-v1"
RUNS=DATASET/"runs"
SEED=20261204
TZ=timezone(timedelta(hours=7))
DATA_FREEZE=datetime(2026,12,4,8,tzinfo=TZ)
TEST_END=datetime(2026,12,4,16,tzinfo=TZ)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def key(group):
    return re.sub(r"-(?:train|validation)-","-",group,count=1)


def family(bundle):
    return re.sub(r"-v\d+$","",bundle)


def join_id(row):
    return row["split"],row["group_id"],row["target_entity_id"],float(row["prediction_time"])


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def all_rows():
    lab={join_id(r):r for r in read_csv(DATASET/"label-review.csv")}
    rows=[json.loads(line) for line in (DATASET/"entity-histories.jsonl").read_bytes().splitlines()]
    if len(lab)!=len(rows) or {r["split"] for r in rows}!={"train","validation"}:
        raise ValueError("Source cohort is inconsistent")
    return [(r,lab[join_id(r)]) for r in rows]


def counts(records):
    return {"rows":len(records),"keys":len({key(r["group_id"]) for r,_ in records}),
            "original_groups":len({r["group_id"] for r,_ in records}),
            "bundles":len({r["source_bundle"] for r,_ in records}),
            "families":len({family(r["source_bundle"]) for r,_ in records}),
            "classes":dict(sorted(Counter(r["target_entity_class"] for r,_ in records).items())),
            "labels":dict(sorted(Counter(a["proposed_label"] for _,a in records).items()))}


def select(groups, candidates, target, minimum, reserve, latest_bundles=()):
    """Choose atomic keys with soft coverage deficits and preference for whole Test bundles."""
    names=sorted(candidates)
    ix={name:i for i,name in enumerate(names)}
    costs=list(np.random.default_rng(SEED+target).uniform(0,1e-4,len(names)))
    lo=[0.]*len(names)
    hi=[1.]*len(names)
    integral=[1]*len(names)
    constraints=[]
    def variable(cost,upper=np.inf,integer=0):
        i=len(costs)
        costs.append(cost);lo.append(0.);hi.append(upper);integral.append(integer)
        return i
    def bound(coeff,lower=-np.inf,upper=np.inf):
        constraints.append((coeff,lower,upper))
    def soft_minimum(coeff,floor,cost):
        bound({**coeff,variable(cost):1},lower=floor)
    def soft_target(coeff,wanted,cost):
        bound({**coeff,variable(cost):1,variable(cost):-1},wanted,wanted)
    labels=sorted({r["target_entity_class"] for records in groups.values() for r,_ in records})
    by_key={k:Counter((r["target_entity_class"],a["proposed_label"]) for r,a in groups[k]) for k in names}
    totals=Counter((r["target_entity_class"],a["proposed_label"]) for rr in groups.values() for r,a in rr)
    soft_target({i:len(groups[k]) for k,i in ix.items()},target,6)
    for cls in labels:
        coeff={i:sum(by_key[k][cls,t] for t in ("normal","fault")) for k,i in ix.items()}
        available=sum(totals[cls,t] for t in ("normal","fault"))
        bound(coeff,upper=max(0,available-reserve))
        soft_minimum(coeff,minimum,120)
        soft_target(coeff,round(target*available/sum(totals.values())),.24)
        for label in ("normal","fault"):
            if totals[cls,label]>=3:
                soft_minimum({i:by_key[k][cls,label] for k,i in ix.items()},1,10)
    for bundle in latest_bundles:
        affected={k for k,rr in groups.items() if any(r["source_bundle"]==bundle for r,_ in rr)}
        if affected and affected<=set(ix):
            full=variable(-.05*sum(sum(r["source_bundle"]==bundle for r,_ in groups[k])
                                    for k in affected),upper=1,integer=1)
            for k in affected:
                bound({full:1,ix[k]:-1},upper=0)
    matrix=lil_matrix((len(constraints),len(costs)),dtype=float)
    for n,(coefs,_,_) in enumerate(constraints):
        for j,v in coefs.items():
            matrix[n,j]=v
    result=milp(np.array(costs),integrality=np.array(integral),bounds=Bounds(lo,hi),
                constraints=LinearConstraint(matrix.tocsr(),[a for _,a,_ in constraints],[b for _,_,b in constraints]),
                options={"time_limit":25,"mip_rel_gap":.015})
    if result.x is None:
        raise RuntimeError(f"Could not allocate keys: {result.message}")
    return {k for k,i in ix.items() if result.x[i]>.5},{"status":int(result.status),"message":result.message}


def main():
    now=datetime.now(TZ)
    if now>=DATA_FREEZE:
        raise RuntimeError("Split v2 can only be written during Stage A")
    out=RUNS/"split-v2"
    if out.exists():
        raise FileExistsError(out)
    records=all_rows()
    groups=defaultdict(list)
    bundles=set()
    for r,a in records:
        groups[key(r["group_id"])].append((r,a))
        bundles.add(r["source_bundle"])
    latest=defaultdict(lambda:(-1,""))
    for b in bundles:
        v=int(b.rsplit("-v",1)[1])
        latest[family(b)]=max(latest[family(b)],(v,b))
    latest_bundles={b for _,b in latest.values()}
    eligible={k for k,rr in groups.items() if all(r["source_bundle"] in latest_bundles for r,_ in rr)}
    test,test_info=select(groups,eligible,127,3,7,latest_bundles)
    other={k:rr for k,rr in groups.items() if k not in test}
    val,val_info=select(other,set(other),255,4,4)
    assignment={k:("test-carved" if k in test else "validation" if k in val else "train") for k in groups}
    parts={s:[(r,a) for r,a in records if assignment[key(r["group_id"])]==s]
           for s in ("train","validation","test-carved")}
    pairs=defaultdict(set)
    shared_bundle=defaultdict(set)
    for s,batch in parts.items():
        for r,_ in batch:
            pairs[(key(r["group_id"]),r["source_bundle"])].add(s)
            shared_bundle[r["source_bundle"]].add(s)
    crossed=[p for p,s in pairs.items() if len(s)>1]
    assert not crossed and sum(map(len,parts.values()))==1400
    stats={s:counts(b) for s,b in parts.items()}
    labels=sorted({r["target_entity_class"] for r,_ in records})
    partitions={s:Counter((r["target_entity_class"],a["proposed_label"]) for r,a in b) for s,b in parts.items()}
    all_support={c:len({r["source_bundle"] for r,_ in records if r["target_entity_class"]==c}) for c in labels}
    out.mkdir()
    for s,b in parts.items():
        with (out/f"{s}.jsonl").open("x",encoding="utf-8",newline="\n") as f:
            for r,a in b:
                f.write(json.dumps({"history":r,"proposal":a},separators=(",",":"))+"\n")
    with (out/"splits.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("key","original_group","source_bundle","target_entity_id","prediction_time","split_v2"))
        writer.writerows((key(r["group_id"]),r["group_id"],r["source_bundle"],r["target_entity_id"],
                          r["prediction_time"],assignment[key(r["group_id"])]) for r,_ in records)
    manifest={"status":"LOCKED","seed":SEED,"created_at":now.isoformat(),"scope":"development proxy",
              "test_policy":"Test-carved was previously inspected in audits. One quarantined inference only in Stage D.",
              "groups_with_prior_split_overlap":sum(len({r["split"] for r,_ in rr})>1 for rr in groups.values()),
              "split_counts":stats,"crossed_key_bundle_pairs":crossed,"crossed_keys":[],
              "test_bundles_shared_with_other_splits":sorted(b for b,s in shared_bundle.items() if "test-carved" in s and len(s)>1),
              "test_bundles":sorted(b for b,s in shared_bundle.items() if "test-carved" in s),
              "classes_with_two_bundles":[c for c,n in all_support.items() if n==2],
              "latest_bundle_per_family":{f:b for f,(_,b) in sorted(latest.items())},
              "support_by_class_and_label":{s:{c:{t:v[c,t] for t in ("normal","fault")} for c in labels}
                                            for s,v in partitions.items()},
              "below_test_3":[c for c in labels if stats["test-carved"]["classes"].get(c,0)<3],
              "below_validation_4":[c for c in labels if stats["validation"]["classes"].get(c,0)<4],
              "solver":{"test":test_info,"validation":val_info},
              "source_sha256":{n:sha(DATASET/n) for n in ("entity-histories.jsonl","label-review.csv","shared-dataset-manifest.json")},
              "files":{p.name:sha(p) for p in sorted(out.iterdir())}}
    (out/"split-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    text="# Split v2 · LOCKED\n\n[D] Development proxy. Test-carved đã được xem trong các kiểm toán trước. Split v2 là phiên bản kế thừa bất biến, đổi giao thức so với hướng dẫn mentor giữ split lịch sử và không mở Test. Split lịch sử và dữ liệu cha vẫn ở vị trí cũ.\n\n"
    text+="| Tập | Dòng | Key độc lập | Group gốc | Bundle | Họ | Lớp |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for s,v in stats.items():
        text+=f"| {s} | {v['rows']} | {v['keys']} | {v['original_groups']} | {v['bundles']} | {v['families']} | {len(v['classes'])} |\n"
    text+=f"\n[D] {manifest['groups_with_prior_split_overlap']} key cũ chồng lặp Train/Validation. Sau chia: 0 key và 0 cặp key–bundle chéo tập.\n\n"
    for k in ("below_test_3","below_validation_4","test_bundles_shared_with_other_splits"):
        text+=f"- {k}: {', '.join(manifest[k]) or 'không có'}\n"
    text+="\nHọ = tên bỏ hậu tố phiên bản. Chỉ chọn Test từ key hoàn toàn nằm trong các bundle mới nhất. Ưu tiên phủ lớp và kích thước tập; dùng bundle nguyên khối khi không phá các mục tiêu trên. Xem [manifest](split-manifest.json) cho phân tầng, SHA-256 và trạng thái solver.\n"
    (out/"REPORT.md").write_text(text,encoding="utf-8")
    print({s: {k:v for k,v in d.items() if k not in ("classes","labels")} for s,d in stats.items()})


if __name__=="__main__":
    main()
