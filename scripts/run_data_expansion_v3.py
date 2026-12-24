"""Collect and validate novel sandbox bundles without opening any inherited Test."""
import csv
import importlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from build_split_v2 import read_csv
from check_split_v2_collection_gate import probe
from split_v2_sprint_common import DATASET, ROOT, RUNS, SPLIT, TZ, counts, finish, key, read, sha, status, write

OUT=RUNS/"data-expansion-v3"
DEADLINE=datetime(2026,12,4,14,tzinfo=TZ)
SEED=20261205
RECIPES=(
    ("tls-dynamic-history","tls",("--runtime-metrics",)),
    ("route-dynamic-history","route",("--runtime-metrics",)),
    ("cronjob-dynamic-history","job",("--runtime-metrics","--cron")),
    ("job-dynamic-history","job",("--runtime-metrics",)),
    ("deployment-entity-history-sandbox","propagation",("--entity-history",)),
    ("pod-entity-history-sandbox","propagation",("--entity-history","--pod-readiness")),
    ("storage-dynamic-history","storage",("--entity-history",)),
    ("mount-dynamic-history","storage",("--entity-history","--mount-path")),
    ("joint-topology-telemetry","joint_topology",("--telemetry",)),
    ("joint-hpa-namespace-telemetry","joint_topology",
     ("--telemetry",)+tuple(x for s,n in (("train",3),("validation",2)) for k in ("hpa","namespace")
                            for _ in range(n) for x in ("--case",f"{k}:{s}"))),
    ("access-dynamic-history","access",("--entity-history",)),
    ("config-dynamic-history","config",("--entity-history",)),
    ("controller-dynamic-history","controller",("--entity-history",)),
)


def stop_reason():
    if datetime.now(TZ)>=DEADLINE:
        return "deadline"
    if shutil.disk_usage(ROOT).free<10_000_000_000:
        return "disk_below_10_GB"
    return None


def collector(script,name,seed,flags):
    module=importlib.import_module("collect_gnn12_"+script+("_sandbox" if script=="joint_topology" else "_outcomes_sandbox")
                                  if script!="propagation" else "collect_gnn12_propagation_sandbox")
    rng=random.Random(seed)
    if hasattr(module,"uuid4"):
        module.uuid4=lambda:uuid.UUID(int=rng.getrandbits(128),version=4)
    sys.argv=[module.__file__,"--execute","--output",name,*flags]
    module.main()


def next_version(family):
    prefix=f"gnn12-{family}-v"
    dirs=[*list((ROOT/"results").glob(prefix+"*")),*list((ROOT/"results/_archive_superseded").glob(prefix+"*"))]
    n=max((int(p.name.removeprefix(prefix)) for p in dirs if p.name.removeprefix(prefix).isdigit()),default=0)
    return f"{prefix}{n+1}"


def collect(spec,id,partition):
    family,script,flags=spec
    name=next_version(family)
    bundle=ROOT/"results"/name
    start=time.monotonic()
    seed=SEED*100000+id
    log_path=OUT/"logs"/f"{name}.log"
    with log_path.open("x",encoding="utf-8") as log:
        try:
            run=subprocess.run([sys.executable,__file__,"--collector",script,str(bundle),str(seed),*flags],
                               stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,
                               timeout=min(600,max(1,(DEADLINE-datetime.now(TZ)).total_seconds())))
            code=run.returncode
        except subprocess.TimeoutExpired:
            code=124
    meta={"name":name,"family":family,"split":partition,"seed":seed,
          "minutes":round((time.monotonic()-start)/60,3),"collector_code":code}
    if code or not (bundle/"manifest.json").is_file():
        return meta,None,"collector failed or incomplete"
    manifest=read(bundle/"manifest.json")
    expected=manifest["files"]
    if manifest.get("errors") or not expected or any(sha(bundle/n)!=h for n,h in expected.items()):
        return meta,None,"bundle failed completeness or checksum gate"
    meta.update(groups=len(expected),source_manifest_sha256=sha(bundle/"manifest.json"),
                minutes_per_group=meta["minutes"]/len(expected))
    return meta,bundle,None


def materialize(bundle):
    from build_gnn1_joint_telemetry_history import main
    # The existing builder separates source traces and weak-label proposal generation.
    tmp=OUT/"built"/bundle.name
    old=sys.argv
    sys.argv=["build","--bundle",str(bundle),"--output",str(tmp),"--runtime-features"]
    try:
        main()
    finally:
        sys.argv=old
    rows=[json.loads(s) for s in (tmp/"entity-histories.jsonl").read_bytes().splitlines()]
    labels={(a["group_id"],a["target_entity_id"],float(a["prediction_time"])):a for a in read_csv(tmp/"label-review.csv")}
    return [(r,labels[r["group_id"],r["target_entity_id"],float(r["prediction_time"])]) for r in rows]


def checkpoint(seq,accepted,failures,totals):
    out=OUT/"checkpoints"/f"ckpt-{seq:02d}-{datetime.now(TZ):%Y%m%d-%H%M%S}"
    out.mkdir()
    write(out/"manifest.json",{"time":datetime.now(TZ).isoformat(),"bundles":accepted,
                              "failures":failures,"new_rows_by_split":dict(totals)})
    (out/"manifest.sha256").write_text(sha(out/"manifest.json")+"\n",encoding="ascii")


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    initial=read(RUNS/"data-expansion-docker-recheck-v1/report.json")
    gate=probe("kubectl","--context","kind-kind","--request-timeout=5s","get","--raw=/readyz")
    nodes=probe("kubectl","--context","kind-kind","--request-timeout=5s","get","nodes","-o","name")
    start=datetime.now(TZ)
    OUT.mkdir()
    for name in ("logs","built","checkpoints"):
        (OUT/name).mkdir()
    write(OUT/"launch.json",{"time":start.isoformat(),"seed":SEED,"deadline":DEADLINE.isoformat(),
          "previous_gate":initial,"sandbox":gate,"nodes":nodes,"free_bytes":shutil.disk_usage(ROOT).free})
    status(f"A2-v3 START · kind-kind readiness={gate['code']}; collect fresh source bundles.")
    accepted,failures=[],[]
    data={s:[] for s in ("train","validation","test-fresh")}
    assignment=("train",)*8+("validation",)*2+("test-fresh",)
    failures_by_family=Counter()
    keys=set()
    reason=stop_reason()
    if not reason and (gate["code"] or nodes["output"]!="node/kind-control-plane"):
        reason="dedicated_kind-kind_gate_failed"
    pos=0
    last=time.monotonic()
    checkpoint_id=0
    with ThreadPoolExecutor(max_workers=2) as pool:
        while not reason and sum(map(len,data.values()))<3600:
            round_index=pos//len(RECIPES)
            launch=[]
            for i in range(2):
                ix=pos%len(RECIPES)
                spec=RECIPES[ix]
                # Stratum rotation keeps families in each fresh partition over full rounds.
                split=assignment[(pos//len(RECIPES)+ix)%len(assignment)]
                pos+=1
                if failures_by_family[spec[0]]<2:
                    launch.append(pool.submit(collect,spec,pos,split))
            for job in launch:
                meta,path,error=job.result()
                if not error:
                    try:
                        rows=materialize(path)
                        group_keys={key(r["group_id"]) for r,_ in rows}
                        identities={(r["group_id"],r["target_entity_id"],r["prediction_time"]) for r,_ in rows}
                        if not rows or keys&group_keys or len(identities)!=len(rows):
                            raise ValueError("Duplicate group/identity or empty bundle")
                        keys.update(group_keys)
                        meta["rows"]=len(rows)
                        built=OUT/"built"/meta["name"]
                        meta["derived_sha256"]={k:sha(built/k) for k in ("entity-histories.jsonl","label-review.csv","report.json")}
                        data[meta["split"]].extend(rows)
                        accepted.append(meta)
                    except (Exception,SystemExit) as e:
                        error=f"materialization failed: {e}"
                if error:
                    failures.append({**meta,"error":error})
                    failures_by_family[meta["family"]]+=1
                print(meta,error or "validated",flush=True)
                with (OUT/"events.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps({**meta,"error":error})+"\n")
            reason=stop_reason()
            if all(failures_by_family[r[0]]>=2 for r in RECIPES):
                reason=reason or "all_collectors_failed_twice"
            if time.monotonic()-last>=7200:
                checkpoint_id+=1
                checkpoint(checkpoint_id,accepted,failures,{s:len(r) for s,r in data.items()})
                last=time.monotonic()
    checkpoint(checkpoint_id+1,accepted,failures,{s:len(r) for s,r in data.items()})
    stats={s:counts(r) for s,r in data.items()}
    assert len({m["name"] for m in accepted})==len(accepted)
    for split,rows in data.items():
        with (OUT/f"{split}.jsonl").open("x",encoding="utf-8") as f:
            for r,a in rows:
                f.write(json.dumps({"history":r,"proposal":a},separators=(",",":"))+"\n")
    with (OUT/"splits.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["key","bundle","split_v3"])
        w.writerows(sorted({(key(r["group_id"]),r["source_bundle"],s) for s,rr in data.items() for r,_ in rr}))
    total=sum(len(rr) for rr in data.values())
    outcome=reason or "target_reached"
    report={"status":"DATA FREEZE","scope":"development proxy","time":datetime.now(TZ).isoformat(),
            "test_fresh":"LOCKED","parent_split_sha256":sha(SPLIT/"split-manifest.json"),
            "new_rows":total,"inherited_rows_inventory_only":1400,"total_rows_inventory":1400+total,
            "inherited_carved_used_for_training_or_evaluation":False,"reason":outcome,"new_splits":stats,
            "bundles":accepted,"excluded_bundles":failures,
            "files":{f"{s}.jsonl":sha(OUT/f"{s}.jsonl") for s in data}}
    write(OUT/"report.json",report)
    (OUT/"REPORT.md").write_text(f"# A2 v3 · DATA FREEZE\n\n[D] Đóng băng do {outcome}. Thu {total} dòng mới; tổng kho {1400+total} dòng. Không đọc Test-carved. Test-fresh khóa, chia theo bundle nguyên khối. Xem [report.json](report.json) cho phút/group, lớp và bundle bị loại.\n",encoding="utf-8")
    finish(OUT)
    status(f"A2-v3 FREEZE · {total} dòng mới, {len(accepted)} bundle, lý do {outcome}; Test-fresh khóa.")


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--collector":
        collector(sys.argv[2],sys.argv[3],int(sys.argv[4]),sys.argv[5:])
    else:
        main()
