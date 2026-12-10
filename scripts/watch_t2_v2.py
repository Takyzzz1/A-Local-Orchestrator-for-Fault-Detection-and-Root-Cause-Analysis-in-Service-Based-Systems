"""Own the temporary T2-V2 cluster, deadline gates, and deferred T3 trigger."""

import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from datetime import time as at
from pathlib import Path

import psutil
import run_phase4x_timed_gates as scheduler

ROOT=scheduler.ROOT
OUT=scheduler.OUT
TOOLS=ROOT/"results/logrca-t2-v2-tools"
DATA=ROOT/"results/logrca-t2-v2"
CLUSTER="logrca-t2-v2"
NODE=f"{CLUSTER}-control-plane"
IMAGE="sha256:a61cbd76a882645de7f91423329fe43a67eed60d7da24f9e5331414bb3618b20"
TAG="logrca-t2-v2-fixture:py312"
LEDGER=OUT/"T2_V2_LEDGER.jsonl"
DONE=OUT/"T2_V2_ACQUISITION.json"
READY=OUT/"T2_V2_READY.json"
CANCELLED=OUT/"T2_V2_CANCELLED.json"
STOP=OUT/"STOP_T2_V2"
LOG=OUT/"T2_V2_WATCH.jsonl"


def event(name,**details):
    with LOG.open("a",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps({"time":scheduler.now().isoformat(),"event":name,**details})+"\n")


def run(*args,timeout=80):
    return subprocess.run(args,cwd=ROOT,capture_output=True,text=True,timeout=timeout,check=False)


def save(p,obj):
    p.write_bytes((json.dumps(obj,indent=2)+"\n").encode())


def ledger(path,data,v4=True):
    rows=[]
    seen=set()
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        try:
            row=json.loads(line)
        except ValueError:
            continue
        key=row["id" if v4 else "incident_id"]
        f=data/row["split"]/(key+".sha256")
        if key in seen or not f.exists() or f.read_text().split()[0]!=row["sha256"]:
            raise ValueError("Missing or duplicate ledger identity")
        if not f.with_suffix(".json").exists():
            raise ValueError("Ledger payload missing")
        if v4 and (not row["root_verified"] or row["impact_nodes"]!=4):
            continue
        rows.append(row)
        seen.add(key)
    return rows


def cleanup():
    for p in psutil.process_iter(["cmdline"]):
        try:
            if any(Path(a).name=="collect_t2_v2.py" for a in p.info["cmdline"] or []):
                p.terminate()
        except (psutil.AccessDenied,psutil.NoSuchProcess):
            pass
    old=set((TOOLS/"volumes-before.txt").read_text(encoding="utf-8-sig").splitlines())
    r=run("docker","inspect",NODE)
    volumes=set()
    if r.returncode==0:
        n=json.loads(r.stdout)[0]
        if n["Config"]["Labels"].get("io.x-k8s.kind.cluster")!=CLUSTER:
            raise ValueError("Cannot prove cluster ownership")
        volumes={x["Name"] for x in n["Mounts"] if x["Type"]=="volume" and x["Name"] not in old}
    r=run(str(ROOT/"results/logrca-t2-tools/kind.exe"),"delete","cluster","--name",CLUSTER,
          "--kubeconfig",str(TOOLS/"kubeconfig"))
    if r.returncode!=0:
        raise RuntimeError(r.stderr)
    for volume in volumes:
        run("docker","volume","rm",volume)
    run("docker","image","rm",TAG)
    old_images=set((TOOLS/"images-before.txt").read_text(encoding="utf-8-sig").splitlines())
    if IMAGE not in old_images:
        run("docker","image","rm",IMAGE)
    result={"cluster_absent":run("docker","inspect",NODE).returncode!=0,
            "tag_absent":run("docker","image","inspect",TAG).returncode!=0,
            "volumes":{v:run("docker","volume","inspect",v).returncode!=0 for v in sorted(volumes)}}
    save(OUT/"T2_V2_CLEANUP.json",result)
    event("cleanup",**result)


def checkpoint(rows):
    data={"at":scheduler.now().isoformat(),"eligible":len(rows),
          "by_family":dict(Counter(r["family"] for r in rows)),
          "by_split":dict(Counter(r["split"] for r in rows)),
          "with_root":sum(r["root_verified"] for r in rows),
          "with_four_impact_nodes":sum(r["impact_nodes"]==4 for r in rows),
          "with_action_outcomes":0,"ram":psutil.virtual_memory().available,"disk":shutil.disk_usage(ROOT).free}
    status=OUT/"T2_V2_CHECKPOINT.json"
    save(status,data)
    with (OUT/"T2_V2_PROGRESS.md").open("a",encoding="utf-8",newline="\n") as f:
        f.write(f"\n- {data['at']} ? {len(rows)} incidents, {data['with_root']} roots, "
                f"{data['with_four_impact_nodes']} with four measured impact nodes, 0 action outcomes. "
                f"RAM {data['ram']/1e9:.2f} GB, disk {data['disk']/1e9:.2f} GB.\n")
    also=[p.relative_to(ROOT).as_posix() for p in (status,LEDGER,OUT/"T2_V2_PROGRESS.md") if p.exists()]
    run("git","add","--",*also)
    r=run("git","commit","--only","--quiet","-m","Checkpoint T2-V2 collection provenance","--",*also)
    event("checkpoint",count=len(rows),commit_exit=r.returncode)


def main():
    event("started",pid=os.getpid())
    initial=time.monotonic()
    check=initial
    while scheduler.now().date().isoformat()=="2026-12-05" and not STOP.exists():
        t=scheduler.now()
        ram,disk=psutil.virtual_memory().available,shutil.disk_usage(ROOT).free
        if ram<3_000_000_000 or disk<6_000_000_000:
            save(CANCELLED,{"reason":"resource floor","ram":ram,"disk":disk,"at":t.isoformat()})
            cleanup()
            return
        rows=ledger(LEDGER,DATA)
        # Inherit the original noon floor, while v4 collection may continue to 12:30.
        if t.time()>=at(12) and len(rows)<100:
            save(CANCELLED,{"reason":"noon floor","count":len(rows),"at":t.isoformat()})
            cleanup()
            return
        if DONE.exists() or t.time()>=at(12,30):
            cleanup()
            rows=ledger(LEDGER,DATA)
            if len(rows)<200 or len({r["family"] for r in rows})<6:
                save(CANCELLED,{"reason":"v4 completion gate","count":len(rows),"at":t.isoformat()})
                checkpoint(rows)
                return
            save(READY,{"at":t.isoformat(),"eligible":len(rows),
                        "families":dict(Counter(r["family"] for r in rows)),
                        "by_split":dict(Counter(r["split"] for r in rows)),
                        "ledger_sha256":hashlib.sha256(LEDGER.read_bytes()).hexdigest()})
            checkpoint(rows)
            break
        if time.monotonic()-check>=1200:
            checkpoint(rows)
            check=time.monotonic()
        time.sleep(10)
    if STOP.exists() or not READY.exists():
        return
    scheduler.STOP=STOP
    scheduler.LOG=OUT/"scheduler-t2-v2-window.jsonl"
    if not scheduler.due(at(12)):
        return
    old=OUT/"T2_PRIMARY_LEDGER.jsonl"
    prior=ledger(old,ROOT/"results/logrca-t2-primary",False)
    if len(prior)<100:
        event("v3_proof_failed",count=len(prior))
        return
    proof={"gate":"PASS","time":scheduler.now().isoformat(),"verified_eligible":len(prior),
           "ledger_sha256":hashlib.sha256(old.read_bytes()).hexdigest(),
           "v4_evidence_sha256":hashlib.sha256(READY.read_bytes()).hexdigest()}
    save(OUT/"T2_PASSED_1200.json",proof)
    event("t3_deferred",scheduled="15:30+07:00")
    if not scheduler.due(at(15,30)):
        return
    if scheduler.execute("freeze_phase4x_holdouts.py","freeze","--t2-window"):
        if scheduler.execute("freeze_phase4x_holdouts.py","open","--t2-window"):
            scheduler.execute("train_t2_lite_root.py","--evaluate-once")
            if (OUT/"T2_V2_MODELS/metrics.json").exists():
                scheduler.execute("train_t2_v2.py","--evaluate-once")
    scheduler.execute("summarize_phase4x.py","--log")

if __name__=="__main__":
    main()
