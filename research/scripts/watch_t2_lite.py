"""T2 deadline/resource guard and guarded noon decision for the 15:30 schedule."""

import hashlib
import json
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, time as at, timedelta, timezone
from pathlib import Path

import psutil
import run_phase4x_timed_gates as scheduler

ROOT=scheduler.ROOT
OUT=scheduler.OUT
TOOLS=ROOT/"results/logrca-t2-tools"
DATA=ROOT/"results/logrca-t2-primary"
VN=timezone(timedelta(hours=7))
NODE="logrca-t2-control-plane"
IMAGE="sha256:a61cbd76a882645de7f91423329fe43a67eed60d7da24f9e5331414bb3618b20"
TAG="logrca-t2-fixture:py312"
LEDGER=OUT/"T2_PRIMARY_LEDGER.jsonl"


def now():
    return datetime.now(VN)


def call(*args):
    return subprocess.run(args,cwd=ROOT,capture_output=True,text=True,timeout=45,check=False)


def note(event,**details):
    with (OUT/"T2_WATCHDOG.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps({"event":event,"time":now().isoformat(),**details})+"\n")


def cleanup():
    for p in psutil.process_iter(["cmdline"]):
        try:
            args=p.info["cmdline"] or []
            if any(Path(a).name in {"collect_t2_lite_single_node.py","collect_t2_lite_session_reset.py"} for a in args):
                p.terminate()
        except (psutil.AccessDenied,psutil.NoSuchProcess):
            pass
    r=call("docker","inspect",NODE)
    saved=set((TOOLS/"volumes-before.txt").read_text(encoding="utf-8-sig").splitlines())
    volumes=set()
    if r.returncode==0:
        node=json.loads(r.stdout)[0]
        if node["Config"]["Labels"].get("io.x-k8s.kind.cluster")!="logrca-t2":
            raise RuntimeError("Cleanup node ownership failed")
        volumes={m["Name"] for m in node["Mounts"] if m["Type"]=="volume" and m["Name"] not in saved}
    r=call(str(TOOLS/"kind.exe"),"delete","cluster","--name","logrca-t2","--kubeconfig",str(TOOLS/"kubeconfig"))
    if r.returncode:
        raise RuntimeError(f"Scoped kind cleanup failed: {r.stderr}")
    for v in sorted(volumes):
        call("docker","volume","rm",v)
    call("docker","image","rm",TAG)
    before=set((TOOLS/"images-before.txt").read_text(encoding="utf-8-sig").splitlines())
    if IMAGE not in before:
        call("docker","image","rm",IMAGE)
    note("cleanup",node_absent=call("docker","inspect",NODE).returncode!=0,
         session_image_absent=call("docker","image","inspect",IMAGE).returncode!=0,
         tracked_volumes=[{"name":v,"absent":call("docker","volume","inspect",v).returncode!=0} for v in sorted(volumes)])


def check_ledger():
    policy=json.loads((ROOT/"runs/rebuild/preregistered-v3.json").read_text())
    allowed={f:s for s,k in (("dev","development"),("sealed","sealed")) for f in policy["family_partition"][k]}
    records={}
    for line in LEDGER.read_text().splitlines() if LEDGER.exists() else []:
        r=json.loads(line)
        k=r["incident_id"]
        p=DATA/r["split"]/(k+".sha256")
        if k in records or r["split"]!=allowed[r["family"]] or not r["eligible"]:
            raise ValueError("Invalid ledger identity or partition")
        if not p.exists() or p.read_text().split()[0]!=r["sha256"]:
            raise ValueError("Bundle checksum sidecar missing or inconsistent")
        if not (DATA/r["split"]/(k+".json")).is_file():
            raise ValueError("Bundle payload missing")
        records[k]=r
    return list(records.values())


def main():
    first_gate=at(10,15)
    noon=at(12)
    tick=-1
    status=OUT/"T2_ACQUISITION_COMPLETE.json"
    failure=OUT/"T2_CANCELLED.json"
    while now().date().isoformat()=="2026-12-05" and now().time()<noon and not failure.exists():
        if status.exists():
            break
        ram,disk=psutil.virtual_memory().available,shutil.disk_usage(ROOT).free
        if time.monotonic()-tick>=600 or tick<0:
            note("resources",ram=ram,disk=disk)
            tick=time.monotonic()
        if ram<3_000_000_000 or disk<6_000_000_000:
            failure.write_text(json.dumps({"decision":"NO-GO","reason":"resource floor","at":now().isoformat(),
                                          "ram":ram,"disk":disk})+"\n")
            cleanup()
            return
        if now().time()>=first_gate:
            if not check_ledger():
                failure.write_text(json.dumps({"decision":"NO-GO","reason":"no hashed primary incident by 10:15"})+"\n")
                cleanup()
                return
        time.sleep(10)
    if failure.exists():
        return
    scheduler.STOP=OUT/"STOP_T2_NOON_SCHEDULE"
    scheduler.LOG=OUT/"scheduler-t2-window.jsonl"
    if not scheduler.due(noon):
        return
    data=check_ledger()
    if len(data)<100 or not status.exists():
        failure.write_text(json.dumps({"decision":"NO-GO","reason":"noon completeness floor","verified_eligible":len(data)})+"\n")
        cleanup()
        return
    proof={"gate":"PASS","time":now().isoformat(),"verified_eligible":len(data),
           "by_family":dict(Counter(r["family"] for r in data)),
           "by_partition":dict(Counter(r["split"] for r in data)),
           "ledger_sha256":hashlib.sha256(LEDGER.read_bytes()).hexdigest()}
    (OUT/"T2_PASSED_1200.json").write_bytes((json.dumps(proof,indent=2)+"\n").encode())
    note("noon_pass",**proof)
    if not scheduler.due(at(15,30)):
        return
    if scheduler.execute("freeze_phase4x_holdouts.py","freeze","--t2-window"):
        if scheduler.execute("freeze_phase4x_holdouts.py","open","--t2-window"):
            if (OUT/"T2_models/metrics.json").exists():
                scheduler.execute("train_t2_lite_root.py","--evaluate-once")
    scheduler.execute("summarize_phase4x.py","--log")


if __name__=="__main__":
    main()
