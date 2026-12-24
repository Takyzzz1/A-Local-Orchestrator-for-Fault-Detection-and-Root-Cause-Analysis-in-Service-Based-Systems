"""Resume the locked V4 acquisition with a new, owned single-node cluster."""

import json
import os
import random
import shutil
import subprocess
import time
from collections import Counter
from datetime import time as at
from pathlib import Path

import psutil
import collect_t2_v2 as collector

ROOT, OUT, DATA, REBUILD = collector.ROOT, collector.OUT, collector.DATA, collector.REBUILD
TOOLS = ROOT / "results/logrca-t2-v2-resume-tools"
KIND = ROOT / "results/logrca-t2-tools/kind.exe"
CLUSTER = "logrca-t2-v2"
NODE = CLUSTER + "-control-plane"
IMAGE = "python@" + collector.PYTHON_IMAGE
TAG = collector.IMAGE
LEDGER = OUT / "T2_V2_LEDGER.jsonl"
LOG = OUT / "T2_V2_RESUME.jsonl"
PROGRESS = OUT / "T2_V2_RESUME_PROGRESS.md"
MANIFEST = OUT / "T2_V2_RESUME_CLUSTER_MANIFEST.json"
STOP = OUT / "STOP_T2_V2_RESUME"
CHECKPOINT_SECONDS = 20 * 60
RESOURCE_SECONDS = 5 * 60


class StopCollection(Exception):
    pass


def event(name, **fields):
    with LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"at": collector.now().isoformat(), "event": name, **fields}) + "\n")


def execute(*args, check=True, timeout=90):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                          timeout=timeout, check=check)


def raw_resources():
    return psutil.virtual_memory().available, shutil.disk_usage(ROOT).free


def guard():
    wait_start = None
    while True:
        now = collector.now()
        ram, disk = raw_resources()
        if STOP.exists() or now.date().isoformat() != "2026-12-05" or now.time() >= at(12,30):
            raise StopCollection("Stop signal or 12:30 collection cutoff")
        if ram < 3_000_000_000 or disk < 6_000_000_000:
            raise StopCollection(f"Hard resource floor: RAM={ram}, disk={disk}")
        if ram >= 3_500_000_000:
            if wait_start is not None:
                event("resumed_memory_recovered", ram=ram, disk=disk)
            return ram, disk
        if wait_start is None:
            wait_start = time.monotonic()
            event("paused_low_memory", ram=ram, disk=disk)
        if time.monotonic() - wait_start >= 600:
            raise StopCollection("RAM did not recover to 3.5 GB within ten minutes")
        time.sleep(10)


def ledger():
    records = {}
    for line in LEDGER.read_text().splitlines():
        r = json.loads(line)
        key = r["id"]
        dst = DATA / r["split"] / (key + ".json")
        sidecar = dst.with_suffix(".sha256")
        if (key in records or not dst.is_file() or not sidecar.is_file()
                or sidecar.read_text().split()[0] != r["sha256"]):
            raise ValueError(f"Invalid or duplicate ledger identity: {key}")
        if r["split"] == "dev" and collector.sha(dst.read_bytes()) != r["sha256"]:
            raise ValueError(f"Development checksum mismatch: {key}")
        if not r["root_verified"] or r["impact_nodes"] != 4:
            raise ValueError(f"Ledger eligibility mismatch: {key}")
        records[key] = r
    return records


def checkpoint(initial):
    records = ledger()
    ram, disk = raw_resources()
    counts = Counter(r["family"] for r in records.values())
    by_split = Counter(r["split"] for r in records.values())
    with PROGRESS.open("a", encoding="utf-8", newline="\n") as f:
        f.write(f"\n- {collector.now().isoformat()} ? {len(records)-initial} additional; {len(records)} total; "
                f"{len(records)} verified roots; {4*len(records)} downstream observations labeled; "
                f"0 action outcome labels; RAM {ram/1e9:.2f} GB, disk {disk/1e9:.2f} GB. "
                f"Families {dict(counts)}. Splits {dict(by_split)}.\n")
    paths = [LEDGER, PROGRESS]
    execute("git", "add", "--", *(str(p) for p in paths))
    execute("git", "add", "-f", "--", str(DATA/"dev"), str(DATA/"sealed"/"*.sha256"))
    result = execute("git","commit","--quiet","-m","Checkpoint V4 resumed collection provenance",
                     "--",*(str(p) for p in paths),str(DATA/"dev"),str(DATA/"sealed"/"*.sha256"),check=False)
    event("checkpoint", total=len(records), git_exit=result.returncode, error=result.stderr.strip())


def cleanup(volumes_before, images_before):
    node = execute("docker","inspect",NODE,check=False)
    volumes = set()
    if node.returncode==0:
        info=json.loads(node.stdout)[0]
        if info["Config"]["Labels"].get("io.x-k8s.kind.cluster")!=CLUSTER:
            raise ValueError("Cannot prove node ownership")
        volumes={v["Name"] for v in info["Mounts"] if v["Type"]=="volume"}-volumes_before
    execute(str(KIND),"delete","cluster","--name",CLUSTER,"--kubeconfig",str(TOOLS/"kubeconfig"))
    for v in sorted(volumes):
        execute("docker","volume","rm",v,check=False)
    execute("docker","image","rm",TAG,check=False)
    if collector.PYTHON_IMAGE not in images_before:
        execute("docker","image","rm",collector.PYTHON_IMAGE,check=False)
    proof={"cluster_absent":execute("docker","inspect",NODE,check=False).returncode!=0,
           "fixture_tag_absent":execute("docker","image","inspect",TAG,check=False).returncode!=0,
           "new_volumes_absent":all(execute("docker","volume","inspect",v,check=False).returncode!=0 for v in volumes)}
    collector.write_json(OUT/"T2_V2_RESUME_CLEANUP.json",proof)
    if not all(proof.values()):
        raise RuntimeError("V4 resume cleanup incomplete")


def main():
    policy_path=REBUILD/"preregistered-v4.json"
    original=policy_path.read_bytes()
    policy_hash=collector.sha(original)
    if policy_hash!=(REBUILD/"PREREGISTERED_V4_SHA256.txt").read_text().split()[0]:
        raise ValueError("Locked V4 preregistration mismatch")
    policy=json.loads(original)
    start=ledger()
    partial=json.loads((OUT/"T2_V2_PARTIAL_SUMMARY.json").read_text())
    if len(start)!=62 or collector.sha(LEDGER.read_bytes())!=partial["ledger_sha256"]:
        raise ValueError("Expected exact audited 62-incident starting ledger")
    initial=len(start)
    family_splits={family:key for key,slot in (("dev","development"),("sealed","sealed"))
                   for family in policy["family_split"][slot]}
    if any(family_splits[r["family"]]!=r["split"] for r in start.values()):
        raise ValueError("Original split crossed")
    event("waiting_to_start", pid=os.getpid(),initial=initial)
    while collector.now().time()<at(10,50):
        if STOP.exists():
            return
        time.sleep(10)
    try:
        guard()
    except StopCollection as exc:
        ram, disk = raw_resources()
        collector.write_json(OUT/"T2_V2_RESUME_SUMMARY.json", {"completed_at":collector.now().isoformat(),
            "status":str(exc),"additional":0,"total":initial,"ram":ram,"disk":disk,
            "v4_training":"NOT RUN; locked V4 has at most three dev families"})
        event("preflight_stopped", reason=str(exc), ram=ram, disk=disk)
        return
    execute("docker","info","--format","{{.ServerVersion}}")
    if execute("docker","inspect",NODE,check=False).returncode==0:
        raise ValueError("Named cluster already exists")
    if execute("docker","image","inspect",TAG,check=False).returncode==0:
        raise ValueError("Fixture tag already exists")
    TOOLS.mkdir(exist_ok=True)
    volumes=set(execute("docker","volume","ls","-q").stdout.splitlines())
    images=set(execute("docker","image","ls","-q","--no-trunc").stdout.splitlines())
    collector.TOOLS=TOOLS
    collector.CONTEXT=f"kind-{CLUSTER}"
    reason="completed"
    last_resource=last_commit=last_hour=time.monotonic()
    try:
        execute("docker","image","inspect",collector.NODE_IMAGE)
        execute(str(KIND),"create","cluster","--name",CLUSTER,"--image",collector.NODE_IMAGE,
                "--kubeconfig",str(TOOLS/"kubeconfig"),"--wait","160s",timeout=200)
        guard()
        execute("docker","pull",IMAGE)
        execute("docker","image","tag",IMAGE,TAG)
        execute(str(KIND),"load","docker-image",TAG,"--name",CLUSTER)
        manifest=collector.cluster_manifest()
        manifest.update({"resume_collector_sha256":collector.sha(Path(__file__).read_bytes()),
                         "predecessor_manifest_sha256":collector.sha((OUT/"T2_V2_CLUSTER_MANIFEST.json").read_bytes()),
                         "locked_preregistration_sha256":policy_hash,"retained_incidents":initial})
        collector.write_json(MANIFEST,manifest)
        manifest_hash=collector.sha(MANIFEST.read_bytes())
        MANIFEST.with_suffix(".sha256").write_bytes(f"{manifest_hash}  {MANIFEST.name}\n".encode())
        event("cluster_ready", manifest_sha256=manifest_hash)
        existing=Counter(r["family"] for r in start.values())
        families=policy["design"]["families"]
        for f in sorted(families,key=lambda family:existing[family]):
            remaining=policy["design"]["episodes_per_family"]
            order=collector.BACKENDS*(remaining//len(collector.BACKENDS))
            random.Random(f"1305:{f}").shuffle(order)
            planned=[(i,t) for i,t in enumerate(order) if f"t2v2-{f}-{i:03}" not in start]
            if not planned:
                continue
            ns=f"logrca-t2-v2-resume-{families.index(f)}"
            guard()
            try:
                fixture=collector.setup(ns,f)
                for i,target in planned:
                    for attempt in range(3):
                        ram,disk=guard()
                        tick=time.monotonic()
                        if tick-last_resource>=RESOURCE_SECONDS:
                            event("resources",ram=ram,disk=disk)
                            last_resource=tick
                        if tick-last_commit>=CHECKPOINT_SECONDS:
                            checkpoint(initial)
                            last_commit=tick
                        if tick-last_hour>=3600:
                            event("hourly",total=len(ledger()),ram=ram,disk=disk)
                            last_hour=tick
                        try:
                            collector.capture(ns,f,family_splits[f],i,target,fixture,policy_hash,manifest_hash)
                            break
                        except (ValueError,subprocess.SubprocessError) as exc:
                            event("rejected_incident",family=f,index=i,attempt=attempt+1,error=str(exc))
            finally:
                collector.kube("delete","ns",ns,"--ignore-not-found","--wait=true","--timeout=55s",timeout=65)
    except StopCollection as exc:
        reason=str(exc)
    except Exception as exc:
        reason=f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            cleanup(volumes,images)
        finally:
            records=ledger()
            ram,disk=raw_resources()
            collector.write_json(OUT/"T2_V2_RESUME_SUMMARY.json",{"completed_at":collector.now().isoformat(),
                "status":reason,"additional":len(records)-initial,"total":len(records),
                "families":dict(Counter(r["family"] for r in records.values())),
                "splits":dict(Counter(r["split"] for r in records.values())),"root_verified":len(records),
                "downstream_node_labels":4*len(records),"action_outcomes":0,
                "ledger_sha256":collector.sha(LEDGER.read_bytes()),"ram":ram,"disk":disk,
                "preregistered_v4_sha256":policy_hash,"v4_training":"NOT RUN; locked V4 has at most three dev families"})
            checkpoint(initial)
            event("finished",status=reason,total=len(records))

if __name__=="__main__":
    main()
