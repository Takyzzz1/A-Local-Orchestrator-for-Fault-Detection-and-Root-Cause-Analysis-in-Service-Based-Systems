"""Coordinate one T3 sequence with separate frozen checkpoint and open markers."""

import hashlib
import json
from datetime import time as at
import os
import subprocess

import run_phase4x_timed_gates as gate
from watch_t2_v2 import ledger, save

gate.LOG = gate.OUT/"scheduler-a4-t3.jsonl"
gate.STOP = gate.OUT/"STOP_A4_T3"


def prepare_v3():
    if not (gate.OUT/"T2_V2_CANCELLED.json").exists():
        return False
    source = gate.OUT/"T2_PRIMARY_LEDGER.jsonl"
    h = hashlib.sha256(source.read_bytes()).hexdigest()
    eligible = ledger(source,gate.ROOT/"results/logrca-t2-primary",False)
    directory = gate.OUT/"T2_models"
    manifest = directory/"metrics.json"
    if len(eligible)<100 or not manifest.exists():
        return False
    m = json.loads(manifest.read_bytes())
    if m["ledger_sha256"]!=h or any(hashlib.sha256((directory/n).read_bytes()).hexdigest()!=d
                                   for n,d in m["checkpoint_hashes"].items()):
        return False
    save(gate.OUT/"T2_V3_FALLBACK_PROOF.json",{"verified_eligible":len(eligible),"ledger_sha256":h,
          "time":gate.now().isoformat(),"model_manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()})
    return True


def publish():
    paths = [
        "A4/FREEZE.json","freeze/manifest.json","T2_V3_FALLBACK_PROOF.json",
        "holdout/OPENED.json","holdout/OPENED-26r.json","holdout/OPENED-26r2.json","holdout/metrics.json",
        "A4/OPENED-v4.json","A4/holdout-v4.json","A4/OPENED-v5.json","A4/holdout-v5.json",
        "T2_models/SEALED_OPENED.json","T2_models/sealed_metrics.json",
    ]
    artifacts = {}
    for name in paths:
        path = gate.OUT/name
        if path.exists():
            body = path.read_bytes()
            artifacts[name] = hashlib.sha256(body).hexdigest()
    save(gate.OUT/"T3_A4_ARTIFACTS.json",{"recorded_at":gate.now().isoformat(),"sha256":artifacts})
    tracked_paths = [str(gate.OUT/n) for n in (*artifacts,"T3_A4_ARTIFACTS.json")]
    subprocess.run(["git","add","--",*tracked_paths],cwd=gate.ROOT,check=True)
    subprocess.run(["git","commit","-m","Record one-time T3 scores and opening provenance","--",*tracked_paths],
                   cwd=gate.ROOT,check=True)


def main():
    gate.log("started",pid=os.getpid(),scheduled="14:30+07:00",
             order=["26R","26R2","v4","v5","v3 fallback if eligible"])
    if not gate.due(at(14,30)):
        return
    if gate.now().time()>=at(15,30):
        gate.log("window_expired")
        return
    a4 = gate.execute("train_a4.py","freeze")
    legacy = gate.execute("freeze_phase4x_holdouts.py","freeze")
    try:
        v3 = prepare_v3()
    except (OSError,ValueError) as err:
        gate.log("v3_ineligible",reason=str(err))
        v3 = False
    if legacy and not gate.STOP.exists():
        gate.log("opening",scope=["26R","26R2"])
        legacy = gate.execute("freeze_phase4x_holdouts.py","open")
    if a4:
        for cohort in ("v4","v5"):
            if gate.STOP.exists():
                return
            gate.log("opening",scope=[cohort])
            gate.execute("train_a4.py",cohort)
    if legacy and v3 and not gate.STOP.exists():
        gate.log("opening",scope=["v3 fallback"])
        gate.execute("train_t2_lite_root.py","--evaluate-once","--legacy-fallback")
    gate.log("t3_sequence_finished")
    publish()


if __name__ == "__main__":
    main()
