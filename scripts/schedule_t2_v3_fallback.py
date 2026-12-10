"""Join the already-restored 14:30 opening for the prior successful T2-LITE v3."""

import hashlib
import time
from datetime import time as at

import run_phase4x_timed_gates as scheduler
from watch_t2_v2 import OUT, ROOT, ledger, save

scheduler.STOP=OUT/"STOP_V3_FALLBACK"
scheduler.LOG=OUT/"scheduler-t2-v3-fallback.jsonl"


def main():
    scheduler.log("started",scheduled="14:30+07:00",scope="T2-LITE v3; V4 sealed")
    if not scheduler.due(at(12)):
        return
    if not (OUT/"T2_V2_CANCELLED.json").exists():
        return
    path=OUT/"T2_PRIMARY_LEDGER.jsonl"
    records=ledger(path,ROOT/"results/logrca-t2-primary",False)
    if len(records)<100:
        raise ValueError("Prior T2-LITE v3 fails the noon completeness check")
    save(OUT/"T2_V3_FALLBACK_PROOF.json",{"verified_eligible":len(records),
         "ledger_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"time":scheduler.now().isoformat()})
    if not scheduler.due(at(14,30)):
        return
    while not (OUT/"holdout/metrics.json").exists() and not scheduler.STOP.exists():
        if scheduler.now().time()>=at(15,30):
            scheduler.log("legacy_evaluation_missing")
            return
        time.sleep(10)
    if not scheduler.STOP.exists():
        scheduler.execute("train_t2_lite_root.py","--evaluate-once","--legacy-fallback")

if __name__=="__main__":
    main()
