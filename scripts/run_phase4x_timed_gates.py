"""Local timed Phase 4X gates and workspace reports for 2026-12-05 (Vietnam)."""

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, time as at, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs/rebuild/phase4x"
VN = timezone(timedelta(hours=7))
DATE = "2026-12-05"
STOP = OUT/"STOP_SCHEDULE"
LOG = OUT/"scheduler.jsonl"


def now():
    return datetime.now(VN)


def log(event, **fields):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": now().isoformat(), "event": event, **fields})+"\n")


def execute(script, *args):
    env = dict(os.environ, PYTHONPATH=str(ROOT/"src"))
    with (OUT/"scheduler-output.log").open("a", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, str(ROOT/"scripts"/script), *args],
                                cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    log("command_finished", script=script, args=args, exit_code=result.returncode)
    return result.returncode == 0


def due(when):
    while not STOP.exists():
        clock = now()
        if clock.date().isoformat() != DATE:
            return False
        if clock.time() >= when:
            return True
        remaining = (datetime.combine(clock.date(), when, VN)-clock).total_seconds()
        time.sleep(min(30, max(1, remaining)))
    return False


def main():
    if LOG.exists():
        raise FileExistsError("A Phase 4X scheduler has already been started")
    with LOG.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"timestamp": now().isoformat(), "event": "started", "pid": os.getpid()})+"\n")
    for when, action in ((at(9),"gate"),(at(10,10),"report"),(at(12,10),"report"),
                         (at(14,10),"report"),(at(14,30),"freeze"),
                         (at(16,10),"report"),(at(18,10),"report"),(at(20),"report")):
        if not due(when):
            log("stopped_or_expired")
            return
        if action=="gate" and now().hour==9:
            execute("check_phase4x_sandbox.py")
        elif action=="report":
            execute("summarize_phase4x.py","--log")
        elif action=="freeze":
            if now().time()>=at(15,30) or shutil.disk_usage(ROOT).free<6_000_000_000:
                log("freeze_blocked", reason="time window or disk floor")
                continue
            prereg3=ROOT/"runs/rebuild/preregistered-v3.json"
            go=OUT/"T2_0900_GATE.json"
            if prereg3.exists() or not go.exists() or json.loads(go.read_text())["decision"]!="NO-GO":
                log("freeze_blocked",reason="T2 gate or new holdout requires explicit scoped provenance")
                continue
            if execute("freeze_phase4x_holdouts.py","freeze") and not STOP.exists():
                execute("freeze_phase4x_holdouts.py","open")
            execute("summarize_phase4x.py","--log")
    log("complete")


if __name__=="__main__":
    main()
