"""Restore the authorized 14:30 legacy-only evaluation."""
from datetime import time as at
import json
import os
import shutil

import run_phase4x_timed_gates as gate

gate.STOP = gate.OUT / "STOP_RESTORED_T3"
gate.LOG = gate.OUT / "scheduler-restored-t3-reboot.jsonl"

def main():
    with gate.LOG.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "started", "pid": os.getpid(),
                                 "timestamp": gate.now().isoformat(), "scheduled": "14:30+07:00"}) + "\n")
    for hour, minute in ((10, 10), (12, 10), (14, 10), (14, 30), (16, 10), (18, 10), (20, 0)):
        if not gate.due(at(hour, minute)):
            gate.log("stopped_or_expired")
            return
        if (hour, minute) == (14, 30):
            if gate.now().time() >= at(15, 30) or shutil.disk_usage(gate.ROOT).free < 6_000_000_000:
                gate.log("freeze_blocked", reason="time window or disk floor")
            elif (gate.OUT / "T2_PASSED_1200.json").exists():
                gate.log("legacy_schedule_superseded", reason="verified T2 noon gate")
            elif gate.execute("freeze_phase4x_holdouts.py", "freeze") and not gate.STOP.exists():
                gate.execute("freeze_phase4x_holdouts.py", "open")
        gate.execute("summarize_phase4x.py", "--log")

if __name__ == "__main__":
    main()
