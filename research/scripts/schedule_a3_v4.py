"""Join the restored 14:30 T3 window for the newly authorized A3 V4 holdout."""

from datetime import time as at
import json
import os
import shutil
import time

import psutil

import run_phase4x_timed_gates as gate

gate.LOG=gate.OUT/"scheduler-a3-v4.jsonl"
gate.STOP=gate.OUT/"STOP_A3_V4_T3"


def report():
    source = gate.OUT / "A3" / "metrics.json"
    scores = json.loads(source.read_text(encoding="utf-8"))
    gate.log(
        "hourly_dev",
        families=scores["families"],
        labels=scores["label_inventory"],
        standalone={task: result["point"] for task, result in scores["standalone"].items()},
        comparison={task: result["point"] for task, result in scores["main_comparison"].items()},
        ram_available_bytes=psutil.virtual_memory().available,
        disk_free_bytes=shutil.disk_usage(gate.ROOT.anchor).free,
    )


def main():
    with gate.LOG.open("a",encoding="utf-8") as stream:
        stream.write(f'{{"event":"started","pid":{os.getpid()},"scheduled":"14:30+07:00"}}\n')
    for tick in (at(12, 15), at(13, 15), at(14, 15)):
        if gate.now().time() >= tick:
            continue
        if not gate.due(tick):
            return
        report()
    if not gate.due(at(14,30)):
        return
    wait_until = time.monotonic() + 120
    while not (gate.OUT/"holdout/metrics.json").exists() and time.monotonic() < wait_until:
        if gate.STOP.exists() or gate.now().time()>=at(15,30):
            gate.log("stopped_or_missed_legacy_gate")
            return
        time.sleep(10)
    if not gate.STOP.exists():
        gate.execute("train_v4_a3.py","--evaluate-once")

if __name__=="__main__":
    main()
