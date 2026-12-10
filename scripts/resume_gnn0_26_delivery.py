"""Resume the preregistered GNN0 blocks up to the 20:00 delivery cutoff."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil
from run_gnn0_26_improvement import ROOT, SEQUENCE, guard, save_json

TZ = timezone(timedelta(hours=7))
DEADLINE = datetime(2026, 12, 4, 20, tzinfo=TZ)
ORDER = (*SEQUENCE, "B7")
SLOT_END = {
    "B6": DEADLINE - timedelta(minutes=45),
    "B8": DEADLINE - timedelta(minutes=6),
}
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(("src", "scripts", str(ROOT / "vendor"))),
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
LOGS = ROOT / "logs"


def remaining(cutoff=DEADLINE):
    return (cutoff - datetime.now(TZ)).total_seconds()


def record(message):
    line = f"{datetime.now(TZ).isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    with (ROOT / "STATUS.md").open("a", encoding="utf-8") as stream:
        stream.write(f"\n- {line}\n")


def child(script, argv, log_name, cutoff=DEADLINE):
    if remaining(cutoff) <= 0:
        return 124
    guard()
    with (LOGS / log_name).open("ab") as stream:
        try:
            return subprocess.run(
                [sys.executable, f"scripts/{script}.py", *argv], env=ENV,
                stdout=stream, stderr=subprocess.STDOUT, timeout=max(0.1, remaining(cutoff))
            ).returncode
        except subprocess.TimeoutExpired:
            return 124


def complete(block, mode, splits):
    folder = ROOT / block / mode
    return all(
        (folder / f"{protocol}-{i:02d}.npz").is_file()
        and (folder / f"{protocol}-{i:02d}.json").is_file()
        for protocol, folds in splits.items() for i in range(len(folds))
    )


def fit(block, mode, splits, attach):
    if block == "B1" and mode == "B1_shuffle" and attach is not None:
        try:
            attach.wait(timeout=max(0.1, remaining()))
        except psutil.TimeoutExpired:
            attach.terminate()
            attach.wait(timeout=10)
            return 124
    if complete(block, mode, splits):
        return 0
    cutoff = SLOT_END.get(block, DEADLINE)
    args = [block, "--modes", mode]
    log = f"{block}-{mode}-delivery.log"
    code = child("run_gnn0_26_improvement", args, log, cutoff)
    if code not in (0, 124) and remaining(cutoff) > 30:
        code = child("run_gnn0_26_improvement", args, log, cutoff)
    return 1 if code == 0 and not complete(block, mode, splits) else code


def aggregate(block):
    code = child("report_gnn0_26_improvement", [block], f"{block}-aggregation.log")
    path = ROOT / f"{block}-report.json"
    if code or not path.is_file():
        record(f"{block} aggregation NOT RUN or failed (code {code}).")
        return False
    results = json.loads(path.read_bytes())
    for protocol in ("key-repeat-1", "leave-family-out"):
        group = results[protocol]
        modes = ("base", *SEQUENCE.get(block, ("B7",))) if block == "B1" else SEQUENCE.get(block, ("B7",))
        values = []
        for mode in dict.fromkeys(modes):
            result = group.get(mode, {})
            if "macro_f1" in result:
                low, high = result["bootstrap"]["key"]["paired_macro_f1"]["interval"]
                values.append(f"{mode} macro-F1 {result['macro_f1']:.4f}, paired Δ CI [{low:+.4f}, {high:+.4f}]")
        record(f"{block} {protocol}: " + ("; ".join(values) or "NOT RUN"))
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attach-b1-pid", type=int)
    args = parser.parse_args()
    attach = None
    if args.attach_b1_pid:
        attach = psutil.Process(args.attach_b1_pid)
        command = attach.cmdline()
        assert any(Path(arg).name == "run_gnn0_26_improvement.py" for arg in command)
        assert "B1_shuffle" in command
    LOGS.mkdir(exist_ok=True)
    splits = json.loads((ROOT / "splits.json").read_bytes())["folds"]
    record("Queue started: " + " → ".join(ORDER) + f"; cutoff {DEADLINE.isoformat()}; two workers, one thread per worker. B6 and B8 have reserved slot ends for later blocks.")
    for index, block in enumerate(ORDER):
        if remaining() <= 0:
            record("NOT RUN before 20:00: " + ", ".join(ORDER[index:]))
            return
        if remaining(SLOT_END.get(block, DEADLINE)) <= 0:
            record(f"{block} NOT RUN before its reserved slot ended.")
            continue
        record(f"{block} started.")
        if block == "B7":
            aggregate(block)
            return
        modes = SEQUENCE[block]
        if block == "B1":
            modes = ("B1_shuffle", "mlp", *(m for m in modes if m not in {"B1_shuffle", "mlp"}))
        with ThreadPoolExecutor(max_workers=2) as pool:
            codes = dict(zip(modes, pool.map(lambda mode: fit(block, mode, splits, attach), modes), strict=True))
        stamp = ROOT / block / "delivery-completion.json"
        if not stamp.exists():
            save_json(stamp, codes)
        if any(codes.values()):
            record(f"{block} NOT RUN for the full paired comparison: {codes}. Completed checkpoints retained.")
            if block in ("B1", "B2", "B3") and remaining() <= 0:
                record("NOT RUN before 20:00: " + ", ".join(ORDER[index+1:]))
                return
            continue
        if not aggregate(block):
            record("NOT RUN after aggregation failure: " + ", ".join(ORDER[index+1:]))
            return


if __name__ == "__main__":
    main()
