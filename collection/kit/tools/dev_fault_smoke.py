"""Run short, unscored DEV fault checks against the Compose stack.

Outputs are plaintext and must stay under dev/. This is not the official runner.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from collection.kit.adapters.compose_adapter import ComposeAdapter
from collection.kit.effect_gate import evaluate
from collection.kit.manifest_chain import atomic_write


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("LOGRCA_DEV_DIR", ROOT / "dev")) / "fault-smoke"
CASES = (("dev-cpu-01", "CPU"), ("dev-mem-01", "MEM"),
         ("dev-delay-01", "DELAY"), ("dev-loss-01", "LOSS"))
SERVICE = "geo"
CASE_SECONDS = 240
ONSET_SECONDS = 60
FAULT_SECONDS = 30


def save_state(path: Path, state: dict) -> None:
    atomic_write(path, (json.dumps(state, indent=2, sort_keys=True) + "\n").encode())


def run_case(case_id: str, fault: str, service: str = SERVICE) -> dict:
    state_path = OUT / "case-status" / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    prior = state.get(case_id, {}).get("status")
    if prior == "done":
        return state[case_id]
    if prior is not None:
        raise RuntimeError(f"DEV state {prior} requires review; refusing to repeat {case_id}")
    if not ComposeAdapter().ready(timeout_seconds=30):
        raise RuntimeError("Compose stack failed readiness before DEV smoke")
    case_dir = OUT / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    state[case_id] = {"status": "running"}
    save_state(state_path, state)
    adapter = ComposeAdapter()
    start = time.time()
    planned_onset = start + ONSET_SECONDS
    load_id = adapter.start_load(rate_rps=20, duration_seconds=CASE_SECONDS)
    injected = False
    try:
        time.sleep(max(0, planned_onset - time.time()))
        injection = adapter.inject({"case_id": case_id, "fault": fault,
                                    "service": service,
                                    "fault_duration_seconds": FAULT_SECONDS})
        injected = bool(injection.get("injected"))
        if not injected:
            raise RuntimeError("fault helper did not report active injection")
        actual_onset = float(injection.get("started_at", time.time()))
        time.sleep(max(0, actual_onset + FAULT_SECONDS - time.time()))
        revert = adapter.revert({"case_id": case_id, "fault": fault})
        if not revert.get("reverted"):
            raise RuntimeError("fault cleanup was not verified")
        end = start + CASE_SECONDS
        time.sleep(max(0, end - time.time()))
        collected = adapter.collect(case_dir / "continuous", start, end)
        before = adapter.gate_window(case_dir, actual_onset - 50, actual_onset - 5,
                                     {"case_id": case_id, "service": service, "fault": fault})
        during = adapter.gate_window(case_dir, actual_onset, actual_onset + FAULT_SECONDS,
                                     {"case_id": case_id, "service": service, "fault": fault})
        gate = evaluate(fault, before, during)
        record = {"mode": "dev-unscored", "case_id": case_id, "fault": fault,
                  "service": service, "record_seconds": CASE_SECONDS,
                  "fault_seconds": FAULT_SECONDS, "start_unix": start,
                  "actual_onset_unix": actual_onset, "injection": injection,
                  "revert": revert, "collection": collected, "gate": gate}
        result_path = case_dir / "dev-result.json"
        result_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
        state[case_id] = {"status": "done", "result_path": result_path.relative_to(OUT).as_posix(),
                          "result_sha256": __import__("hashlib").sha256(result_path.read_bytes()).hexdigest(),
                          "injection_reverted": bool(revert.get("reverted")),
                          "gate_valid": bool(gate["valid"])}
        save_state(state_path, state)
        return state[case_id]
    except Exception as exc:
        state[case_id] = {"status": "fail-stop", "reason": type(exc).__name__}
        save_state(state_path, state)
        raise
    finally:
        if injected:
            try:
                adapter.revert({"case_id": case_id, "fault": fault})
            except Exception:
                pass
        adapter.stop_load(load_id)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id")
    parser.add_argument("--fault", choices=("CPU", "MEM", "DELAY", "LOSS"))
    parser.add_argument("--service", choices=("frontend", "search", "geo", "rate", "profile", "reservation", "user"), default=SERVICE)
    args = parser.parse_args()
    if bool(args.case_id) != bool(args.fault):
        parser.error("--case-id and --fault must be supplied together")
    selected = [(args.case_id, args.fault)] if args.case_id else list(CASES)
    OUT.mkdir(parents=True, exist_ok=True)
    for case_id, fault in selected:
        status = run_case(case_id, fault, args.service)
        print(json.dumps({"case_id": case_id, "fault": fault,
                          "status": status["status"],
                          "injection_reverted": status.get("injection_reverted"),
                          "gate_valid": status.get("gate_valid")}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
