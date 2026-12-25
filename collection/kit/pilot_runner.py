"""Resumable fail-stop runner. Case plans stay in memory; labels are sealed at write."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

from collection.kit.effect_gate import evaluate
from collection.kit.label_seal import seal_label
from collection.kit.manifest_chain import append_chain, archive_case, atomic_write, create_case_manifest, sha256


SERVICES = ("search", "geo", "rate", "profile", "reservation", "user")
FAULTS = ("CPU", "MEM", "DELAY", "LOSS")


def make_plan(seed: int, case_ids: list[str], reserve_slots: int = 4) -> list[dict[str, Any]]:
    if len(case_ids) < 8 or reserve_slots < 0 or reserve_slots > 4:
        raise ValueError("need eight preregistered cases and at most four reserve slots")
    rng = random.Random(seed)
    plans = []
    for case_id in case_ids[:6]:
        plans.append({"case_id": case_id, "fault": rng.choice(FAULTS),
                      "service": rng.choice(SERVICES), "onset_seconds": rng.uniform(180, 360)})
    plans.extend({"case_id": case_id, "fault": "SHAM", "service": rng.choice(SERVICES),
                  "onset_seconds": rng.uniform(180, 360)} for case_id in case_ids[6:8])
    for i in range(reserve_slots):
        plans.append({"case_id": f"reserve-{i + 1:02d}", "fault": rng.choice(FAULTS),
                      "service": rng.choice(SERVICES), "onset_seconds": rng.uniform(180, 360)})
    rng.shuffle(plans)
    return plans


def run_campaign(plans: list[dict[str, Any]], output: Path, adapter: Any,
                 recipient: str, rate_rps: int = 20, age_exe: str = "age") -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    state_file = output / "case-status/state.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    for plan in plans:
        case_id = plan["case_id"]
        prior = state.get(case_id, {}).get("status")
        if prior in {"done-valid", "done-invalid"}:
            continue
        if prior is not None:
            return {"stopped": True, "case_id": case_id,
                    "reason": "nonterminal prior state; operator review required; case will not be repeated",
                    "state": state}
        case_dir = output / "cases" / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        # Do not persist the actual start or injection time outside the sealed label.
        state[case_id] = {"status": "running"}
        _save_state(state_file, state)
        running_fault = False
        load_id = None
        start = time.time()
        gate_result = {"fault": plan["fault"], "valid": False, "reason": "not completed"}
        try:
            load_id = adapter.start_load(rate_rps=rate_rps, duration_seconds=600)
            planned_onset = start + float(plan["onset_seconds"])
            while time.time() < planned_onset:
                time.sleep(min(1.0, max(0.0, planned_onset - time.time())))
            injection = adapter.inject(plan)
            atomic_write(case_dir / "fault_injection.json",
                         (json.dumps(injection, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            running_fault = bool(injection.get("injected"))
            onset_at = float(injection.get("started_at", time.time())) if running_fault else time.time()
            fault_end = onset_at + (60 if running_fault else 0)
            while time.time() < fault_end:
                time.sleep(min(1.0, max(0.0, fault_end - time.time())))
            if running_fault:
                revert = adapter.revert(plan)
                if not revert.get("reverted"):
                    raise RuntimeError("injection cleanup was not verified")
            recovery_deadline = time.time() + 180
            while time.time() < recovery_deadline and not adapter.ready(timeout_seconds=2):
                time.sleep(2)
            if time.time() >= recovery_deadline:
                raise RuntimeError("health recovery failed; campaign fail-stop")
            record_end = start + 600
            while time.time() < record_end:
                time.sleep(min(1.0, max(0.0, record_end - time.time())))
            end = record_end
            collected = adapter.collect(case_dir / "continuous", start, end)
            before = adapter.gate_window(case_dir, onset_at - 180, onset_at - 60, plan)
            during = adapter.gate_window(case_dir, onset_at, onset_at + 60, plan)
            gate_result = evaluate(plan["fault"], before, during)
            label = {"case_id": case_id, "fault": plan["fault"], "service": plan["service"],
                     "onset_unix_seconds": onset_at, "effect_gate": gate_result,
                     "trace_affected_services": adapter.affected_services(collected, onset_at)}
            label_info = seal_label(label, case_dir / "labels" / f"{case_id}.json.age", recipient, age_exe)
            archive = archive_case(case_dir, output, case_id)
            manifest = create_case_manifest(case_dir, case_id, _last_hash(output),
                                             gate_result["measurements"], gate_result["valid"])
            manifest_hash = append_chain(output, manifest, archive)
            status = "done-valid" if gate_result["valid"] else "done-invalid"
            state[case_id] = {"status": status, "case_manifest_sha256": manifest_hash,
                              "label_ciphertext_sha256": label_info["ciphertext_sha256"],
                              "archive_path": archive.relative_to(output).as_posix(),
                              "archive_sha256": sha256(archive),
                              "updated_utc": time.time()}
        except Exception as exc:
            failure_record = {"case_id": case_id, "fault": plan["fault"],
                              "error_type": type(exc).__name__,
                              "error": str(exc)[-2000:]}
            atomic_write(case_dir / "fault_injection.json",
                         (json.dumps(failure_record, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            cleanup_error = None
            if running_fault:
                try:
                    result = adapter.revert(plan)
                    if not result.get("reverted"):
                        cleanup_error = "cleanup not verified"
                except Exception as cleanup_exc:
                    cleanup_error = type(cleanup_exc).__name__
            if load_id:
                adapter.stop_load(load_id)
            state[case_id] = {"status": "invalid-fail-stop", "reason": type(exc).__name__,
                              "cleanup_error": cleanup_error,
                              "updated_utc": time.time()}
            _save_state(state_file, state)
            return {"stopped": True, "case_id": case_id, "reason": type(exc).__name__, "state": state}
        finally:
            if load_id:
                adapter.stop_load(load_id)
        _save_state(state_file, state)
        if state[case_id]["status"] == "done-invalid":
            # Invalids consume their preregistered slot; no ad-hoc replacement is made.
            continue
    return {"stopped": False, "state": state}


def _last_hash(root: Path) -> str | None:
    chain = root / "manifest_chain.jsonl"
    if not chain.exists():
        return None
    rows = [json.loads(x) for x in chain.read_text(encoding="utf-8").splitlines() if x]
    return rows[-1]["manifest_sha256"] if rows else None


def _save_state(path: Path, state: dict) -> None:
    atomic_write(path, (json.dumps(state, indent=2, sort_keys=True) + "\n").encode("utf-8"))
