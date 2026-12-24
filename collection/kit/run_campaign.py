#!/usr/bin/env python3
"""Resumable campaign state core. Live Kubernetes adapters are deliberately injected."""

import argparse
import hashlib
import json
import subprocess
import tarfile
import time
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def next_case(cases, state):
    return next(
        (
            c
            for c in cases
            if state.get(c["case_id"], {}).get("status") in (None, "pending", "error")
        ),
        None,
    )


def campaign(system, cases, out, adapter):
    out.mkdir(parents=True, exist_ok=True)
    statep = out / "state.json"
    state = json.loads(statep.read_text()) if statep.exists() else {}
    # Adapter owns ready/load/baseline/inject/remove/recovery and returns raw case directory plus pass/fail QC.
    for c in cases:
        if state.get(c["case_id"], {}).get("status") in ("done-valid", "done-invalid"):
            continue
        try:
            r = adapter.run_case(system, c, out)
            status = "done-valid" if r["valid"] else "done-invalid"
            pack = Path(r["directory"])
            archive = out / f"case_{c['case_id']}.tar.gz"
            with tarfile.open(archive, "w:gz") as t:
                t.add(pack, arcname=pack.name)
            h = digest(archive)
            local = Path(r["sync_to"])
            local.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["rsync", "--archive", "--partial", "--append-verify", str(archive), str(local)],
                check=True,
            )
            if digest(local) != h:
                raise RuntimeError("archive SHA-256 mismatch")
            state[c["case_id"]] = {
                "status": status,
                "reason": r.get("reason"),
                "archive": str(local),
                "sha256": h,
                "updated_utc": time.time(),
            }
        except Exception as e:
            state[c["case_id"]] = {"status": "error", "reason": str(e), "updated_utc": time.time()}
        statep.write_text(json.dumps(state, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--system", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    p.error(
        "live adapter not installed; refusing to run collection without a system-specific, preregistered adapter"
    )


if __name__ == "__main__":
    main()
