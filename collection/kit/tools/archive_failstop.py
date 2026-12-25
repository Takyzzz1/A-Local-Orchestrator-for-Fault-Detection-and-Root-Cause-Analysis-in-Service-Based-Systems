"""Seal an already failed slot as an invalid, auditable archive without rerun."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from collection.kit.manifest_chain import (
    append_chain,
    archive_case,
    atomic_write,
    create_case_manifest,
    sha256,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = args.out.resolve()
    state_path = root / "case-status/state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    prior = state.get(args.case_id)
    if not prior or prior.get("status") != "invalid-fail-stop":
        raise SystemExit("refusing: case is not an invalid-fail-stop slot")
    archive = root / "archives" / f"{args.case_id}.zip"
    if archive.exists():
        raise SystemExit("refusing: case already has an archive")
    case_dir = root / "cases" / args.case_id
    if not case_dir.is_dir():
        raise SystemExit("refusing: case directory is missing")

    evidence = {
        "case_id": args.case_id,
        "status": "invalid-fail-stop",
        "runner_reason": prior.get("reason"),
        "cleanup_error": prior.get("cleanup_error"),
        "encrypted_label_created": False,
        "onset_written": False,
        "archive_recovery": "post-run packaging only; case was not rerun",
    }
    atomic_write(case_dir / "failstop_record.json",
                 (json.dumps(evidence, indent=2, sort_keys=True) + "\n").encode())
    previous = None
    chain = root / "manifest_chain.jsonl"
    if chain.exists():
        rows = [json.loads(line) for line in chain.read_text(encoding="utf-8").splitlines() if line]
        if rows:
            previous = rows[-1]["manifest_sha256"]
    archive = archive_case(case_dir, root, args.case_id)
    manifest = create_case_manifest(
        case_dir, args.case_id, previous,
        {"collection_valid": False, "reason": prior.get("reason")}, False,
    )
    manifest_hash = append_chain(root, manifest, archive)
    state[args.case_id] = {
        "status": "done-invalid",
        "reason": prior.get("reason"),
        "case_manifest_sha256": manifest_hash,
        "archive_path": archive.relative_to(root).as_posix(),
        "archive_sha256": sha256(archive),
        "post_run_failstop_archive": True,
    }
    atomic_write(state_path, (json.dumps(state, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps(state[args.case_id], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
