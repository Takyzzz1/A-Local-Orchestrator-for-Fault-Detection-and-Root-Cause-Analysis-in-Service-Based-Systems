"""Execute exactly one preselected case for the detached Vast launcher."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from collection.kit.adapters.compose_adapter import ComposeAdapter
from collection.kit.pilot_runner import run_campaign


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--recipient-file", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or not isinstance(plan.get("case_id"), str):
        raise ValueError("plan must be one JSON object with a case_id")
    recipient = args.recipient_file.read_text(encoding="utf-8").strip()
    if not recipient.startswith("age1"):
        raise ValueError("recipient file does not contain an age public recipient")
    result = run_campaign([plan], args.out, ComposeAdapter(), recipient)
    state = result.get("state", {}).get(plan["case_id"], {})
    print(json.dumps({"case_id": plan["case_id"], "status": state.get("status"),
                      "stopped": result.get("stopped", False)}, sort_keys=True), flush=True)
    return 0 if state.get("status") in {"done-valid", "done-invalid"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
