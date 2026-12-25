from __future__ import annotations

import argparse
import json
from pathlib import Path

from collection.kit.manifest_chain import verify_chain


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify case manifests, payloads, archives, and chain links.")
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    try:
        result = verify_chain(args.campaign)
    except Exception as exc:
        print(json.dumps({"ok": False, "reason": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
