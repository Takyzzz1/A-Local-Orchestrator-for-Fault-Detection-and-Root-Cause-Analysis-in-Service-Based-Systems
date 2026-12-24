"""Verify file hashes referenced by the frozen release manifest."""

import hashlib
import json
import sys
from pathlib import Path


def main() -> int:
    manifest_path = Path("experiments/logrca-product-freeze-20261209/FREEZE.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checks = dict(manifest.get("checkpoints", {}))
    checks.update(manifest.get("inputs_sha256", {}))
    code_path = manifest.get("inference_code")
    if code_path and manifest.get("inference_code_sha256"):
        checks[code_path] = manifest["inference_code_sha256"]
    failures = []
    for name, expected in checks.items():
        path = Path(name)
        if not path.is_file():
            failures.append(f"MISSING {name}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual.lower() != str(expected).lower():
            failures.append(f"MISMATCH {name}: expected {expected}, got {actual}")
    if failures:
        print("\n".join(failures))
        return 1
    print(f"Verified {len(checks)} frozen file hashes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
