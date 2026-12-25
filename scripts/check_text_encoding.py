from __future__ import annotations

import re
import json
import subprocess
import sys
from pathlib import Path

TEXT_SUFFIXES = {".md", ".cff", ".toml", ".yaml", ".yml", ".json", ".py", ".ps1", ".lock", ".txt"}
REPLACEMENT_PATTERN = re.compile(r"\w\?\w")
VIETNAMESE_PATTERN = re.compile(r"[\u00c0-\u024f\u1e00-\u1eff]")


def tracked_files() -> list[Path]:
    output = subprocess.check_output(["git", "ls-files", "-z"])
    return [Path(item.decode("utf-8")) for item in output.split(b"\0") if item]


def main() -> int:
    errors: list[str] = []
    freeze_path = Path("experiments/logrca-product-freeze-20261209/FREEZE.json")
    frozen: set[str] = set()
    if freeze_path.exists():
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        frozen = set(freeze.get("checkpoints", {}))
    preserved_frozen_bom: list[str] = []
    readme_vi = Path("README.vi.md")
    for path in tracked_files():
        if path.suffix.lower() not in TEXT_SUFFIXES or not path.is_file():
            continue
        data = path.read_bytes()
        if data.startswith(b"\xef\xbb\xbf"):
            if path.as_posix() in frozen:
                preserved_frozen_bom.append(path.as_posix())
            else:
                errors.append(f"{path}: UTF-8 BOM found")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            errors.append(f"{path}: invalid UTF-8")
            continue
        if path.suffix.lower() == ".md":
            for number, line in enumerate(text.splitlines(), 1):
                if len(REPLACEMENT_PATTERN.findall(line)) >= 3:
                    errors.append(f"{path}:{number}: repeated replacement-character pattern")
        if path == readme_vi and not VIETNAMESE_PATTERN.search(text):
            errors.append(f"{path}: Vietnamese diacritics not found")
    if errors:
        print("\n".join(errors))
        return 1
    if preserved_frozen_bom:
        print("Preserved BOM in immutable FREEZE v1 files: " + ", ".join(sorted(preserved_frozen_bom)))
    print("Text encoding checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
