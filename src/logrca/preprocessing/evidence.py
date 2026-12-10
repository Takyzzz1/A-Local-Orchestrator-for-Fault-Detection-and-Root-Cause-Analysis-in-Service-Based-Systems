from __future__ import annotations

import hashlib
from functools import lru_cache
from collections.abc import Mapping
from pathlib import Path
from typing import Any


@lru_cache(maxsize=32)
def _sha256_file(path: str, size: int, modified_ns: int) -> str:
    evidence_path = Path(path)
    before = evidence_path.stat()
    if (before.st_size, before.st_mtime_ns) != (size, modified_ns):
        raise ValueError("Evidence file changed during checksum verification")
    digest = hashlib.sha256()
    with evidence_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    after = evidence_path.stat()
    if (after.st_size, after.st_mtime_ns) != (size, modified_ns):
        raise ValueError("Evidence file changed during checksum verification")
    return digest.hexdigest()


def verify_local_evidence_file(
    evidence_root: Path, evidence_ref: Mapping[str, Any]
) -> Path:
    """Resolve and checksum a local artifact reference without fetching remote data."""
    locator = evidence_ref.get("locator")
    expected = evidence_ref.get("sha256")
    if not isinstance(locator, str) or not locator or "://" in locator:
        raise ValueError("Evidence locator must be a local artifact path")
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in expected)
    ):
        raise ValueError("Evidence requires a valid SHA-256 checksum")

    relative_path = locator.split("#", 1)[0]
    if not relative_path:
        raise ValueError("Evidence locator must identify a file")
    root = evidence_root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Evidence root must be a directory")
    evidence_path = (root / relative_path).resolve()
    try:
        evidence_path.relative_to(root)
    except ValueError as error:
        raise ValueError("Evidence locator escapes the evidence root") from error
    if not evidence_path.is_file():
        raise FileNotFoundError(f"Evidence file not found: {relative_path}")

    stat = evidence_path.stat()
    digest = _sha256_file(
        str(evidence_path),
        stat.st_size,
        stat.st_mtime_ns,
    )
    if digest.lower() != expected.lower():
        raise ValueError(f"Evidence checksum mismatch: {relative_path}")
    return evidence_path
