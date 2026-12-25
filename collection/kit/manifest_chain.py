"""Per-case SHA-256 manifests and append-only chain verification."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile
from typing import Any


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False).encode("utf-8")).hexdigest()


def create_case_manifest(case_dir: Path, case_id: str, previous: str | None,
                         gate_values: dict[str, Any], valid: bool) -> Path:
    case_dir = case_dir.resolve()
    files = {}
    for p in sorted(case_dir.rglob("*")):
        if p.is_file() and p.name != "case_manifest.json" and not p.is_symlink():
            rel = p.relative_to(case_dir).as_posix()
            files[rel] = {"sha256": sha256(p), "size_bytes": p.stat().st_size}
    body = {"schema": "logrca.case-manifest.v1", "case_id": case_id,
            "prev_manifest_sha256": previous, "gate_values": gate_values,
            "valid": bool(valid), "files": files}
    dest = case_dir / "case_manifest.json"
    atomic_write(dest, (json.dumps(body, indent=2, sort_keys=True) + "\n").encode())
    return dest


def archive_case(case_dir: Path, root: Path, case_id: str) -> Path:
    """Create a deterministic data archive before the manifest is sealed."""
    root = root.resolve()
    archive = root / "archives" / f"{case_id}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(case_dir.rglob("*")):
            if path.is_file() and path.name != "case_manifest.json" and not path.is_symlink():
                zf.write(path, path.relative_to(case_dir).as_posix())
    return archive


def append_chain(root: Path, manifest: Path, archive: Path | None = None) -> str:
    root = root.resolve()
    chain = root / "manifest_chain.jsonl"
    previous = None
    if chain.exists():
        rows = [json.loads(x) for x in chain.read_text(encoding="utf-8").splitlines() if x]
        if rows:
            previous = rows[-1]["manifest_sha256"]
    body = json.loads(manifest.read_text(encoding="utf-8"))
    if body.get("prev_manifest_sha256") != previous:
        raise ValueError("case manifest does not continue the current chain")
    digest = sha256(manifest)
    row = {"case_id": body["case_id"], "manifest_path": manifest.resolve().relative_to(root).as_posix(),
           "manifest_sha256": digest, "prev_manifest_sha256": previous}
    if archive is not None:
        row["archive_path"] = archive.resolve().relative_to(root).as_posix()
        row["archive_sha256"] = sha256(archive)
    with chain.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return digest


def verify_chain(root: Path) -> dict[str, Any]:
    root = root.resolve()
    chain = root / "manifest_chain.jsonl"
    if not chain.is_file():
        raise ValueError("manifest_chain.jsonl missing")
    previous = None
    verified = []
    for line_no, line in enumerate(chain.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        row = json.loads(line)
        if row.get("prev_manifest_sha256") != previous:
            raise ValueError(f"chain link mismatch at line {line_no}")
        manifest = (root / row["manifest_path"]).resolve()
        if root not in manifest.parents:
            raise ValueError(f"manifest escapes root at line {line_no}")
        if sha256(manifest) != row["manifest_sha256"]:
            raise ValueError(f"manifest SHA-256 mismatch at line {line_no}")
        if row.get("archive_path"):
            archive = (root / row["archive_path"]).resolve()
            if root not in archive.parents or not archive.is_file() or sha256(archive) != row.get("archive_sha256"):
                raise ValueError(f"archive SHA-256 mismatch at line {line_no}")
        body = json.loads(manifest.read_text(encoding="utf-8"))
        if body.get("prev_manifest_sha256") != previous:
            raise ValueError(f"manifest previous hash mismatch at line {line_no}")
        for rel, spec in body["files"].items():
            payload = (manifest.parent / rel).resolve()
            if manifest.parent.resolve() not in payload.parents:
                raise ValueError(f"payload escapes case directory at line {line_no}")
            if not payload.is_file() or sha256(payload) != spec["sha256"]:
                raise ValueError(f"payload hash mismatch at line {line_no}: {rel}")
        previous = row["manifest_sha256"]
        verified.append(row["case_id"])
    return {"ok": True, "count": len(verified), "case_ids": verified,
            "last_manifest_sha256": previous}


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
