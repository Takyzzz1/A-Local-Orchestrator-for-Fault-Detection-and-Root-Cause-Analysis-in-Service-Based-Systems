"""Age sealing helpers. Only the scorer API decrypts labels."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def seal_label(label: dict[str, Any], output: Path, recipient: str,
               age_exe: str = "age") -> dict[str, Any]:
    payload = (json.dumps(label, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Capture age output directly; the runner never opens the ciphertext file.
    result = subprocess.run([age_exe, "-r", recipient], input=payload,
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError("age encryption failed")
    output.write_bytes(result.stdout)
    digest = hashlib.sha256(result.stdout).hexdigest()
    return {"path": str(output), "ciphertext_sha256": digest, "plaintext_sha256": sha256_bytes(payload)}


def scorer_decrypt(label_path: Path, expected_ciphertext_sha256: str,
                   secret_key_path: Path, audit_path: Path,
                   age_exe: str = "age") -> dict[str, Any]:
    """The sole supported decryption entry point; hash gate runs before age."""
    raw = label_path.read_bytes()
    actual = sha256_bytes(raw)
    if actual != expected_ciphertext_sha256:
        raise ValueError("sealed label SHA-256 mismatch; decryption refused")
    result = subprocess.run([age_exe, "-d", "-i", str(secret_key_path), str(label_path)],
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError("age decryption failed")
    data = json.loads(result.stdout.decode("utf-8"))
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "scorer_decrypt", "path": label_path.name,
                                 "ciphertext_sha256": actual, "at": time.time()}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return data
