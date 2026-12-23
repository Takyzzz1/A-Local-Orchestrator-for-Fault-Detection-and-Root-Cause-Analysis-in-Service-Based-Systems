"""Shared split-v2 IO, artifact checks, and reporting."""
import csv
import json
from datetime import datetime

from build_split_v2 import DATASET, ROOT, RUNS, TEST_END, TZ, counts, family, key, sha

SPLIT=RUNS/"split-v2"
SCOPE="development proxy"


def read(path):
    return json.loads(path.read_bytes())


def write(path,obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")


def csv_write(path,rows):
    if not rows:
        return
    with path.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finish(out,extra=None):
    write(out/"manifest.json",{"scope":SCOPE,"created_at":datetime.now(TZ).isoformat(),
          "parent_split_sha256":sha(SPLIT/"split-manifest.json"),**(extra or {}),
          "files":{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*")) if p.is_file()}})


def status(message):
    with (RUNS/"STATUS.md").open("a",encoding="utf-8") as f:
        f.write(f"- {datetime.now(TZ).isoformat(timespec='seconds')} · {message}\n")


def load_split(name,*,test_session=None):
    if name not in ("train","validation","test-carved"):
        raise ValueError(name)
    if name=="test-carved" and (test_session!=RUNS/"final-test-v1" or not (test_session/"OPENED.json").is_file()):
        raise PermissionError("Test may only be loaded by the Stage D one-shot runner")
    p=SPLIT/f"{name}.jsonl"
    manifest=read(SPLIT/"split-manifest.json")
    blob=p.read_bytes()
    import hashlib
    if hashlib.sha256(blob).hexdigest()!=manifest["files"][p.name]:
        raise ValueError(f"Split hash differs: {p.name}")
    rows=[json.loads(line) for line in blob.splitlines()]
    return [(r["history"],r["proposal"]) for r in rows]


def check_deadline():
    if datetime.now(TZ)>=TEST_END:
        raise TimeoutError("Experiment freeze reached")
