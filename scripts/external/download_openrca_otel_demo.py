#!/usr/bin/env python3
"""Download only OpenRCA 2.0 otel-demo cases to external storage and verify hashes."""
from __future__ import annotations
import concurrent.futures, hashlib, json, os, pathlib, requests, sys, time

REV = "581eba39d0bfd2d397eded6cd7cbe3303255521a"
BASE = "https://huggingface.co"
DEST = pathlib.Path(r"C:\Users\12050\k8s-work\external\openrca2-otel-demo")
MANIFEST_URL = f"{BASE}/datasets/anon-ops/ops-lite/resolve/{REV}/manifest.jsonl"

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def git_blob(path):
    size=path.stat().st_size
    h=hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def fetch_file(item):
    rel=item["path"]
    out=DEST/rel
    out.parent.mkdir(parents=True,exist_ok=True)
    expected_sha=item.get("lfs",{}).get("oid")
    expected_git=item["oid"]
    if out.exists() and out.stat().st_size==item["size"] and ((expected_sha and digest(out)==expected_sha) or (not expected_sha and git_blob(out)==expected_git)):
        return {"path":rel,"bytes":out.stat().st_size,"sha256":digest(out),"status":"already-verified"}
    url=f"{BASE}/datasets/anon-ops/ops-lite/resolve/{REV}/{rel}"
    tmp=out.with_suffix(out.suffix+".part")
    h=hashlib.sha256(); gh=hashlib.sha1(f"blob {item['size']}\0".encode()); n=0
    with requests.get(url,stream=True,timeout=(20,120)) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for b in r.iter_content(1024*1024):
                if b:f.write(b);h.update(b);gh.update(b);n+=len(b)
    if n!=item["size"] or (h.hexdigest()!=expected_sha if expected_sha else gh.hexdigest()!=expected_git):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"hash/size mismatch {rel}: {n}, sha256={h.hexdigest()}, git_blob={gh.hexdigest()}")
    os.replace(tmp,out)
    return {"path":rel,"bytes":n,"sha256":h.hexdigest(),"status":"downloaded"}

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    m=requests.get(MANIFEST_URL,timeout=60);m.raise_for_status()
    records=[json.loads(x) for x in m.text.splitlines() if x.strip()]
    chosen=[r for r in records if r.get("system")=="otel-demo"]
    files=[]
    for c in chosen:
        u=f"{BASE}/api/datasets/anon-ops/ops-lite/tree/{REV}/cases/{c['name']}?recursive=true&expand=true"
        r=requests.get(u,timeout=60);r.raise_for_status()
        files.extend(x for x in r.json() if x.get("type")=="file")
    total=sum(x["size"] for x in files)
    inv={"dataset":"anon-ops/ops-lite","revision":REV,"system":"otel-demo","manifest_cases":chosen,
         "files":[{"path":x["path"],"size":x["size"],"git_blob_oid":x["oid"],"sha256":x.get("lfs",{}).get("oid")} for x in files],
         "expected_bytes":total,"download_status":"in-progress"}
    (DEST/"DOWNLOAD_MANIFEST.json").write_text(json.dumps(inv,indent=2)+"\n",encoding="utf-8")
    print(f"cases={len(chosen)} files={len(files)} bytes={total}",flush=True)
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs=[ex.submit(fetch_file,x) for x in files]
        for f in concurrent.futures.as_completed(futs):
            v=f.result();results.append(v);print(v["status"],v["path"],v["bytes"],flush=True)
    results.sort(key=lambda x:x["path"])
    inv["download_status"]="verified"
    inv["files"]=[{**x,"sha256":next(y["sha256"] for y in results if y["path"]==x["path"]),
                    "status":next(y["status"] for y in results if y["path"]==x["path"])} for x in inv["files"]]
    (DEST/"DOWNLOAD_MANIFEST.json").write_text(json.dumps(inv,indent=2)+"\n",encoding="utf-8")
    print(f"VERIFIED {len(results)} files; {sum(x['bytes'] for x in results)} bytes",flush=True)

if __name__=="__main__":main()
