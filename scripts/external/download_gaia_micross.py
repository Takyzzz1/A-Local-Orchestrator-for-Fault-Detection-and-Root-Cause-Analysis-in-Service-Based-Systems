#!/usr/bin/env python3
"""Download authorized GAIA MicroSS metric/trace/run archives and verify Git blob IDs."""
from __future__ import annotations
import concurrent.futures,csv,hashlib,json,os,pathlib,requests,time

REPO=pathlib.Path(__file__).resolve().parents[2]
INVENTORY=REPO/"data/unified_v2/GAIA_MICROSS_FILE_SIZES.csv"
DEST=pathlib.Path(r"C:\Users\12050\k8s-work\external\gaia-micross")
OWNER_REPO="CloudWise-OpenSource/GAIA-DataSet"
ALLOWED={"metric","trace","run"}

def hash_git_blob(path):
    size=path.stat().st_size; h=hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()

def fetch(row):
    rel=row["path"]; expected_size=int(row["size_bytes"]); expected=row["git_blob_sha1"]
    out=DEST/pathlib.PurePosixPath(rel);out.parent.mkdir(parents=True,exist_ok=True)
    if out.is_file() and out.stat().st_size==expected_size and hash_git_blob(out)==expected:
        return {"path":rel,"size":expected_size,"git_blob_sha1":expected,"sha256":sha256(out),"status":"already-verified"}
    tmp=out.with_suffix(out.suffix+".part"); tmp.unlink(missing_ok=True)
    url=f"https://raw.githubusercontent.com/{OWNER_REPO}/{row['revision']}/{rel}"
    last=None
    for attempt in range(4):
        try:
            h=hashlib.sha1(f"blob {expected_size}\0".encode());n=0
            with requests.get(url,stream=True,timeout=(30,240)) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for b in r.iter_content(4*1024*1024):
                        if b:f.write(b);h.update(b);n+=len(b)
            if n!=expected_size or h.hexdigest()!=expected:
                raise RuntimeError(f"verify failed size={n}/{expected_size} gitblob={h.hexdigest()}/{expected}")
            os.replace(tmp,out)
            return {"path":rel,"size":n,"git_blob_sha1":h.hexdigest(),"sha256":sha256(out),"status":"downloaded"}
        except Exception as e:
            last=str(e);tmp.unlink(missing_ok=True);time.sleep(2**attempt)
    raise RuntimeError(f"{rel}: {last}")

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    with INVENTORY.open(newline="",encoding="utf-8-sig") as f: all_rows=list(csv.DictReader(f))
    rows=[x for x in all_rows if x["category"] in ALLOWED]
    expected=sum(int(x["size_bytes"]) for x in rows)
    manifest={"source":OWNER_REPO,"revision":rows[0]["revision"],"selection":"MicroSS metric + trace + run only",
              "expected_bytes":expected,"expected_gib":expected/1024**3,"status":"downloading","files":[]}
    (DEST/"DOWNLOAD_MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(f"files={len(rows)} bytes={expected} GiB={expected/1024**3:.3f}",flush=True)
    result=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs=[ex.submit(fetch,x) for x in rows]
        for f in concurrent.futures.as_completed(futs):
            x=f.result();result.append(x);print(x["status"],x["path"],x["size"],flush=True)
    result.sort(key=lambda x:x["path"])
    manifest["files"]=result;manifest["status"]="verified"
    (DEST/"DOWNLOAD_MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(f"VERIFIED files={len(result)} bytes={sum(x['size'] for x in result)}",flush=True)

if __name__=="__main__":main()
