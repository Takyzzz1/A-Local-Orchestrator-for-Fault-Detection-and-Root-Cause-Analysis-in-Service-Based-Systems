#!/usr/bin/env python3
"""Run only data-only temporal preparation, seal TEST-B labels, and hash output."""
from __future__ import annotations
import csv, hashlib, json, os, shutil
from pathlib import Path

import pyarrow.parquet as pq
from cryptography.fernet import Fernet

REPO=Path(__file__).resolve().parents[2]
OUT=Path(r"C:\Users\12050\k8s-work\unified_v2\testb_gaia_otel_utc8_run2")
EXT=Path(r"C:\Users\12050\k8s-work\external\gaia-micross")
LABEL_DIR=EXT/"testb_seal_utc8_run2"
KEY_SRC=LABEL_DIR/"fernet.key"
KEY_PATH=Path(r"C:\Users\12050\k8s-work\keys\gaia_testb_utc8_run2_fernet.key")
FINAL=OUT/"temporal_snapshots"

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
 return h.hexdigest()

def write_csv(path,fields,rows):
 with path.open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def lowres_group(x):
 good=bool(x["nodes"])
 for width in ("15","30"):
  for side in range(2):
   nframes=len(x["nodes"][0]["missing"][width][side]) if x["nodes"] else 0
   for frame_i in range(nframes):
    if not any(any(v==0 for v in node["missing"][width][side][frame_i]) for node in x["nodes"]):good=False
 return "sufficient_15_30s" if good else "low_resolution"

def main():
 if not OUT.is_dir() or not (KEY_SRC.is_file() or KEY_PATH.is_file()):raise RuntimeError("GAIA staged input or label key missing")
 if not FINAL.is_dir():raise RuntimeError(f"UTC+8 data-only temporal output missing: {FINAL}")
 KEY_PATH.parent.mkdir(parents=True,exist_ok=True)
 if KEY_PATH.exists():
  key=KEY_PATH.read_bytes()
  if KEY_SRC.exists() and KEY_SRC.read_bytes()!=key:raise RuntimeError("Staged and external GAIA TEST-B keys differ")
  if KEY_SRC.exists():KEY_SRC.unlink()
 else:
  key=KEY_SRC.read_bytes()
  KEY_SRC.rename(KEY_PATH)
 try:os.chmod(KEY_PATH,0o600)
 except OSError:pass
 # Reuse the exact data-only temporal output created by the converter; do not
 # rerun feature generation or any model/scoring step during finalization.
 import sys
 sys.path.insert(0,str(REPO/"scripts"))
 import prepare_rcaeval_phase1 as phase1
 scorer_key=(FINAL/"scorer-key").read_bytes()
 cipher=Fernet(key)
 input_tokens=[p.stem for p in LABEL_DIR.glob("*.bin")]
 by_output={phase1.opaque(scorer_key,t):t for t in input_tokens}
 timing=list(csv.DictReader((FINAL/"TIMING_METADATA.csv").open(encoding="utf-8-sig")))
 snapshots={}
 for p in (FINAL/"gnn1-inputs").glob("*.json"):
  x=json.loads(p.read_text(encoding="utf-8"));snapshots[x["case"]]=lowres_group(x)
 observed_edges={}
 for p in (FINAL/"graphs").glob("*.json"):
  x=json.loads(p.read_text(encoding="utf-8"));observed_edges[x["case"]]=len(x.get("edges",[]))
 rows=[];trace_counts=[]
 for r in timing:
  out_token=r["case"]
  input_token=by_output.get(out_token)
  if input_token is None:raise RuntimeError("A snapshot token has no sealed-label token")
  edge_count=observed_edges.get(out_token,0)
  label_path=LABEL_DIR/f"{input_token}.bin"
  payload=json.loads(cipher.decrypt(label_path.read_bytes()))
  payload["snapshot_case_token"]=out_token
  label_path.write_bytes(cipher.encrypt(json.dumps(payload,sort_keys=True).encode()))
  rows.append({"snapshot_case_token":out_token,"system":"MicroSS","source":"GAIA MicroSS",
    "metric_resolution_s":r["metric_resolution_s"],"resolution_group":snapshots[out_token],
    "trace_present":edge_count>0,"observed_interservice_edges":edge_count,"label_status":"sealed-not-read"})
  trace_counts.append(edge_count)
 if len(rows)!=len(input_tokens):raise RuntimeError(f"timing rows {len(rows)} != sealed label rows {len(input_tokens)}")
 fields=list(rows[0]) if rows else ["snapshot_case_token","system","source","metric_resolution_s","resolution_group","trace_present","observed_interservice_edges","label_status"]
 write_csv(OUT/"TESTB_CASE_INDEX.csv",fields,rows)
 cipher_manifest=[{"file":p.name,"sha256":sha(p)} for p in sorted(LABEL_DIR.glob("*.bin"))]
 (OUT/"LABELS_SEALED.json").write_text(json.dumps({"cipher":"Fernet","key_location":str(KEY_PATH),
  "records":len(cipher_manifest),"labels":"root service, fault type, injection time, duration; not included in public index",
  "source":"GAIA MicroSS run records","ciphertext_manifest":cipher_manifest},indent=2)+"\n",encoding="utf-8")
 (OUT/"CONVERSION.json").write_text(json.dumps({"source":"GAIA MicroSS","source_revision":"238a9e24ae0b69e7e05dff112652a3fa62db88fd",
  "role":"TEST-B","cases":len(rows),"cases_with_observed_trace_edge":sum(x>0 for x in trace_counts),"cases_without_observed_trace_edge":sum(x==0 for x in trace_counts),
  "training_or_scoring":False,"mode":"data-only temporal conversion","low_resolution_amendment_sha256":sha(REPO/"data/unified_v2/AMENDMENT_LOWRES.md"),
  "run_time_strings":"naive timestamps parsed as Asia/Shanghai (UTC+8), supported by exact README business-log/token epoch pair; converted to UTC; metric epoch unchanged. Eligibility uses actual per-case metric coverage; no UTC hour-of-day filter",
  "gaia_timezone_amendment_sha256":sha(REPO/"data/unified_v2/AMENDMENT_GAIA_TZ.md"),
  "download_manifest_sha256":sha(EXT/"DOWNLOAD_MANIFEST.json"),"extraction_manifest_sha256":sha(EXT/"extracted_run2/EXTRACTION_MANIFEST.json")},indent=2)+"\n",encoding="utf-8")
 # Remove only generated staging case directories after the final snapshot exists.
 if not (FINAL/"SPEC.sha256").is_file():raise RuntimeError("Final data-only snapshot has no spec hash")
 for p in list(OUT.glob("parquet-gaia-*")):
  resolved=p.resolve();base=OUT.resolve()
  if resolved.parent!=base:raise RuntimeError(f"Unexpected staging path; refusing removal: {resolved}")
  shutil.rmtree(resolved)
 files=[p for p in OUT.rglob("*") if p.is_file() and p.name not in {"TESTB_SEAL.json","TESTB_SEAL.sha256"}]
 manifest={p.relative_to(OUT).as_posix():sha(p) for p in files}
 (OUT/"TESTB_SEAL.json").write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n",encoding="utf-8")
 (OUT/"TESTB_SEAL.sha256").write_text(sha(OUT/"TESTB_SEAL.json")+"\n",encoding="ascii")
 print(json.dumps({"cases":len(rows),"sufficient_15_30s":sum(x["resolution_group"]=="sufficient_15_30s" for x in rows),
   "low_resolution":sum(x["resolution_group"]=="low_resolution" for x in rows),"with_observed_trace_edge":sum(x>0 for x in trace_counts),
   "without_observed_trace_edge":sum(x==0 for x in trace_counts),"seal_sha256":sha(OUT/"TESTB_SEAL.json"),"output":str(OUT)},indent=2),flush=True)

if __name__=="__main__":main()
