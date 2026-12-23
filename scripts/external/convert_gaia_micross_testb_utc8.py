#!/usr/bin/env python3
"""Prepare GAIA MicroSS TEST-B snapshots and seal labels; never fit/score models."""
from __future__ import annotations
import bisect, csv, datetime as dt, hashlib, json, math, os, re, statistics
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from cryptography.fernet import Fernet

REPO=Path(__file__).resolve().parents[2]
EXT=Path(r"C:\Users\12050\k8s-work\external\gaia-micross")
RAW=EXT/"extracted_run2"/"MicroSS"
OUT=Path(r"C:\Users\12050\k8s-work\unified_v2\testb_gaia_otel_utc8_run2")
SEAL_DIR=EXT/"testb_seal_utc8_run2"
SERVICES=("dbservice1","dbservice2","logservice1","logservice2","mobservice1","mobservice2",
          "redisservice1","redisservice2","webservice1","webservice2","zookeeper","redis","system")
EVENT_RE=re.compile(r"\[(?P<fault>[^\]]+)\].*?start at (?P<start>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) and lasts (?P<duration>\d+) seconds",re.I)
CHANNEL_KEYS=(("error",("error","drop")),("duration",("latency","duration","response-time")),
              ("rate",("request","workload","throughput")),("cpu",("cpu",)),
              ("memory",("memory","mem")),("disk",("disk","fs-","blkio")),
              ("network",("network","socket","bandwidth")))

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def channel(name):
 n=name.lower()
 for c,keys in CHANNEL_KEYS:
  if any(k in n for k in keys):return c
 return None

def epoch_naive_shanghai_utc(s):
 # GAIA MicroSS wall-clock strings are UTC+8; metric epochs remain UTC.
 local=dt.datetime.strptime(s,"%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=dt.timezone(dt.timedelta(hours=8)))
 return local.astimezone(dt.timezone.utc).timestamp()

def events_from_run():
 events=[]
 for p in sorted((RAW/"run/run").glob("run_table_*.csv")):
  with p.open(newline="",encoding="utf-8-sig") as f:
   for row in csv.DictReader(f):
    m=EVENT_RE.search(row.get("message", ""))
    if not m: continue
    t=epoch_naive_shanghai_utc(m.group("start")); dur=int(m.group("duration"))
    events.append({"source_record":f"{p.name}:{len(events)+1}","root":row["service"].strip(),
       "fault":m.group("fault").strip(),"t":t,"duration":dur,"source":p.name})
 return sorted(events,key=lambda x:x["t"])

def single_fault_events(events):
 good=[]; dropped=Counter()
 for i,e in enumerate(events):
  a=e["t"]-180; b=e["t"]+60
  if any(j!=i and x["t"]<b and x["t"]+x["duration"]>a for j,x in enumerate(events)):
   dropped["another injection active in [-180,+60) window"]+=1;continue
  # Eligibility is determined from actual per-case metric coverage below;
  # do not filter cases by clock hour.
  good.append(e)
 return good,dropped

def build_cases():
 if OUT.exists():raise RuntimeError(f"Refusing to overwrite {OUT}")
 if not (RAW/"run/run/run_table_2021-07.csv").is_file():raise RuntimeError("GAIA extraction absent")
 extract_manifest=EXT/"extracted_run2/EXTRACTION_MANIFEST.json"
 if not extract_manifest.is_file():raise RuntimeError("extraction manifest absent")
 ex=json.loads(extract_manifest.read_text(encoding="utf-8"))
 if ex.get("status")!="extracted-and-hash-verified":raise RuntimeError("extraction not verified")
 ev_all=events_from_run(); candidates,overlap_drops=single_fault_events(ev_all)
 # No source labels enter public snapshot metadata. Use opaque tokens.
 OUT.mkdir(parents=True)
 SEAL_DIR.mkdir(parents=True,exist_ok=True)
 key_path=SEAL_DIR/"fernet.key"
 key=key_path.read_bytes() if key_path.exists() else Fernet.generate_key()
 if not key_path.exists():
  key_path.write_bytes(key)
  try:os.chmod(key_path,0o600)
  except OSError:pass
 cipher=Fernet(key)
 rows_by_event=[defaultdict(dict) for _ in candidates]
 minmax=[[math.inf,-math.inf] for _ in candidates]
 # Keep one minute of source padding around the analysis range so the raw
 # capture bounds can be checked without requiring a sample at an exact edge.
 left=[x["t"]-240 for x in candidates]; right=[x["t"]+120 for x in candidates]
 # Stream all recognized metric series once; preserve raw numeric series as separate columns.
 metric_root=RAW/"metric/metric"
 files=sorted(metric_root.glob("*.csv")); selected_files=0; rows_seen=0; rows_kept=0
 for p in files:
  name=p.name
  mt=re.search(r"_(2021-\d\d-\d\d)_(2021-\d\d-\d\d)\.csv$",name)
  if not mt:continue
  date_pos=mt.start()
  prefix=name[:date_pos]
  service=next((s for s in SERVICES if prefix.startswith(s+"_")),None)
  if not service:continue
  rem=prefix[len(service)+1:]
  if "_" not in rem:continue
  host,metric=rem.split("_",1)
  ch=channel(metric)
  if ch is None:continue
  feature=f"{service}_{host}_{metric}"
  selected_files+=1
  try:
   with p.open(newline="",encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
     rows_seen+=1
     try:t=float(row["timestamp"])/1000.0; value=float(row["value"])
     except (ValueError,KeyError,TypeError):continue
     if not math.isfinite(t) or not math.isfinite(value):continue
     ix=bisect.bisect_right(left,t)-1
     if ix<0 or t>right[ix]:continue
     # Event windows are non-overlapping due to the active-injection filter.
     rows_by_event[ix][t][feature]=value
     minmax[ix][0]=min(minmax[ix][0],t);minmax[ix][1]=max(minmax[ix][1],t)
     rows_kept+=1
  except UnicodeDecodeError as e:raise RuntimeError(f"CSV encoding error: {p.name}: {e}")
 print(json.dumps({"recognized_metric_files":selected_files,"source_metric_rows_scanned":rows_seen,
   "candidate_windows":len(candidates),"metric_rows_in_windows":rows_kept},indent=2),flush=True)
 retained=[]; reject_no_window=0
 for i,e in enumerate(candidates):
  t0,t1=minmax[i]
  if t0>e["t"]-180 or t1<e["t"]+60:
   reject_no_window+=1;continue
  token=hashlib.sha256(key+b"|"+f"{e['source']}|{e['root']}|{e['fault']}|{e['t']:.6f}".encode()).hexdigest()[:24]
  folder=OUT/f"parquet-gaia-{token}"/"dataset=RE2"/"system=MicroSS"/f"case_id={token}"
  folder.mkdir(parents=True)
  recs=[]
  for t,values in sorted(rows_by_event[i].items()):recs.append({"time":t,**values})
  table=pa.Table.from_pylist(recs)
  pq.write_table(table,folder/"metrics.parquet",compression="zstd")
  # Blank trace schema is replaced below by the trace scan; this keeps downstream shape explicit.
  trace_schema=pa.schema([("traceID",pa.string()),("spanID",pa.string()),("parentSpanID",pa.string()),
    ("serviceName",pa.string()),("operationName",pa.string()),("startTime",pa.int64()),("duration",pa.float64())])
  pq.write_table(pa.Table.from_pylist([],schema=trace_schema),folder/"traces.parquet",compression="zstd")
  case_dir=folder
  # Injection/root/fault are encrypted; public validation contains only opaque token and time for preprocessing.
  label={"case_token":token,"system":"MicroSS","root_service":e["root"],"fault_type":e["fault"],
         "inject_time_unix_s":e["t"],"duration_s":e["duration"],"source_record":e["source_record"]}
  (SEAL_DIR/f"{token}.bin").write_bytes(cipher.encrypt(json.dumps(label,sort_keys=True).encode()))
  inst=folder.parents[2]
  (inst/"validation.json").write_text(json.dumps({"cases":[{"dataset":"RE2","system":"MicroSS","case_id":token,
      "inject_time_unix_s":e["t"],"injection_duration_seconds":e["duration"]}]},indent=2)+"\n",encoding="utf-8")
  retained.append({"token":token,"index":i,"event":e,"folder":folder,"inst":inst})
 incomplete_examples=[]
 for i,e in enumerate(candidates):
  if minmax[i][0]>e["t"]-180 or minmax[i][1]<e["t"]+60:
   incomplete_examples.append({"observed_start_offset_s":None if minmax[i][0]==math.inf else round(minmax[i][0]-e["t"],3),
     "observed_end_offset_s":None if minmax[i][1]==-math.inf else round(minmax[i][1]-e["t"],3)})
   if len(incomplete_examples)>=3:break
 print(f"retained metric-window cases: {len(retained)}; rejected incomplete range: {reject_no_window}; examples={incomplete_examples}",flush=True)
 # Pull only the selected ±180/+60s spans from the authorized trace archive; labels stay encrypted.
 windows=sorted([(x["event"]["t"]-180,x["event"]["t"]+60,j) for j,x in enumerate(retained)])
 wstarts=[x[0] for x in windows]; trace_counts=[0]*len(retained)
 traces_root=RAW/"trace/trace"
 from contextlib import ExitStack
 with ExitStack() as stack:
  handles={j:stack.enter_context((x["folder"]/"_trace_rows.jsonl").open("w",encoding="utf-8")) for j,x in enumerate(retained)}
  for p in sorted(traces_root.glob("trace_table_*.csv")):
   with p.open(newline="",encoding="utf-8-sig") as f:
    reader=csv.DictReader(f)
    for row in reader:
     try:t=epoch_naive_shanghai_utc(row["start_time"])
     except Exception:continue
     k=bisect.bisect_right(wstarts,t)-1
     if k<0:continue
     a,b,j=windows[k]
     if t<a or t>=b:continue
     if not (row.get("trace_id") and row.get("span_id") and row.get("service_name")):continue
     start_us=int(round(t*1_000_000))
     try:end_us=int(round(epoch_naive_shanghai_utc(row["end_time"])*1_000_000)); duration=max(0,end_us-start_us)
     except Exception:duration=0
     rec={"traceID":str(row["trace_id"]),"spanID":str(row["span_id"]),"parentSpanID":str(row.get("parent_id") or ""),
          "serviceName":str(row["service_name"]).strip().lower(),"operationName":str(row.get("url") or row.get("message") or ""),
          "startTime":start_us,"duration":float(duration)}
     handles[j].write(json.dumps(rec,separators=(",",":"))+"\n")
     trace_counts[j]+=1
 # Materialize each case's trace file into Parquet, then remove the staging JSONL.
 for j,case in enumerate(retained):
  p=case["folder"]/"_trace_rows.jsonl"
  if p.exists():
   data=[json.loads(line) for line in p.open(encoding="utf-8")]
   pq.write_table(pa.Table.from_pylist(data),case["folder"]/"traces.parquet",compression="zstd")
   p.unlink()
 # Produce anonymous staging config and build exact temporal snapshots in data-only mode.
 (OUT/"documented-edges.csv").write_text("system,src,dst,protocol\n",encoding="utf-8")
 (OUT/"tt-protocol-evidence.csv").write_text("src,dst,protocol\n",encoding="utf-8")
 reg=OUT/"data-registration";reg.mkdir()
 (reg/"DATA_ONLY_REGISTRATION.json").write_text(json.dumps({"purpose":"GAIA MicroSS TEST-B temporal conversion only",
   "training_or_scoring":False,"labels":"encrypted separately; no root/fault label in snapshot validation",
   "source_revision":ex.get("source_revision"),"low_resolution_amendment_sha256":sha(REPO/"data/unified_v2/AMENDMENT_LOWRES.md"),
   "gaia_timezone_amendment_sha256":sha(REPO/"data/unified_v2/AMENDMENT_GAIA_TZ.md"),
   "naive_string_timezone":"Asia/Shanghai (UTC+8), converted to UTC epoch; metric epoch values unchanged",
   "case_count":len(retained)},indent=2)+"\n",encoding="utf-8")
 sys_path=str(REPO/"scripts")
 import sys
 sys.path.insert(0,sys_path)
 import prepare_rcaeval_temporal as temporal
 temporal.run(OUT,Path("."),OUT/"temporal_snapshots",data_only=True)
 # Public index deliberately excludes injection time, root, fault, and source event text.
 index=[]
 timing={r["case"]:r for r in csv.DictReader((OUT/"temporal_snapshots/TIMING_METADATA.csv").open(encoding="utf-8-sig"))}
 import prepare_rcaeval_phase1 as phase1
 scorer_key=(OUT/"temporal_snapshots/scorer-key").read_bytes()
 out_token_to_input={phase1.opaque(scorer_key,x["token"]):x["token"] for x in retained}
 for r in csv.DictReader((OUT/"temporal_snapshots/TIMING_METADATA.csv").open(encoding="utf-8-sig")):
  tok=r["case"]; input_token=out_token_to_input[tok]
  idx=next(j for j,x in enumerate(retained) if x["token"]==input_token)
  index.append({"case_token":input_token,"system":"MicroSS","source":"GAIA","metric_resolution_s":r["metric_resolution_s"],
    "trace_rows_in_window":trace_counts[idx],
    "label_status":"sealed-not-read"})
 def write_csv(path,fields,rows):
  with path.open("w",newline="",encoding="utf-8") as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 write_csv(OUT/"TESTB_CASE_INDEX.csv",list(index[0]) if index else ["case_token","system","source","metric_resolution_s","trace_rows_in_window","label_status"],index)
 sealed_manifest=[]
 for p in sorted(SEAL_DIR.glob("*.bin")):
  sealed_manifest.append({"file":p.name,"sha256":sha(p)})
 (OUT/"LABELS_SEALED.json").write_text(json.dumps({"cipher":"Fernet","key_location":str(key_path),
   "labels":"root service, fault type, injection time, duration, source record","records":len(retained),
   "ciphertext_manifest":sealed_manifest},indent=2)+"\n",encoding="utf-8")
 # The temporary raw slice has absolute injection times in validation.json. The
 # durable conversion is the anonymous temporal snapshot and sealed labels only.
 import shutil
 for p in OUT.glob("parquet-gaia-*"):shutil.rmtree(p)
 # Hash all public converted files, plus snapshots; exclude the seal file itself.
 allfiles=[p for p in OUT.rglob("*") if p.is_file() and p.name not in {"TESTB_SEAL.json","TESTB_SEAL.sha256"}]
 seal={p.relative_to(OUT).as_posix():sha(p) for p in allfiles}
 (OUT/"TESTB_SEAL.json").write_text(json.dumps(seal,sort_keys=True,indent=2)+"\n",encoding="utf-8")
 (OUT/"TESTB_SEAL.sha256").write_text((sha(OUT/"TESTB_SEAL.json")+"\n"),encoding="ascii")
 print(json.dumps({"source_events":len(ev_all),"single_fault_candidates":len(candidates),"overlap_excluded":sum(overlap_drops.values()),
  "metric_window_retained":len(retained),"metric_range_excluded":reject_no_window,"trace_cases_nonempty":sum(x>0 for x in trace_counts),
  "trace_rows":sum(trace_counts),"output":str(OUT),"seal_sha256":sha(OUT/"TESTB_SEAL.json")},indent=2),flush=True)

if __name__=="__main__":build_cases()
