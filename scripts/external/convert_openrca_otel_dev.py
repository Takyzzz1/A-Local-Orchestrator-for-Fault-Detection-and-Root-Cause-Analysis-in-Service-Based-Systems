#!/usr/bin/env python3
"""Convert eligible single-fault OpenRCA otel-demo cases into the temporal DEV format."""
from __future__ import annotations
import csv,datetime,hashlib,json,pathlib,shutil,sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO=pathlib.Path(__file__).resolve().parents[2]
RAW=pathlib.Path(r"C:\Users\12050\k8s-work\external\openrca2-otel-demo")
STAGE=pathlib.Path(r"C:\Users\12050\k8s-work\unified_v2\openrca_otel_stage")
OUT=pathlib.Path(r"C:\Users\12050\k8s-work\unified_v2\dev_openrca_otel_run5")
REV="581eba39d0bfd2d397eded6cd7cbe3303255521a"

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def write_csv(path,fields,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with open(path,'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def unix_time(value):
 dt=datetime.datetime.fromisoformat(value.replace('Z','+00:00'))
 if dt.tzinfo is None: raise ValueError('timezone missing')
 return dt.timestamp()

def metrics_wide(folder):
 tables=[]
 for name in ('normal_metrics.parquet','abnormal_metrics.parquet'):
  p=folder/name
  t=pq.read_table(p,columns=['time','metric','value','service_name']).to_pandas()
  t=t[(t.service_name.notna())&(t.service_name.astype(str).str.strip()!='')&t.metric.notna()&t.value.notna()]
  if len(t): tables.append(t)
 d=pd.concat(tables,ignore_index=True)
 d['time']=pd.to_datetime(d['time'],utc=True).astype('int64')/1e9
 d['feature']=d['service_name'].astype(str).str.strip().str.lower()+'_'+d['metric'].astype(str).str.strip().str.lower()
 # Multiple resource identities at the same instant are combined by the median;
 # this only consolidates the source's duplicate rows, it does not interpolate.
 wide=d.pivot_table(index='time',columns='feature',values='value',aggfunc='median',dropna=False).sort_index()
 wide.columns.name=None
 wide.insert(0,'time',wide.index.astype(float))
 return wide.reset_index(drop=True)

def traces_normalized(folder):
 tables=[]
 for name in ('normal_traces.parquet','abnormal_traces.parquet'):
  t=pq.read_table(folder/name,columns=['trace_id','span_id','parent_span_id','span_name','service_name','time','duration']).to_pandas()
  tables.append(t)
 d=pd.concat(tables,ignore_index=True)
 d['startTime']=pd.to_datetime(d['time'],utc=True).astype('int64')//1000
 d['duration']=pd.to_numeric(d['duration'],errors='coerce').fillna(0).astype('float64')/1000.0
 d['traceID']=d['trace_id'].fillna('').astype(str)
 d['spanID']=d['span_id'].fillna('').astype(str)
 d['parentSpanID']=d['parent_span_id'].fillna('').astype(str)
 d['serviceName']=d['service_name'].fillna('').astype(str).str.strip().str.lower()
 d['operationName']=d['span_name'].fillna('').astype(str)
 d=d[['traceID','spanID','parentSpanID','serviceName','operationName','startTime','duration']]
 return d

def main():
 inv=json.loads((RAW/'DOWNLOAD_MANIFEST.json').read_text(encoding='utf-8'))
 if inv['download_status']!='verified': raise RuntimeError('OpenRCA download manifest is not verified')
 for x in inv['files']:
  p=RAW/x['path']
  if sha(p)!=x['sha256']: raise RuntimeError('source hash mismatch: '+x['path'])
 # The immutable root manifest rows are included in DOWNLOAD_MANIFEST.json.
 records=[r for r in inv['manifest_cases'] if r['system']=='otel-demo']
 selected=[]; excluded=[]
 for m in records:
  folder=RAW/'cases'/m['name']
  label=json.loads((folder/'label.json').read_text(encoding='utf-8'))
  inj=json.loads((folder/'injection.json').read_text(encoding='utf-8'))
  env=json.loads((folder/'env.json').read_text(encoding='utf-8'))
  faults=label.get('faults',[])
  reasons=[]
  if int(m.get('n_injected_faults',0))!=1 or len(faults)!=1:
   reasons.append(f"multi-fault: manifest n_injected_faults={m.get('n_injected_faults')}, label fault entries={len(faults)}")
  roots=m.get('root_services') or []
  if len(roots)!=1: reasons.append(f"root ambiguous: manifest root_services count={len(roots)}")
  if len(faults)!=1 or faults[0].get('role')!='required' or not faults[0].get('service'):
   reasons.append('label lacks exactly one required root service')
  start=inj.get('start_time')
  abnormal=env.get('ABNORMAL_START')
  try:
   inj_epoch=unix_time(start); inj_reason=''
  except Exception as e:
   inj_epoch=None;inj_reason=f'injection start_time invalid: {e}'
  try: env_epoch=float(abnormal)
  except Exception: env_epoch=None
  if inj_reason: reasons.append(inj_reason)
  if env_epoch is None: reasons.append('env ABNORMAL_START missing/invalid')
  elif inj_epoch is not None and abs(env_epoch-inj_epoch)>2.0:
   reasons.append(f'injection/env time mismatch {env_epoch-inj_epoch:.3f}s')
  configs=inj.get('engine_config_summary') or inj.get('engine_config') or []
  # Some source versions omit engine_config_summary; the single-fault count and one label are authoritative.
  if int(m.get('n_injected_faults',0))==1 and configs and len(configs)!=1:
   reasons.append(f'injection record has {len(configs)} actions')
  if reasons:
   excluded.append({'case_id':m['name'],'reason':'; '.join(reasons),'n_injected_faults':m.get('n_injected_faults'),
                    'root_services':json.dumps(roots),'chaos_types':json.dumps(m.get('chaos_types',[]))})
   continue
  root=faults[0]['service'].strip().lower()
  if root!=roots[0].strip().lower():
   excluded.append({'case_id':m['name'],'reason':f"manifest root {roots[0]} != label root {root}",'n_injected_faults':1,
                    'root_services':json.dumps(roots),'chaos_types':json.dumps(m.get('chaos_types',[]))});continue
  case_id=m['name']
  selected.append({'case_id':case_id,'root_service':root,'fault_type':faults[0].get('chaos_type',''),
                   't_inj_unix_s':env_epoch,'injection_start_iso':start,'process_applicable':m.get('process_applicable'),
                   'n_service_edges':m.get('n_service_edges'),'source_revision':REV})
 if not selected: raise RuntimeError('No eligible single-fault records')
 if STAGE.exists(): shutil.rmtree(STAGE)
 STAGE.mkdir(parents=True)
 for r in selected:
  p=RAW/'cases'/r['case_id']; inst=STAGE/f"parquet-{r['case_id']}"
  case_dir=inst/'dataset=RE2'/'system=otel-demo'/f"case_id={r['case_id']}"
  case_dir.mkdir(parents=True)
  metrics_wide(p).to_parquet(case_dir/'metrics.parquet',index=False)
  traces_normalized(p).to_parquet(case_dir/'traces.parquet',index=False)
  # Convert raw logs to the shared minimal schema while preserving original message/timestamp.
  logs=[]
  for which in ('normal_logs.parquet','abnormal_logs.parquet'):
   t=pq.read_table(p/which).to_pandas()
   if len(t):logs.append(t)
  if logs:
   d=pd.concat(logs,ignore_index=True)
   if 'service_name' in d.columns:d['container_name']=d['service_name']
   d['timestamp']=pd.to_datetime(d['time'],utc=True).astype('int64')
   d.to_parquet(case_dir/'logs.parquet',index=False)
  record={'dataset':'RE2','system':'otel-demo','case_id':r['case_id'],'inject_time_unix_s':r['t_inj_unix_s'],
          'root_service':r['root_service'],'fault_type':r['fault_type'],'injection_duration_s':300}
  (inst/'validation.json').write_text(json.dumps({'cases':[record]},indent=2)+'\n',encoding='utf-8')
 (STAGE/'documented-edges.csv').write_text('system,src,dst,protocol\notel-demo,,,\n',encoding='utf-8')
 (STAGE/'tt-protocol-evidence.csv').write_text('src,dst,protocol\n',encoding='utf-8')
 registration=STAGE/'data-registration';registration.mkdir()
 (registration/'DATA_ONLY_REGISTRATION.json').write_text(json.dumps({
  'purpose':'OpenRCA otel-demo DEV conversion only; no training or scoring',
  'source_revision':REV,'included_cases':[r['case_id'] for r in selected],
  'excluded_cases':excluded,'low_resolution_policy_sha256':sha(REPO/'data/unified_v2/AMENDMENT_LOWRES.md'),
  'license':'Apache-2.0 per OpenRCA 2.0 dataset card'
 },indent=2)+'\n',encoding='utf-8')
 # Reuse the audited temporal feature constructor; no fitting or scoring is performed.
 sys.path.insert(0,str(REPO/'scripts'))
 import prepare_rcaeval_temporal as temporal
 temporal.run(STAGE, pathlib.Path('.'), OUT, data_only=True)
 write_csv(REPO/'experiments/openrca-dev/CASE_SELECTION.csv',
           ['case_id','status','reason','n_injected_faults','root_services','chaos_types'],
           ([{'case_id':r['case_id'],'status':'included','reason':'exactly one required root; injection start matches abnormal window boundary',
             'n_injected_faults':1,'root_services':r['root_service'],'chaos_types':r['fault_type']} for r in selected]+excluded))
 write_csv(OUT/'DEV_LABELS.csv',['case_id','system','root_service','fault_type','t_inj_unix_s','source_revision'],
           [{'case_id':r['case_id'],'system':'otel-demo','root_service':r['root_service'],'fault_type':r['fault_type'],
             't_inj_unix_s':r['t_inj_unix_s'],'source_revision':REV} for r in selected])
 import prepare_rcaeval_phase1 as phase1
 key=(OUT/'scorer-key').read_bytes()
 token_by_id={r['case_id']:phase1.opaque(key,r['case_id']) for r in selected}
 timing={r['case']:r for r in csv.DictReader(open(OUT/'TIMING_METADATA.csv',encoding='utf-8-sig'))}
 write_csv(OUT/'SOURCE_CASE_INDEX.csv',['case_token','case_id','source','system','root_service','fault_type','metric_resolution_s','label_status'],
           [{'case_token':token_by_id[r['case_id']],'case_id':r['case_id'],'source':'openrca2','system':'otel-demo',
             'root_service':r['root_service'],'fault_type':r['fault_type'],
             'metric_resolution_s':timing[token_by_id[r['case_id']]]['metric_resolution_s'],'label_status':'development-label'} for r in selected])
 (OUT/'CONVERSION.json').write_text(json.dumps({'source':'anon-ops/ops-lite','revision':REV,'system':'otel-demo',
  'included_cases':len(selected),'excluded_cases':len(excluded),'included_case_ids':[r['case_id'] for r in selected],
  'mode':'development-data-conversion-only; no training or scoring','metric_transform':'long OpenRCA metrics pivoted to time × service_metric; duplicate rows median; no interpolation',
  'window':'existing prepare_rcaeval_temporal.py windows; no label/window/channel changes',
  'source_download_manifest_sha256':sha(RAW/'DOWNLOAD_MANIFEST.json')},indent=2)+'\n',encoding='utf-8')
 files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in {'SEAL.json','SEAL.sha256'}]
 seal={p.relative_to(OUT).as_posix():sha(p) for p in files}
 (OUT/'SEAL.json').write_text(json.dumps(seal,sort_keys=True,indent=2)+'\n',encoding='utf-8')
 (OUT/'SEAL.sha256').write_text(sha(OUT/'SEAL.json')+'\n',encoding='ascii')
 print(json.dumps({'included':len(selected),'excluded':len(excluded),'output':str(OUT),'included_ids':[r['case_id'] for r in selected],
                   'excluded':excluded},indent=2),flush=True)

if __name__=='__main__':main()
