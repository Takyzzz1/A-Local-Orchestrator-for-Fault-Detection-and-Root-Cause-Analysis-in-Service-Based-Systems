"""Label-free raw telemetry adapter for the locked FREEZE-v1 Workbench builder.

Reads only whitelisted case/system/inject_time fields from indexes/catalogs. It does
not open label/sealed-target files. Source telemetry is converted through the existing
snapshot_from_telemetry implementation; no model fitting or scoring is performed.
"""
from __future__ import annotations
import csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
UNIFIED=Path(r'C:\Users\12050\k8s-work\unified_v2')
TESTB_GAIA=UNIFIED/'testb_gaia_otel_utc8_run1'
OTEL_ROOT=UNIFIED/'openrca_otel_stage'
OUT=ROOT/'runs'/'external-eval-v1'/'raw-conversion-20261216-amended'
MAP_MD=ROOT/'experiments/external-eval/METRIC_MAPPING_EXTERNAL_V1.md'
MAP_CSV=ROOT/'experiments/external-eval/METRIC_MAPPING_EXTERNAL_V1.csv'
PREREG=ROOT/'experiments/external-eval/PREREG_EVAL_V1_EXTERNAL.md'
FREEZE=ROOT/'experiments/logrca-product-freeze-20261209/FREEZE.json'
INDEX_A=ROOT/'data/unified_v2/TEST_A_INDEX.csv'
INDEX_B=ROOT/'data/unified_v2/TEST_B_INDEX.csv'
CATALOG=UNIFIED/'index'/'cases.csv'
ALLOW={'inject_time','inject_time_unix_s','timezone','case_id','system','telemetry_path'}


def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def whitelist_csv(path:Path,keys:tuple[str,...])->list[dict[str,str]]:
 """Only return named safe columns; never retain any other CSV field."""
 if not set(keys)<=ALLOW:raise ValueError('non-whitelisted metadata field requested')
 with path.open(encoding='utf-8-sig',newline='') as f:
  r=csv.reader(f); header=next(r); idx={k:header.index(k) for k in keys}
  out=[]
  for row in r:
   out.append({k:row[i] if i<len(row) else '' for k,i in idx.items()})
 return out

def manifest_matches()->None:
 side=PREREG.with_suffix('.md.sha256')
 if not side.is_file() or sha(PREREG)!=side.read_text(encoding='ascii').split()[0]:raise RuntimeError('prereg SHA mismatch')
 for p in (MAP_MD,MAP_CSV,FREEZE,INDEX_A,INDEX_B):
  if not p.is_file():raise RuntimeError('required frozen input missing: '+p.name)
 if sha(FREEZE)!='83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5':raise RuntimeError('FREEZE v1 hash mismatch')
 if sha(INDEX_A)!='5a170d2e120500e030a28ccd2b05f1534b25ed6393de39ef5e9c20d24f5ace5e':raise RuntimeError('TEST-A index hash mismatch')
 if sha(INDEX_B)!='180983419e8a20d8a51e6d470e7b57e492216b09cce37e57d499e56a5d5e5617':raise RuntimeError('TEST-B index hash mismatch')

def indexes()->dict[str,list[dict[str,str]]]:
 return {'test-a':whitelist_csv(INDEX_A,('case_id','system')),
         'test-b':whitelist_csv(INDEX_B,('case_id','system'))}

def injection_catalog()->dict[str,tuple[str,float]]:
 rows=whitelist_csv(CATALOG,('case_id','system','inject_time_unix_s'))
 out={}
 for r in rows:
  cid=r['case_id']
  if not cid.startswith('nezha_'):continue
  try:t=float(r['inject_time_unix_s'])
  except (TypeError,ValueError):continue
  if math.isfinite(t):out[cid]=(r['system'],t)
 return out

def channel(metric:str)->str|None:
 # Exact classifier used by the frozen temporal pipeline.
 from prepare_rcaeval_phase1 import kind
 return kind(metric)

def compatible(metric:str,ch:str)->bool:
 m=metric.casefold().replace('-','_')
 if ch=='duration':return any(x in m for x in ('_s','_ms','_us','second','millisecond','microsecond'))
 if ch=='rate':return any(x in m for x in ('request','workload','throughput','ops'))
 if ch=='error':return any(x in m for x in ('error','failure','drop'))
 if ch=='cpu':return 'cpu' in m and any(x in m for x in ('usage','utilization','rate','time'))
 if ch=='memory':return any(x in m for x in ('memory','mem')) and any(x in m for x in ('usage','working','rss','byte','rate','mi','mb','gb','utilization'))
 if ch=='disk':return any(x in m for x in ('disk','fs_','blkio')) and any(x in m for x in ('usage','byte','read','write','ops','rate','latency','utilization'))
 if ch=='network':return any(x in m for x in ('network','socket','bandwidth')) and any(x in m for x in ('byte','packet','rate','usage','error','drop','throughput'))
 return False

def metric_rows_wide(path:Path,inject:float)->tuple[list[dict],list[float],list[str]]:
 pf=pq.ParquetFile(path); names=pf.schema_arrow.names
 if 'time' not in names:raise ValueError('metric parquet has no time axis')
 metric_cols=[]
 for col in names:
  if col=='time':continue
  service,sep,metric=col.partition('_')
  ch=channel(metric) if sep else None
  if not ch or not compatible(metric,ch):continue
  if service.startswith(('gke-','worker-','k8s-')):continue
  metric_cols.append((col,service,metric))
 if not metric_cols:raise ValueError('no metrics pass common name+unit mapping')
 table=pq.read_table(path,columns=['time']+[x[0] for x in metric_cols],filters=[('time','>=',inject-180),('time','<',inject+60)])
 times=np.asarray(table['time'].to_numpy(),dtype=float)
 rows=[]
 for col,service,metric in metric_cols:
  vals=np.asarray(table[col].to_numpy(),dtype=float)
  for t,v in zip(times,vals):
   if math.isfinite(t) and math.isfinite(v):rows.append({'service':service,'metric':metric,'time':float(t),'value':float(v)})
 return rows, sorted(set(float(x) for x in times if math.isfinite(x))), [x[1] for x in metric_cols]

def spans_dependencies(path:Path|None,inject:float,names:set[str])->tuple[list[dict],int]:
 if path is None or not path.is_file():return [],0
 pf=pq.ParquetFile(path); cols=set(pf.schema_arrow.names)
 need={'traceID','spanID','parentSpanID','serviceName','startTime'}
 if not need<=cols:raise ValueError('trace schema missing parent/service/time fields')
 tab=pq.read_table(path,columns=sorted(need))
 records=tab.to_pylist(); spans={}; pre_injection_span_count=0
 for r in records:
  sid=str(r.get('spanID') or ''); tid=str(r.get('traceID') or '')
  svc=str(r.get('serviceName') or '')
  try: stamp=float(r['startTime'])
  except (TypeError,ValueError):continue
  if stamp>1e14:stamp/=1e6
  elif stamp>1e11:stamp/=1e3
  if sid and tid:
   spans[(tid,sid)]=(svc,stamp)
   if stamp<inject:pre_injection_span_count+=1
 edges=set()
 for r in records:
  parent=str(r.get('parentSpanID') or '')
  if not parent:continue
  tid=str(r.get('traceID') or '')
  ps=spans.get((tid,parent)); cs=spans.get((tid,str(r.get('spanID') or '')))
  if not ps or not cs:continue
  caller,pt=ps; callee,ct=cs
  if ct<inject and caller in names and callee in names and caller!=callee:
   edges.add((caller,callee,ct))
 return [{'caller':a,'callee':b,'time':t,'protocol':'unknown'} for a,b,t in sorted(edges)],pre_injection_span_count

def resolution_group(metric_rows:list[dict],inject:float)->tuple[float|None,str]:
 time=np.sort(np.unique(np.asarray([r['time'] for r in metric_rows if inject-180<=r['time']<inject+60],dtype=float)))
 cadence=float(np.median(np.diff(time))) if len(time)>1 else None
 complete=True
 for width in (15,30):
  for begin in (-60,0):
   for frame in range(60//width):
    lo=inject+begin+frame*width; hi=lo+width
    if not any(lo<=r['time']<hi for r in metric_rows):complete=False
 return cadence,'sufficient_15_30s' if complete else 'low_resolution'

def main()->None:
 manifest_matches()
 if OUT.exists():raise SystemExit(f'output already exists; refusing overwrite: {OUT}')
 sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
 from logrca.workbench_telemetry import snapshot_from_telemetry
 from logrca import prompt_d
 from prepare_rcaeval_phase1 import kind
 inds=indexes(); catalog=injection_catalog(); freeze=prompt_d.config()
 whitelist_path=ROOT/'runs'/'external-eval-v1'/'metadata-whitelist-v2'/'inject_time_whitelist.json'
 whitelist=json.loads(whitelist_path.read_text(encoding='utf-8'))
 time_by_token={r['case_token']:(r['system'],float(r['inject_time_unix_s'])) for r in whitelist['records']}
 root_bundle=prompt_d.checkpoint(freeze,'GNN-root.joblib')['checkpoint']
 fault_bundle=prompt_d.checkpoint(freeze,'GNN-fault.joblib')['checkpoint']
 root_width=root_bundle['feature_width']-32-3-root_bundle['projection'].n_components
 fault_width=fault_bundle['rf'].n_features_in_//2
 out_rows=[]; convert_count={'nezha':0,'gaia':0,'otel-demo':0}; dry=[]
 for dataset,rows in inds.items():
  for row in rows:
   cid=row['case_id']; system=row['system']; src='nezha' if dataset=='test-a' else ('gaia' if system=='MicroSS' else 'otel-demo')
   token=hashlib.sha256(cid.encode()).hexdigest()[:20]
   flagged=(src=='otel-demo')
   entry={'case_token':token,'dataset':dataset,'system':system,'source':src,'status':'missing_telemetry',
          'reason':None,'prior_label_exposure':flagged,'snapshot':None,'snapshot_sha256':None,'n_candidates':None,
          'metric_resolution_s':None,'resolution_group':'unspecified','has_trace':None}
   try:
    if src=='nezha':
     cat=catalog.get(cid)
     if not cat:raise ValueError('no whitelisted catalog injection time')
     cat_system,inject=cat
     if cat_system!=system:raise ValueError('catalog/index system mismatch')
     metrics=UNIFIED/'parquet_cache_v2'/('nezha_OB' if system=='OB' else 'nezha_TT')/'metrics.parquet'
     traces=metrics.with_name('traces.parquet')
    elif src=='gaia':
     pair=time_by_token.get(token); inject=pair[1] if pair and pair[0]==system else None
     base=TESTB_GAIA/f'parquet-gaia-{cid}'/'dataset=RE2'/f'system={system}'/f'case_id={cid}'
     metrics=base/'metrics.parquet'; traces=base/'traces.parquet'
     if not metrics.is_file():raise ValueError('raw per-case metrics snapshot absent in normalized source tree; prepared feature JSON is not raw telemetry')
     if inject is None:raise ValueError('no whitelisted inject_time available')
    else:
     pair=time_by_token.get(token); inject=pair[1] if pair and pair[0]==system else None
     matches=list(OTEL_ROOT.glob(f'parquet-{cid}/dataset=RE2/system={system}/case_id={cid}'))
     base=matches[0] if matches else None
     metrics=(base/'metrics.parquet') if base else None; traces=(base/'traces.parquet') if base else None
     if not metrics or not metrics.is_file():raise ValueError('raw per-case metrics snapshot absent')
     if inject is None:raise ValueError('no whitelisted inject_time available from approved metadata fields')
    if not metrics.is_file():raise ValueError('normalized metric parquet absent')
    metric_rows,times,names_list=metric_rows_wide(metrics,inject)
    if not times or times[0]>inject-180 or times[-1]<inject+60-1e-6:
     raise ValueError('telemetry does not cover the registered [-180,+60) window')
    names=set(names_list)
    deps,pre_injection_spans=spans_dependencies(traces if traces.is_file() else None,inject,names)
    doc=snapshot_from_telemetry({'case':cid,'observation_start':inject,'metrics':metric_rows,'dependencies':deps,
       'manifest':{n:{'image':[],'port':[],'env':[],'depends_on':[],'links':[]} for n in sorted(names)}})
    doc.pop('diagnostic_evidence',None)
    doc['case_id']=cid; doc['system']=system; doc['source']=src
    doc['n_candidates']=len(doc['names']); doc['candidate_scope']='application_services_v1'
    doc['has_trace']=bool(traces.is_file() and pre_injection_spans>0)
    cadence,resgroup=resolution_group(metric_rows,inject); doc['metric_resolution_s']=cadence
    doc['resolution_group']=resgroup
    doc['prior_label_exposure']=False
    n=len(doc['names'])
    prompt_d.validate(doc)
    prompt_d.view(doc,'root',(n,root_width)); prompt_d.view(doc,'fault',(2,n,fault_width))
    prompt_d.view(doc,'old_root',(n,root_bundle['rf'].n_features_in_)); prompt_d.view(doc,'max_z',(n,))
    snapshot_name=f'{token}.json'; target=OUT/dataset/snapshot_name; target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(doc,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf-8')
    entry.update(status='ok',reason=None,snapshot=f'{dataset}/{snapshot_name}',snapshot_sha256=sha(target),
                 n_candidates=n,metric_resolution_s=cadence,resolution_group=resgroup,has_trace=doc['has_trace'])
    convert_count[src]+=1
    if sum(1 for x in dry if x['source']==src)<3:
     result=prompt_d.analyze(doc,method='p1')
     dry.append({'case_token':token,'source':src,'schema_ok':True,
       'stages':{k:v.get('status','ok') for k,v in result.get('stages',{}).items()},
       'cpu_seconds':result.get('cpu_seconds')})
   except Exception as e:
    entry['reason']=f'{type(e).__name__}: {e}'
   out_rows.append(entry)
 OUT.mkdir(parents=True,exist_ok=True)
 manifest={'schema':'external-v1-raw-conversion-v1','created_local':'2026-12-16 Asia/Saigon',
  'freeze_sha256':sha(FREEZE),'prereg_sha256':sha(PREREG),'mapping_md_sha256':sha(MAP_MD),'mapping_csv_sha256':sha(MAP_CSV),
  'test_a_index_sha256':sha(INDEX_A),'test_b_index_sha256':sha(INDEX_B),
  'labels_opened':False,'sealed_targets_opened':False,'whitelist_fields_used':['case_id','system','inject_time_unix_s'],
  'test_b_primary_system':'MicroSS','otel_demo_status':'descriptive-only; prior_label_exposure=true; excluded from test-b primary',
  'cases':out_rows,'dry_inference_no_scores':dry}
 mp=OUT/'CONVERSION_MANIFEST.json';mp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 msha=sha(mp);(OUT/'CONVERSION_MANIFEST.json.sha256').write_text(f'{msha}  CONVERSION_MANIFEST.json\n',encoding='ascii')
 summary={'test_a_total':len(inds['test-a']),'test_b_total':len(inds['test-b']),
   'converted_by_source':convert_count,'missing_by_source':{},'dry_inference_cases':{}}
 for e in out_rows:
  slot=summary['missing_by_source'].setdefault(e['source'],{'total':0,'missing_telemetry':0,'reasons':{}});slot['total']+=1
  if e['status']!='ok':
   slot['missing_telemetry']+=1; reason=e['reason'] or 'unspecified';slot['reasons'][reason]=slot['reasons'].get(reason,0)+1
 for e in dry:summary['dry_inference_cases'][e['source']]=summary['dry_inference_cases'].get(e['source'],0)+1
 summary['manifest_sha256']=msha;summary['labels_opened']=False;summary['sealed_targets_opened']=False
 (OUT/'SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

