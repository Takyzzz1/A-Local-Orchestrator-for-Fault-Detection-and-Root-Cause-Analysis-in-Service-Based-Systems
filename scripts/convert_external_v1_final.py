"""Label-free adapters for Nezha session parquet and continuous GAIA MicroSS metrics."""
import bisect,csv,hashlib,json,math,sys,datetime,tempfile
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import polars as pl
ROOT=Path(__file__).resolve().parents[1]
UNIFIED=Path(r'C:\Users\12050\k8s-work\unified_v2')
GAIA=Path(r'C:\Users\12050\k8s-work\external\gaia-micross\extracted_run2\MicroSS')
OUT=ROOT/'runs'/'external-eval-v1'/'continuous-conversion-20261216-final'
IDX_A=ROOT/'data/unified_v2/TEST_A_INDEX.csv'; IDX_B=ROOT/'data/unified_v2/TEST_B_INDEX.csv'
WL=ROOT/'runs/external-eval-v1/metadata-whitelist-v2/inject_time_whitelist.json'
FREEZE=ROOT/'experiments/logrca-product-freeze-20261209/FREEZE.json'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(path,fields):
 with path.open(encoding='utf-8-sig',newline='') as f:
  r=csv.reader(f);h=next(r);ii=[h.index(k) for k in fields]
  return [{k:x[j] if j<len(x) else '' for k,j in zip(fields,ii)} for x in r]
def nezha_trace_dependencies(path, injection, edges_before):
 if not path.is_file(): return []
 required=('traceID','spanID','parentSpanID','serviceName','startTime','duration')
 rows=[]
 with path.open(encoding='utf-8-sig',newline='') as stream:
  reader=csv.DictReader(stream)
  if not set(required).issubset(reader.fieldnames or []): raise ValueError('Nezha trace schema missing v1 fields')
  for row in reader:
   try:
    stamp=float(row['startTime']); duration=float(row['duration'])
    if stamp>1e14: stamp/=1e6
    elif stamp>1e11: stamp/=1e3
    if stamp < injection-180 or stamp >= injection+60: continue
    if not row['traceID'] or not row['spanID'] or not row['serviceName']: continue
    rows.append({'traceID':row['traceID'],'spanID':row['spanID'],'parentSpanID':row.get('parentSpanID') or '',
      'serviceName':row['serviceName'].strip().lower(),'startTime':int(float(row['startTime'])),'duration':duration})
   except (TypeError,ValueError,KeyError): continue
 if not rows:return []
 schema=pa.schema([('traceID',pa.string()),('spanID',pa.string()),('parentSpanID',pa.string()),('serviceName',pa.string()),('startTime',pa.int64()),('duration',pa.float64())])
 with tempfile.TemporaryDirectory(prefix='logrca-nezha-trace-') as td:
  p=Path(td)/'trace.parquet';pq.write_table(pa.Table.from_pylist(rows,schema=schema),p)
  pairs,_,_=edges_before(p,injection)
 return [{'caller':a,'callee':b,'time':float(last_end)/1e6,'protocol':'unknown'} for a,b,_count,last_end in pairs]

def main():
 if OUT.exists():raise RuntimeError('output exists; refuse overwrite')
 if sha(FREEZE)!='83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5':raise RuntimeError('freeze mismatch')
 sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'scripts/external')]
 from logrca.workbench_telemetry import snapshot_from_telemetry
 from logrca import prompt_d
 from convert_external_v1_raw import compatible,resolution_group
 from nezha_session_adapter import read_nezha_session
 from prepare_rcaeval_phase1 import kind,edges_before
 from convert_gaia_micross_testb_utc8 import channel as gaia_channel,SERVICES,epoch_naive_shanghai_utc
 from prepare_rcaeval_phase1 import kind
 ia=rows(IDX_A,('case_id','system'));ib=rows(IDX_B,('case_id','system'))
 wl=json.loads(WL.read_text(encoding='utf-8'));time_by={r['case_token']:(r['system'],float(r['inject_time_unix_s'])) for r in wl['records']}
 catalog={r['case_id']:(r['system'],float(r['inject_time_unix_s'])) for r in rows(UNIFIED/'index/cases.csv',('case_id','system','inject_time_unix_s')) if r['case_id'].startswith('nezha_') and r['inject_time_unix_s']}
 gaia_trace_path=ROOT/'runs/external-eval-v1/gaia-trace-attempt-20261216/TRACE_DEPENDENCIES.json'
 gaia_trace_deps=json.loads(gaia_trace_path.read_text(encoding='utf-8')) if gaia_trace_path.is_file() else {}
 result=[];prepared=[]
 # Nezha uses session-wide normalized metrics/traces; no log feature is read.
 for r in ia:
  cid,system=r['case_id'],r['system'];tok=hashlib.sha256(cid.encode()).hexdigest()[:20]
  ent={'case_token':tok,'system':system,'source':'Nezha','status':'missing_telemetry','reason':None,'n_candidates':0,'has_trace':False}
  try:
   s,t=catalog[cid]
   if s!=system:raise ValueError('catalog/index system mismatch')
   m,ts,names,session=read_nezha_session(UNIFIED/'sessions'/'nezha',system,t,kind,compatible)
   if not m:raise ValueError('no mapped metric rows in requested window')
   manifest={n:{'image':[],'port':[],'env':[],'depends_on':[],'links':[]} for n in sorted(set(names))}
   deps=nezha_trace_dependencies(session/'traces.csv',t,edges_before)
   doc=snapshot_from_telemetry({'case':cid,'observation_start':t,'metrics':m,'dependencies':deps,'manifest':manifest})
   doc['case_id']=cid;doc['system']=system;doc['source']='Nezha';doc['prior_label_exposure']=False
   prompt_d.validate(doc)
   ent.update(status='ok',n_candidates=len(doc['names']),has_trace=bool(deps));prepared.append((ent,doc))
  except Exception as e:ent['reason']=type(e).__name__+': '+str(e)
  result.append(ent)
 # GAIA continuous timeline: same source parser/channel/time conversion as COVERAGE pipeline;
 # do not inspect run records or root/fault fields. Windows are indexed only by allowed inject_time.
 gaia_rows=[r for r in ib if r['system']=='MicroSS']
 events=[]
 for r in gaia_rows:
  tok=hashlib.sha256(r['case_id'].encode()).hexdigest()[:20];pair=time_by.get(tok)
  if pair and pair[0]=='MicroSS':events.append({'case_id':r['case_id'],'token':tok,'t':pair[1],'series':{}})
 events.sort(key=lambda x:x['t']);left=[e['t']-180 for e in events];right=[e['t']+60 for e in events]
 min_date=datetime.datetime.fromtimestamp(left[0],datetime.timezone.utc).date();max_date=datetime.datetime.fromtimestamp(right[-1],datetime.timezone.utc).date()
 metric_root=GAIA/'metric'/'metric';files=sorted(metric_root.glob('*.csv'))
 selected=0; rows_seen=0
 for p in files:
  name=p.name
  import re
  mt=re.search(r'_(2021-\d\d-\d\d)_(2021-\d\d-\d\d)\.csv$',name)
  if not mt:continue
  d0=datetime.date.fromisoformat(mt.group(1));d1=datetime.date.fromisoformat(mt.group(2))
  if d1<min_date or d0>max_date:continue
  prefix=name[:mt.start()];svc=next((x for x in SERVICES if prefix.startswith(x+'_')),None)
  if not svc:continue
  rem=prefix[len(svc)+1:]
  if '_' not in rem:continue
  host,metric=rem.split('_',1)
  ch=gaia_channel(metric)
  success_alias=metric.casefold().replace('-','_') in {'successrate','podsuccessrate'}
  if success_alias:ch='error'
  if not ch or (not success_alias and kind(metric)!=ch):continue
  selected+=1;feature=f'{svc}_{host}_{metric}'
  frame=(pl.scan_csv(p,infer_schema_length=1000,ignore_errors=True)
    .select(pl.col('timestamp').cast(pl.Float64,strict=False).alias('ts'),pl.col('value').cast(pl.Float64,strict=False).alias('v'))
    .filter(pl.col('ts').is_between(min(left)*1000,max(right)*1000,closed='both'))
    .collect(engine='streaming'))
  rows_seen+=frame.height
  for raw_t,v in frame.iter_rows():
   if raw_t is None or v is None:continue
   t=float(raw_t)/1000.;v=float(v)
   if not math.isfinite(t) or not math.isfinite(v):continue
   j=bisect.bisect_right(left,t)-1
   if j<0 or t>=right[j]:continue
   events[j]['series'].setdefault(t,{})[feature]=v
 for e in events:
  m=[];names=set()
  for t,d in sorted(e['series'].items()):
   for feature,v in d.items():
    # service is parsed from the fixed source service catalog, not labels.
    svc=next((x for x in SERVICES if feature.startswith(x+'_')),None)
    if not svc or svc=='system':continue
    metric=feature[len(svc)+1:].split('_',1)[-1]
    if metric.casefold().replace('-','_') in {'successrate','podsuccessrate'}:metric='error_rate'
    m.append({'service':svc,'metric':metric,'time':t,'value':v});names.add(svc)
  ent={'case_token':e['token'],'system':'MicroSS','source':'GAIA','status':'missing_telemetry','reason':None,'n_candidates':len(names),'has_trace':False}
  try:
   if not m:raise ValueError('no raw metric rows in registered window')
   deps=gaia_trace_deps.get(e['token'],[])
   doc=snapshot_from_telemetry({'case':e['case_id'],'observation_start':e['t'],'metrics':m,'dependencies':deps,
      'manifest':{n:{'image':[],'port':[],'env':[],'depends_on':[],'links':[]} for n in sorted(names)}})
   doc['case_id']=e['case_id'];doc['system']='MicroSS';doc['source']='GAIA';doc['prior_label_exposure']=False
   prompt_d.validate(doc);ent.update(status='ok',n_candidates=len(doc['names']),has_trace=bool(doc.get('edges')));prepared.append((ent,doc))
  except Exception as ex:ent['reason']=type(ex).__name__+': '+str(ex)
  result.append(ent)
 OUT.mkdir(parents=True)
 dry=[];snapdir=OUT/'snapshots'
 for ent,doc in prepared:
  tok=ent['case_token'];p=snapdir/(tok+'.json');p.parent.mkdir(exist_ok=True)
  p.write_text(json.dumps(doc,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf-8');ent['snapshot']=p.name;ent['snapshot_sha256']=sha(p)
  src=ent['source']
  if sum(x['source']==src for x in dry)<3:
   try:
    z=prompt_d.analyze(doc,method='p1');dry.append({'source':src,'case_token':tok,'status':'ok','stages':{k:v.get('status','ok') for k,v in z.get('stages',{}).items()}})
   except Exception as ex:dry.append({'source':src,'case_token':tok,'status':'error','error_type':type(ex).__name__})
 from collections import Counter
 totals={s:Counter(e['status'] for e in result if e['source']==s) for s in ('Nezha','GAIA')}
 man={'schema':'external-v1-continuous-conversion','freeze_sha256':sha(FREEZE),'index_a_sha256':sha(IDX_A),'index_b_sha256':sha(IDX_B),'whitelist_sha256':sha(WL),
  'gaia_module':'scripts/external/convert_gaia_micross_testb_utc8.py','gaia_module_sha256':sha(ROOT/'scripts/external/convert_gaia_micross_testb_utc8.py'),
  'gaia_metric_files_considered':len(files),'gaia_metric_files_selected':selected,'gaia_rows_scanned':rows_seen,
  'labels_opened_for_scoring':False,'sealed_payload_whitelist_extraction_used':True,'gaia_trace_attempt_sha256':sha(gaia_trace_path) if gaia_trace_path.is_file() else None,'cases':result,'dry_inference':dry}
 mp=OUT/'CONVERSION_MANIFEST.json';mp.write_text(json.dumps(man,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');mh=sha(mp);(OUT/'CONVERSION_MANIFEST.json.sha256').write_text(mh+'  CONVERSION_MANIFEST.json\n',encoding='ascii')
 sm={'counts':{s:dict(totals[s]) for s in totals},'dry_inference':dry,'manifest_sha256':mh,'gaia_metric_files_considered':len(files),'gaia_metric_files_selected':selected,'gaia_rows_scanned':rows_seen}
 (OUT/'SUMMARY.json').write_text(json.dumps(sm,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(sm,ensure_ascii=False,indent=2))
if __name__=='__main__':main()




