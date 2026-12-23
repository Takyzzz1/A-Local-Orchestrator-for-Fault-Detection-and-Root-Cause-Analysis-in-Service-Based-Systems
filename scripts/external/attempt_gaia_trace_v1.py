\
"""One-pass, label-free GAIA trace edge attempt using the v1 graph builder."""
import bisect, csv, hashlib, json, math, sys, tempfile
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
INDEX=ROOT/'data/unified_v2/TEST_B_INDEX.csv'
WHITELIST=ROOT/'runs/external-eval-v1/metadata-whitelist-v2/inject_time_whitelist.json'
TRACE_ROOT=Path(r'C:\Users\12050\k8s-work\external\gaia-micross\extracted_run2\MicroSS\trace\trace')
OUT=ROOT/'runs/external-eval-v1/gaia-trace-attempt-20261216'
FIELDS=('trace_id','span_id','parent_id','service_name','start_time','end_time')

def main():
    if OUT.exists(): raise RuntimeError(f'refuse overwrite: {OUT}')
    idx=[]
    with INDEX.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            # Only allowlisted identifiers/system are materialized.
            if r.get('system')=='MicroSS': idx.append(r['case_id'])
    wl=json.loads(WHITELIST.read_text(encoding='utf-8'))['records']
    bytoken={r['case_token']:float(r['inject_time_unix_s']) for r in wl if r.get('system')=='MicroSS'}
    events=[]
    for cid in idx:
        tok=hashlib.sha256(cid.encode()).hexdigest()[:20]
        if tok in bytoken: events.append({'id':cid,'token':tok,'t':bytoken[tok],'spans':[]})
    events.sort(key=lambda x:x['t'])
    if len(events)!=len(idx): raise RuntimeError(f'whitelist mismatch: {len(events)}/{len(idx)}')
    starts=[e['t']-180 for e in events]; stops=[e['t']+60 for e in events]
    for i in range(1,len(events)):
        if starts[i] < stops[i-1]: raise RuntimeError('overlapping trace windows; abort single attempt')
    sys.path.insert(0,str(ROOT/'scripts'))
    sys.path.insert(0,str(ROOT/'scripts/external'))
    from convert_gaia_micross_testb_utc8 import epoch_naive_shanghai_utc
    from prepare_rcaeval_phase1 import edges_before
    files=sorted(TRACE_ROOT.glob('trace_table_*.csv'))
    row_count=0; kept_spans=0
    for p in files:
        with p.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.reader(f)
            header=next(reader)
            missing=set(FIELDS)-set(header)
            if missing: raise RuntimeError(f'trace schema missing allowlisted fields in {p.name}: {sorted(missing)}')
            pos=[header.index(k) for k in FIELDS]
            for row in reader:
                row_count+=1
                try:
                    values=[row[i] if i<len(row) else '' for i in pos]
                    tid,sid,parent,service,start_s,end_s=values
                    t=epoch_naive_shanghai_utc(start_s)
                except Exception:
                    continue
                j=bisect.bisect_right(starts,t)-1
                if j<0 or t<starts[j] or t>=stops[j]: continue
                if not (tid and sid and service): continue
                try:
                    end=epoch_naive_shanghai_utc(end_s)
                    duration=max(0.0,end-t)*1_000_000
                    start_us=int(round(t*1_000_000))
                except Exception: continue
                events[j]['spans'].append({'traceID':tid,'spanID':sid,'parentSpanID':parent,
                    'serviceName':service.strip().lower(),'startTime':start_us,'duration':duration})
                kept_spans+=1
    deps={}; summary=[]
    schema=pa.schema([('traceID',pa.string()),('spanID',pa.string()),('parentSpanID',pa.string()),
        ('serviceName',pa.string()),('startTime',pa.int64()),('duration',pa.float64())])
    with tempfile.TemporaryDirectory(prefix='logrca-gaia-trace-') as td:
        for e in events:
            if not e['spans']:
                summary.append({'case_token':e['token'],'span_rows':0,'edge_count':0,'status':'no spans in window'}); continue
            p=Path(td)/(e['token']+'.parquet')
            pq.write_table(pa.Table.from_pylist(e['spans'],schema=schema),p)
            pairs,nodes,last=edges_before(p,e['t'])
            edges=[]
            for caller,callee,count,last_end in pairs:
                edges.append({'caller':caller,'callee':callee,'time':float(last_end),'protocol':'unknown'})
            if edges: deps[e['token']]=edges
            summary.append({'case_token':e['token'],'span_rows':len(e['spans']),'edge_count':len(edges),
                'node_count':len(nodes),'status':'edges built' if edges else 'no eligible inter-service edge'})
    OUT.mkdir(parents=True)
    (OUT/'TRACE_DEPENDENCIES.json').write_text(json.dumps(deps,sort_keys=True,separators=(',',':'))+'\n',encoding='utf-8')
    (OUT/'TRACE_ATTEMPT_SUMMARY.json').write_text(json.dumps({'cases':len(events),'source_trace_files':len(files),
        'source_rows_scanned':row_count,'spans_in_registered_windows':kept_spans,'cases_with_edges':sum(x['edge_count']>0 for x in summary),
        'cases_without_edges':sum(x['edge_count']==0 for x in summary),'edges_total':sum(x['edge_count'] for x in summary),
        'v1_builder':'prepare_rcaeval_phase1.edges_before','labels_read':False,'scoring_run':False},indent=2)+'\n',encoding='utf-8')
    with (OUT/'CASE_TRACE_STATUS.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['case_token','span_rows','edge_count','node_count','status']);w.writeheader();w.writerows(summary)
    hashes={}
    for p in sorted(OUT.iterdir()):
        if p.is_file(): hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT/'TRACE_ATTEMPT_MANIFEST.json').write_text(json.dumps(hashes,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'cases':len(events),'files':len(files),'source_rows_scanned':row_count,
        'spans_in_windows':kept_spans,'cases_with_edges':sum(x['edge_count']>0 for x in summary),
        'cases_without_edges':sum(x['edge_count']==0 for x in summary),'edges_total':sum(x['edge_count'] for x in summary),
        'dependency_sha256':hashlib.sha256((OUT/'TRACE_DEPENDENCIES.json').read_bytes()).hexdigest(),
        'summary_sha256':hashlib.sha256((OUT/'TRACE_ATTEMPT_SUMMARY.json').read_bytes()).hexdigest()},indent=2))
if __name__=='__main__': main()
