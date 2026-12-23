#!/usr/bin/env python3
"""Summarize sparse-frame and per-channel missingness without fitting/scoring models."""
from __future__ import annotations
import csv,json,pathlib,statistics,sys
from collections import Counter,defaultdict

REPO=pathlib.Path(__file__).resolve().parents[2]
EXTERNAL=pathlib.Path(r"C:\Users\12050\k8s-work\unified_v2")
CHANNELS=("rate","error","duration","cpu","memory","disk","network")

def rows(path):
 with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def accumulate(root,index_rows,source_default=None):
 by_token={r['case_token']:r for r in index_rows}
 counts=defaultdict(lambda:[0,0]);group_counts=Counter();res_by=defaultdict(list)
 for p in (root/'gnn1-inputs').glob('*.json'):
  x=json.loads(p.read_text(encoding='utf-8')); token=x['case']
  meta=by_token[token]
  source=meta.get('source') or source_default or 'unknown';system=meta.get('system','unknown')
  resolution=meta.get('metric_resolution_s','')
  good=True
  for width in ('15','30'):
   nframes=len(x['nodes'][0]['missing'][width][0]) if x['nodes'] else 0
   for side_ix in (0,1):
    for fi in range(nframes):
     observed=False
     for node in x['nodes']:
      frame=node['missing'][width][side_ix][fi]
      observed |= any(bit==0 for bit in frame)
      for ch,bit in zip(CHANNELS,frame):
       cell=counts[(source,system,width,ch)]
       cell[0]+=int(bit);cell[1]+=1
     if not observed:good=False
  group=meta.get('resolution_group') or ('sufficient_15_30s' if good else 'low_resolution')
  group_counts[(source,system,group)]+=1
  if resolution:
   try:res_by[(source,system)].append(float(resolution))
   except ValueError:pass
  # Missingness is collected first without group; a second pass below attributes counts by case group.
 return group_counts,res_by

def main():
 gaia_index=rows(EXTERNAL/'testb_gaia_otel_utc8_overlap_run1'/'TESTB_CASE_INDEX.csv')
 gaia_index=[{**r,'case_token':r['snapshot_case_token']} for r in gaia_index]
 outputs=[("nezha_eadro",EXTERNAL/'temporal_snapshots_overlap_run1',rows(EXTERNAL/'temporal_snapshots_overlap_run1'/'SOURCE_CASE_INDEX.csv')),
          ("openrca2",EXTERNAL/'dev_openrca_otel_run5',rows(EXTERNAL/'dev_openrca_otel_run5'/'SOURCE_CASE_INDEX.csv')),
          ("GAIA MicroSS",EXTERNAL/'testb_gaia_otel_utc8_overlap_run1'/'temporal_snapshots',gaia_index)]
 rates=[];groups=[];resolutions=[]
 for source_default,root,index in outputs:
  lookup={x['case_token']:x for x in index}
  local=defaultdict(lambda:[0,0]);gcount=Counter();rvals=defaultdict(list)
  for p in (root/'gnn1-inputs').glob('*.json'):
   x=json.loads(p.read_text(encoding='utf-8'));meta=lookup[x['case']]
   source=meta.get('source') or source_default;system=meta.get('system','unknown')
   resolution=meta.get('metric_resolution_s','')
   good=True
   for width in ('15','30'):
    nframes=len(x['nodes'][0]['missing'][width][0]) if x['nodes'] else 0
    for side_ix in (0,1):
     for fi in range(nframes):
      observed=False
      for node in x['nodes']:
       frame=node['missing'][width][side_ix][fi]
       observed |= any(bit==0 for bit in frame)
       for ch,bit in zip(CHANNELS,frame):
        v=local[(source,system,'',width,ch)];v[0]+=int(bit);v[1]+=1
      if not observed:good=False
   group=meta.get('resolution_group') or ('sufficient_15_30s' if good else 'low_resolution')
   gcount[(source,system,group)]+=1
   if resolution:
    try:rvals[(source,system)].append(float(resolution))
    except ValueError:pass
   # Repeat frame walk, now attribute cells to the case's audited resolution group.
   for width in ('15','30'):
    for node in x['nodes']:
     for side_ix in (0,1):
      for frame in node['missing'][width][side_ix]:
       for ch,bit in zip(CHANNELS,frame):
        v=local[(source,system,group,width,ch)];v[0]+=int(bit);v[1]+=1
  for (src,sysname,group,width,ch),(missing,total) in local.items():
   if group:
    rates.append({'source':src,'system':sysname,'resolution_group':group,'width_s':width,'channel':ch,
                  'missing_cells':missing,'total_cells':total,'missing_rate':missing/total if total else ''})
  for (src,sysname,group),n in gcount.items():groups.append({'source':src,'system':sysname,'resolution_group':group,'cases':n})
  for (src,sysname),vals in rvals.items():resolutions.append({'source':src,'system':sysname,'cases_with_resolution':len(vals),
     'cases_without_resolution':sum(n for (a,b,g),n in gcount.items() if (a,b)==(src,sysname))-len(vals),
     'median_metric_resolution_s':statistics.median(vals) if vals else ''})
 out=REPO/'data/unified_v2/LOWRES_MISSING_RATES.csv'
 with out.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['source','system','resolution_group','width_s','channel','missing_cells','total_cells','missing_rate']);w.writeheader();w.writerows(sorted(rates,key=lambda r:(r['source'],r['system'],r['resolution_group'],r['width_s'],r['channel'])))
 with (REPO/'data/unified_v2/LOWRES_GROUP_COUNTS.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['source','system','resolution_group','cases']);w.writeheader();w.writerows(sorted(groups,key=lambda r:(r['source'],r['system'],r['resolution_group'])))
 print('groups',groups)
 print('resolutions',resolutions)
 print('missing rates',len(rates),'rows; output',out)

if __name__=='__main__':main()
