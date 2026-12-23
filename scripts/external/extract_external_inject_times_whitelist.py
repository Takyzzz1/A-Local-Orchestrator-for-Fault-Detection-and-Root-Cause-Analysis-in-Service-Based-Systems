"""Extract only whitelisted inject-time metadata from catalogues and sealed payloads.
No label/fault/root values are materialized, logged, or written.
"""
from __future__ import annotations
import csv, hashlib, json, sys
from datetime import datetime
from pathlib import Path
from cryptography.fernet import Fernet

ROOT=Path(__file__).resolve().parents[2]
WORK=Path(r'C:\Users\12050\k8s-work')
UNIFIED=WORK/'unified_v2'
REPO=ROOT/'data/unified_v2'
IDX_A=REPO/'TEST_A_INDEX.csv'; IDX_B=REPO/'TEST_B_INDEX.csv'
NEZHA=UNIFIED/'index'/'cases.csv'
OTEL=Path(r'C:\Users\12050\k8s-work\external\openrca2-otel-demo')
GAIA_LABEL_DIR=Path(r'C:\Users\12050\k8s-work\external\gaia-micross\testb_seal_utc8_overlap_run1')
GAIA_KEY=WORK/'keys'/'gaia_testb_utc8_run2_fernet.key'
GAIA_SCORER=UNIFIED/'testb_gaia_otel_utc8_run2'/'temporal_snapshots'/'scorer-key'
GAIA_TZ=REPO/'AMENDMENT_GAIA_TZ.md'
OUT=ROOT/'runs'/'external-eval-v1'/'metadata-whitelist-v2'
ALLOW={'case_id','system','inject_time_unix_s','timezone','telemetry_path','start_time'}

class SafeJSON:
 def __init__(self,text,aliases=None):self.s=text;self.i=0;self.aliases=aliases or {};self.records=[]
 def ws(self):
  while self.i<len(self.s) and self.s[self.i].isspace():self.i+=1
 def string(self,capture):
  start=self.i;self.i+=1;esc=False
  while self.i<len(self.s):
   c=self.s[self.i];self.i+=1
   if esc:esc=False
   elif c=='\\':esc=True
   elif c=='"':break
  return json.loads(self.s[start:self.i]) if capture else None
 def scalar(self,capture):
  start=self.i
  while self.i<len(self.s) and self.s[self.i] not in ',]} \t\r\n':self.i+=1
  raw=self.s[start:self.i]
  if not capture:return None
  return json.loads(raw)
 def value(self):
  self.ws(); c=self.s[self.i]
  if c=='{':
   self.i+=1;local={};self.ws()
   if self.i<len(self.s) and self.s[self.i]=='}':self.i+=1;return local
   while True:
    self.ws();key=self.string(True);self.ws();self.i+=1
    norm=self.aliases.get(key,key)
    self.ws()
    if norm in ALLOW:
     v=self.value_capture();
     if not isinstance(v,(dict,list)):local[norm]=v
    else:self.value()
    self.ws();sep=self.s[self.i];self.i+=1
    if sep=='}':break
   if local:self.records.append(local)
   return local
  if c=='[':
   self.i+=1;self.ws()
   if self.i<len(self.s) and self.s[self.i]==']':self.i+=1;return []
   arr=[]
   while True:
    arr.append(self.value());self.ws();sep=self.s[self.i];self.i+=1
    if sep==']':break
   return arr
  if c=='"':return self.string(False)
  return self.scalar(False)
 def value_capture(self):
  self.ws();c=self.s[self.i]
  if c=='"':return self.string(True)
  if c in '{[':return self.value()
  return self.scalar(True)
 def extract(self):self.value();return self.records

def digest(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def csv_allowed(path:Path,keys:tuple[str,...])->list[dict[str,str]]:
 with path.open(encoding='utf-8-sig',newline='') as f:
  r=csv.reader(f);h=next(r);idx={k:h.index(k) for k in keys}
  return [{k:(row[i] if i<len(row) else '') for k,i in idx.items()} for row in r]
def epoch_aware(v):
 d=datetime.fromisoformat(str(v).replace('Z','+00:00'))
 if d.tzinfo is None:raise ValueError('source injection timestamp lacks explicit timezone')
 return d.timestamp()
def main():
 if digest(IDX_A)!='5a170d2e120500e030a28ccd2b05f1534b25ed6393de39ef5e9c20d24f5ace5e':raise RuntimeError('TEST-A index hash mismatch')
 if digest(IDX_B)!='180983419e8a20d8a51e6d470e7b57e492216b09cce37e57d499e56a5d5e5617':raise RuntimeError('TEST-B index hash mismatch')
 if digest(GAIA_TZ)!='c3087c41bee0234a175933b16bba904807f37e984936a05096989d4d5217c667':raise RuntimeError('GAIA timezone amendment hash mismatch')
 if OUT.exists():raise RuntimeError('refusing to overwrite whitelist extraction output')
 sys.path.insert(0,str(ROOT/'scripts'))
 from prepare_rcaeval_phase1 import opaque
 a=csv_allowed(IDX_A,('case_id','system'));b=csv_allowed(IDX_B,('case_id','system'))
 allowed_ids={r['case_id'] for r in a+b}
 catalog=csv_allowed(NEZHA,('case_id','system','inject_time_unix_s'))
 times={}
 for r in catalog:
  cid=r['case_id']
  if not cid.startswith('nezha_') or cid not in allowed_ids:continue
  try:t=float(r['inject_time_unix_s'])
  except Exception:continue
  times[cid]=(r['system'],t,'unix-seconds')
 for r in b:
  if r['system']!='otel-demo':continue
  cid=r['case_id'];p=Path(r'C:\Users\12050\k8s-work\external\openrca2-otel-demo')/'cases'/cid/'injection.json'
  if not p.is_file():continue
  rec=SafeJSON(p.read_text(encoding='utf-8-sig'),aliases={'start_time':'inject_time'}).extract()
  vals=[x['inject_time'] for x in rec if 'inject_time' in x]
  if len(vals)!=1:continue
  times[cid]=(r['system'],epoch_aware(vals[0]),'explicit-offset-in-source-injection.json')
 gaia_rows=[r for r in b if r['system']=='MicroSS']
 if len(gaia_rows)!=963:raise RuntimeError('expected 963 MicroSS rows in TEST-B index')
 key=Fernet(GAIA_KEY.read_bytes());scorer_key=GAIA_SCORER.read_bytes()
 public_to_file={opaque(scorer_key,p.stem):p for p in GAIA_LABEL_DIR.glob('*.bin')}
 ids={r['case_id'] for r in gaia_rows}
 if len(public_to_file)!=963 or set(public_to_file)!=ids:raise RuntimeError('sealed token to allowed case_id crosswalk mismatch')
 gaia_count=0
 for cid in ids:
  token_path=public_to_file[cid]
  plaintext=key.decrypt(token_path.read_bytes()).decode('utf-8')
  rec=SafeJSON(plaintext).extract()
  vals=[x['inject_time_unix_s'] for x in rec if 'inject_time_unix_s' in x]
  if len(vals)!=1:raise RuntimeError('whitelist extraction did not find exactly one inject_time')
  t=float(vals[0]);times[cid]=('MicroSS',t,'UTC+8 amendment; source epoch timestamp')
  gaia_count+=1
 if OUT.exists():raise RuntimeError('output appeared during extraction')
 OUT.mkdir(parents=True)
 records=[]
 for cid,(system,t,tz) in times.items():
  token=hashlib.sha256(cid.encode()).hexdigest()[:20]
  records.append({'case_token':token,'system':system,'inject_time_unix_s':t,'timezone':tz})
 records.sort(key=lambda r:(r['system'],r['case_token']))
 whitelist=OUT/'inject_time_whitelist.json'
 whitelist.write_text(json.dumps({'schema':'inject-time-whitelist-v1','records':records},separators=(',',':'))+'\n',encoding='utf-8')
 log={'created_local':datetime.now().astimezone().isoformat(timespec='seconds'),
  'case_count':len(records),'by_source':{'Nezha':sum(x['system'] in ('OB','TT') for x in records),'otel-demo':sum(x['system']=='otel-demo' for x in records),'GAIA_MicroSS':gaia_count},
  'fields_extracted':['case_id (hashed to case_token)','system','inject_time_unix_s','timezone'],
  'label_payloads_decrypted_for_whitelist':True,'non_whitelisted_values_materialized_or_logged':False,
  'output_file':whitelist.name,'output_sha256':digest(whitelist),
  'test_a_index_sha256':digest(IDX_A),'test_b_index_sha256':digest(IDX_B),'gaia_timezone_amendment_sha256':digest(GAIA_TZ)}
 lp=OUT/'INJECT_TIME_EXTRACTION_LOG.json';lp.write_text(json.dumps(log,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({k:v for k,v in log.items() if k not in ('created_local',)},ensure_ascii=False,indent=2))
if __name__=='__main__':main()


