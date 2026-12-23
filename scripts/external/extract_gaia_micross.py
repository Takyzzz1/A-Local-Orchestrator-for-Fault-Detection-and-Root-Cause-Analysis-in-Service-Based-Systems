#!/usr/bin/env python3
"""Verify and extract the authorized GAIA MicroSS metric/trace/run bundle."""
from __future__ import annotations
import csv,hashlib,json,pathlib,shutil,struct,zipfile

ROOT=pathlib.Path(r"C:\Users\12050\k8s-work\external\gaia-micross")
OUT=ROOT/"extracted_run2"
INVENTORY=pathlib.Path(__file__).resolve().parents[2]/"data/unified_v2/GAIA_MICROSS_FILE_SIZES.csv"

def git_blob(p):
 n=p.stat().st_size;h=hashlib.sha1(f"blob {n}\0".encode())
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()

def extract_archive(files, zip_path, target):
 joined=zip_path.with_name(zip_path.stem+"_normalized.zip")
 prefixes=[];offset=0
 for p in files:prefixes.append(offset);offset+=p.stat().st_size
 with joined.open('wb') as out:
  for p in files:
   with p.open('rb') as src:shutil.copyfileobj(src,out,4*1024*1024)
 last=files[-1]
 with last.open('rb') as f:
  tail=f.read()[-65557:]
 eocd=tail.rfind(b'PK\x05\x06')
 if eocd<0:raise RuntimeError(f"EOCD missing: {zip_path}")
 fields=list(struct.unpack_from('<4s4H2LH',tail,eocd))
 _,disk,cd_disk,n_disk,n_total,cd_size,cd_offset,comment_len=fields
 if 0xffff in (disk,cd_disk,n_disk,n_total) or 0xffffffff in (cd_size,cd_offset):
  raise RuntimeError('ZIP64 split archive not supported by normalizer')
 cd_abs=prefixes[-1]+cd_offset
 cd_global=cd_abs
 with joined.open('r+b') as f:
  f.seek(cd_abs);read_bytes=0
  for _ in range(n_total):
   pos=f.tell();head=f.read(46)
   if len(head)!=46 or head[:4]!=b'PK\x01\x02':raise RuntimeError(f"central-directory entry invalid at {pos}")
   name_len,extra_len,comment_n=struct.unpack_from('<HHH',head,28)
   disk_start=struct.unpack_from('<H',head,34)[0]
   local_offset=struct.unpack_from('<I',head,42)[0]
   if disk_start>=len(prefixes):raise RuntimeError(f"volume index {disk_start} outside split set")
   absolute=prefixes[disk_start]+local_offset
   f.seek(pos+34);f.write(struct.pack('<H',0))
   f.seek(pos+42);f.write(struct.pack('<I',absolute))
   f.seek(pos+46+name_len+extra_len+comment_n)
  if f.tell()-(cd_abs)!=cd_size:raise RuntimeError('central-directory byte count mismatch')
  eocd_abs=prefixes[-1]+last.stat().st_size-len(tail)+eocd
  f.seek(eocd_abs)
  rec=bytearray(f.read(22+comment_len))
  struct.pack_into('<4H',rec,4,0,0,n_total,n_total)
  struct.pack_into('<I',rec,16,cd_global)
  f.seek(eocd_abs);f.write(rec)
 with zipfile.ZipFile(joined,'r') as z:
  bad=z.testzip()
  if bad:raise RuntimeError(f"CRC failure in {zip_path}: {bad}")
  names=z.namelist()
  if any('..' in pathlib.PurePosixPath(n).parts or pathlib.PurePosixPath(n).is_absolute() for n in names):
   raise RuntimeError(f"unsafe archive member path in {zip_path}")
  target.mkdir(parents=True,exist_ok=True)
  z.extractall(target)
 joined.unlink(missing_ok=True)
 return f"ZIP CRC checked {n_total} entries; split volumes normalized from {len(files)} parts"

def main():
 with INVENTORY.open(newline='',encoding='utf-8-sig') as f: rows=[r for r in csv.DictReader(f) if r['category'] in {'metric','trace','run'}]
 for r in rows:
  p=ROOT/pathlib.PurePosixPath(r['path'])
  if not p.is_file() or p.stat().st_size!=int(r['size_bytes']) or git_blob(p)!=r['git_blob_sha1']:
   raise RuntimeError('download verification failed: '+r['path'])
 if OUT.exists() and any(OUT.iterdir()):raise RuntimeError(f"extraction target already exists; refusing overwrite: {OUT}")
 OUT.mkdir(parents=True,exist_ok=True)
 summaries={}
 for kind in ('metric','trace'):
  d=ROOT/'MicroSS'/kind; stem='metric_split' if kind=='metric' else 'trace_split'
  parts=sorted((p for p in d.glob(stem+'.z*') if p.suffix.lower()!='.zip'),key=lambda p:int(p.suffix[2:]))
  z=d/(stem+'.zip')
  summaries[kind]=extract_archive([*parts,z],z,OUT/'MicroSS'/kind)
 run=ROOT/'MicroSS/run/run.zip'
 dest=OUT/'MicroSS/run';dest.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(run,'r') as z:
  bad=z.testzip()
  if bad:raise RuntimeError('run.zip CRC failed: '+bad)
  z.extractall(dest)
 extracted=[]
 for p in OUT.rglob('*'):
  if p.is_file():extracted.append({'path':p.relative_to(OUT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
 manifest={'status':'extracted-and-hash-verified','source_revision':'238a9e24ae0b69e7e05dff112652a3fa62db88fd',
           'source_download_manifest_sha256':sha(ROOT/'DOWNLOAD_MANIFEST.json'),'selection':'MicroSS metrics + traces + run records',
           'archive_tests':summaries,'extracted_files':extracted}
 (OUT/'EXTRACTION_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'files':len(extracted),'metric_csv':sum(x['path'].startswith('MicroSS/metric/') and x['path'].endswith('.csv') for x in extracted),
                   'trace_csv':sum(x['path'].startswith('MicroSS/trace/') and x['path'].endswith('.csv') for x in extracted),
                   'output':str(OUT)},indent=2),flush=True)

if __name__=='__main__':main()
