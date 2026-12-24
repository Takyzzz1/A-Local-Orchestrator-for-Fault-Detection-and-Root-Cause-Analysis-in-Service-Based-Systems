"""Inventory and delete explicitly scoped, pre-RCAEval sandbox bulk."""
import argparse,csv,hashlib,json,os
from datetime import datetime,timezone,timedelta,date
from pathlib import Path
from rcaeval_disk_guard import check_resources

TZ=timezone(timedelta(hours=7))
GROUPS={
 "runs/rebuild/phase4x/A3":("A3 sandbox development checkpoint",{".pt"}),
 "runs/rebuild/phase4x/A4_R1":("Corpus B A4 exploratory refit checkpoint; original A4 freeze retained",{".pt"}),
 "runs/rebuild/phase4x/T2_models":("Corpus B sandbox T2 development checkpoint",{".pt"}),
 "results/gnn012-common-dkg-26r2-v1/dev":("Generated 26R2 development cohort tables; sealed cohort retained",{".parquet"}),
 "results/gnn012-common-dkg-26r2-v1/processed-dkg":("Generated 26R2 train/validation adjacency tensors",{".npz"}),
}
UNCERTAIN={
 "data/processed":"Mixed raw-derived, public RCAEval, KubeObjects and historical unified provenance",
 "data/intake":"Fault intake may mix captured and generated data",
 "data/app-fixtures":"Application replay fixtures used by the existing prototype",
 "results/gnn012-common-dkg-26r-v1":"Potential holdout or report lineage; no validated bulk candidate below",
 "runs/rebuild/phase4x/A4":"Checkpoints referenced by the retained A4 freeze",
 "runs/rebuild/phase4x/freeze":"Freeze provenance and underlying frozen artifacts",
 "models/local":"Local inference model, not a sandbox training checkpoint",
 "results/logrca-t2-tools":"Standalone tools, not generated sandbox data",
 "archive":"Historical recovery tree with mixed artifact provenance",
}
def disk(root):
 d,m=check_resources(root)
 if d<4*1024**3: raise RuntimeError(f"C: below the 4 GiB cleanup gate: {d}")
 return d,m
def sha(p):
 with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def csvout(path, cols, data):
 with path.open("x",newline="",encoding="utf8") as f:
  w=csv.writer(f); w.writerow(cols); w.writerows(data)
def plan(root,out):
 before,_=disk(root)
 out.mkdir(parents=True,exist_ok=True)
 result=[]
 for name,(reason,suffixes) in GROUPS.items():
  basedir=root/name
  for p in sorted(basedir.iterdir()) if basedir.is_dir() else ():
   if p.is_symlink() or not p.is_file() or p.suffix not in suffixes: continue
   st=p.stat()
   created=datetime.fromtimestamp(st.st_birthtime if hasattr(st,"st_birthtime") else st.st_ctime,TZ)
   if created.date()>date(2026,12,5): continue
   if not p.resolve().is_relative_to(basedir.resolve()) or not p.resolve().is_relative_to(root): raise RuntimeError(p)
   result.append((p.relative_to(root).as_posix(),st.st_size,created.isoformat(),sha(p) if st.st_size<50_000_000 else "",reason))
 csvout(out/"DELETION_MANIFEST.csv",("path","bytes","created_vietnam","sha256","reason"),result)
 csvout(out/"KEEP_FOR_REVIEW.csv",("path","reason"),UNCERTAIN.items())
 (out/"before.json").write_text(json.dumps({"free":before,"files":len(result),"bytes":sum(x[1] for x in result)},indent=2))
 print((out/"before.json").read_text())
def apply(root,out):
 disk(root)
 with (out/"DELETION_MANIFEST.csv").open(newline="",encoding="utf8") as f: listed=list(csv.DictReader(f))
 done=[]
 for entry in listed:
  rel=Path(entry["path"])
  p=root/rel
  if rel.parent.as_posix() not in GROUPS or not p.resolve().is_relative_to(root) or p.is_symlink() or p.suffix not in GROUPS[rel.parent.as_posix()][1]:
   raise RuntimeError(f"Outside audited deletion scope: {p}")
  if p.stat().st_size!=int(entry["bytes"]) or (entry["sha256"] and sha(p)!=entry["sha256"]):
   raise RuntimeError(f"File changed after inventory: {p}")
  try:
   p.unlink()
   status="deleted"
  except PermissionError:
   dest=root/"_to_delete"/rel
   if not dest.resolve().is_relative_to(root/"_to_delete") or dest.exists(): raise RuntimeError(dest)
   try:
    dest.parent.mkdir(parents=True,exist_ok=True)
    os.rename(p,dest)
    status="quarantined:"+dest.relative_to(root).as_posix()
   except OSError as e:
    status="blocked:"+str(e)
  done.append((entry["path"],entry["bytes"],status))
 csvout(out/"DELETION_LOG.csv",("path","bytes","status"),done)
 print("After cleanup",disk(root)[0],done)
if __name__=="__main__":
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("action",choices=("plan","apply"))
 p.add_argument("out",type=Path)
 a=p.parse_args()
 (plan if a.action=="plan" else apply)(Path.cwd().resolve(),a.out.resolve())
