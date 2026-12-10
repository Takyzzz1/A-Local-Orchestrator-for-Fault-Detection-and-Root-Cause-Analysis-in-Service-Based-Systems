"""Materialize a compact development-only replay into the new run."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
from relation_type_v1_data import replay
from independent_v1_train import Packed,outer_folds

ROOT=Path("runs/gnn0-26-improve")
def main():
    if shutil.disk_usage(Path.cwd()).free<3_000_000_000:
        raise RuntimeError("DISK_STOP")
    records,meta,labels,_,_=replay()
    assert len(records)==1508 and len(labels)==26
    p=Packed(records)
    frames=np.full(p.present.shape,-1,dtype=np.int8)
    for i,(nodes,_) in enumerate(meta):
        times=np.array([t for _,t in nodes])
        frames[i,:len(times)]=np.searchsorted(np.unique(times),times)
        assert len(np.unique(times))==3
    f=ROOT/"development.npz"
    with f.open("xb") as h:
        np.savez_compressed(h,x=p.x,edge=p.edge,y=p.y,keys=p.keys,families=p.families,
                            size=p.size,target=p.tar,frames=frames,labels=np.array(labels))
    folds=outer_folds(p)
    desc=dict(rows=len(records),classes=labels,keys=len(set(p.keys)),families=len(set(p.families)),
              folds={k:[{"fit":a.tolist(),"hold":b.tolist()} for a,b in folds[k]] for k in ("key-repeat-1","leave-family-out")})
    with (ROOT/"splits.json").open("x",encoding="utf-8") as h:
        json.dump(desc,h,separators=(",",":"))
    with (ROOT/"STATUS.md").open("a",encoding="utf-8") as h:
        h.write(f"\n- Replay packaged: {len(records)} rows, {desc['keys']} keys, {desc['families']} families, SHA-256 {hashlib.sha256(f.read_bytes()).hexdigest()}.\n")
    print(len(records),desc["families"],f.stat().st_size,flush=True)
if __name__=="__main__":
    main()
