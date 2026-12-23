"""Project only data eligible for development and package a Colab runtime."""
import json
import pickle
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from cryptography.fernet import Fernet

import audit_rcaeval_rf as a
import run_rcaeval_nested_dev as p
from audit_rcaeval_uncapped_rule import z_by_channel

SCRIPTS = (
    "train_rcaeval_full_dev.py", "summarize_rcaeval_full_dev.py", "audit_rcaeval_rf.py",
    "run_rcaeval_nested_dev.py", "prepare_rcaeval_phase1.py", "prepare_rcaeval_temporal.py",
    "audit_rcaeval_uncapped_rule.py", "gnn0_rcaeval_dev.py", "register_rcaeval_gnn0_taxonomy.py",
    "rcaeval_disk_guard.py",
)


def main():
    base = a.BASE
    root = base/"phase1-taxonomy"
    seal = p.common.manifest(root)
    key = p.common.verified(root, seal, "scorer-key").read_bytes()
    cipher = Fernet(key)
    meta = a.repeat_groups(base, key)
    folds = p.common.verified(root, seal, "FOLDS.csv")
    membership = defaultdict(set)
    for row in p.common.rows(folds):
        if row["partition"] == "holdout":
            membership[row["axis"],row["family"]].add(row["case"])
    allowed = {f"{axis}/{outer}": set(meta)-excluded for (axis,outer),excluded in sorted(membership.items())}
    assert len(allowed) == 14
    sources = [folds,p.common.verified(root,seal,"SPEC.json")]
    sources.extend(base/"rf-leakage-audit"/name for name in ("AUDIT_COMPLETE.json","RESULTS.csv"))
    payload = base/"colab-dev-projection"
    target = base/"rcaeval-gnn12-colab.zip"
    manifest = {"groups": {}, "dev_scopes": {scope:sorted(ids) for scope,ids in allowed.items()},
                "sha256": {f.relative_to(base).as_posix():p.common.digest(f) for f in sources}}
    with zipfile.ZipFile(target,"x",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for src in sources:
            z.write(src,src.as_posix())
        for name in SCRIPTS:
            z.write(Path("scripts")/name)
        import hashlib
        for index,c in enumerate(sorted(set.union(*allowed.values())),1):
            p.check_resources(base)
            scope = next(ids for ids in allowed.values() if c in ids)
            group,path,inject = meta[c]
            manifest["groups"][c] = group
            item = {}
            for width in (30,15):
                p.WIDTH = width
                for task in ("GNN1","GNN2"):
                    item[task,width] = p.load_case(root,seal,c,scope,cipher,task)
                if item["GNN2",width]:
                    signals = z_by_channel(path,inject,group[0],width,0)
                    by_id = {a.phase.opaque(key,f"{c}:{service}"):seq for service,seq in signals.items()}
                    view = p.common.read(p.common.verified(root,seal,f"inputs/{c}.json"))
                    matrix = np.asarray([by_id.get(n["id"],np.full((60//width,7),np.nan)) for n in view["nodes"]])
                    if not np.allclose(np.minimum(matrix,30),item["GNN2",width][0][4],rtol=1e-6,atol=1e-6,equal_nan=True):
                        raise ValueError("Projection differs from sealed observations")
                    item["uncapped",width] = matrix
            data = pickle.dumps(item,protocol=4)
            rel = payload/f"{c}.pkl"
            manifest["sha256"][rel.relative_to(base).as_posix()] = hashlib.sha256(data).hexdigest()
            z.writestr(rel.as_posix(),data)
            if index%100==0:
                print(index,flush=True)
        z.writestr((payload/"MANIFEST.json").as_posix(),json.dumps(manifest,sort_keys=True))
    print(target,target.stat().st_size,p.common.digest(target),flush=True)


if __name__=="__main__":
    main()
