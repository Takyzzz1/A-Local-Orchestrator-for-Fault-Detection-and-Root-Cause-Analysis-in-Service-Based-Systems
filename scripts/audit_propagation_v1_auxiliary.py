"""Use pre-existing unified-v3 time series only as a secondary label audit."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import pyarrow.parquet as pq

from build_propagation_v1_labels import stable

U=Path("data/processed/unified-v3")
D=Path("data/processed/downstream-research-v1")
OUT=Path("runs/propagation-v1")

def main():
    candidates=pq.read_table(D/"gnn2-candidates.parquet",columns=["entity_id","incident_id","split"]).to_pylist()
    assert {c["split"] for c in candidates}<={"train","validation"}
    paired={(c["incident_id"],c["entity_id"]) for c in candidates}
    targets=pq.read_table(D/"gnn2-weak-targets.parquet").to_pylist()
    allowed_incidents={k for k,_ in paired}
    incidents={r["incident_id"]:r for r in pq.read_table(U/"incidents.parquet").to_pylist() if r["incident_id"] in allowed_incidents}
    groups={i["collection_group_id"]:i for i in incidents.values() if i["fault_start_time_unix_seconds"] is not None}
    slots=defaultdict(lambda:[[0.,0] for _ in range(6)])
    f=U/"observations.parquet"
    for batch in pq.ParquetFile(f).iter_batches(batch_size=32768,columns=["collection_group_id","entity_id","timestamp_unix_seconds","values","signal_kind"]):
        for i in batch.to_pylist():
            parent=groups.get(i["collection_group_id"])
            if parent is None or i["signal_kind"]!="metric" or (parent["incident_id"],i["entity_id"]) not in paired:
                continue
            elapsed=i["timestamp_unix_seconds"]-parent["fault_start_time_unix_seconds"]
            if not -180<=elapsed<180:
                continue
            time=(elapsed+180)//60
            for metric,value in (i["values"] or ()):
                if value is None or not math.isfinite(value) or value<0:
                    continue
                out=slots[parent["incident_id"],i["entity_id"],metric][time]
                out[0]+=math.log1p(value)
                out[1]+=1
    measured=set(); positive={2:set(),3:set(),4:set()}
    for (incident,entity,_),v in slots.items():
        if any(n<2 for _,n in v[:3]):
            continue
        b=np.array([s/n for s,n in v[:3]])
        m,scale,natural=stable(b)
        for j in (3,4):
            if v[j][1]<2 or v[j+1][1]<2:
                continue
            measured.add((incident,entity))
            for k in positive:
                if all(abs(v[q][0]/v[q][1]-m)>max(k*scale,natural) for q in (j,j+1)):
                    positive[k].add((incident,entity))
    audit=Path("results/gnn2-propagation-readiness-v2/readiness.json")
    readiness=json.loads(audit.read_text())
    info=dict(scope="Auxiliary local source metric deterioration; independent sandbox scoring kept separate",
        incidents_with_metadata=len(incidents),families=sorted({i["application_family"] for i in incidents.values()}),
        eligible_incidents=len({i for i,_ in measured}),measured_nodes=len(measured),masked_nodes=len(paired-measured),
        positive_nodes={k:len(v) for k,v in positive.items()},
        baseline="Three 60 s buckets before known injection; >=2 samples/bucket; >=2 successive post bins",
        target_status=dict(Counter(r["verification_status"] for r in targets)),
        exact_candidate_edges={k:v["candidate_to_candidate_relation_rows"] for k,v in readiness["split_coverage"].items()},
        re2="No independent RE2 root/start/identity contract matched inside the audited unified-v3 incident index",
        scope_reason="No candidate-to-candidate graph identity alignment; weak roots; does not enter sandbox model selection")
    info["input_sha256"]={}
    for path in (f,U/"incidents.parquet",D/"gnn2-candidates.parquet",D/"gnn2-weak-targets.parquet",audit):
        with path.open("rb") as h:info["input_sha256"][path.as_posix()]=hashlib.file_digest(h,"sha256").hexdigest()
    with (OUT/"auxiliary-label-audit.json").open("x",encoding="utf-8") as h:
        json.dump(info,h,indent=2)
    with (OUT/"STATUS.md").open("a",encoding="utf-8") as h:
        h.write(f"\n- Auxiliary: {info['eligible_incidents']} existing incidents with measured deterioration windows. Graph root propagation not estimable on this source.\n")
    print(info,flush=True)
if __name__=="__main__":
    main()
