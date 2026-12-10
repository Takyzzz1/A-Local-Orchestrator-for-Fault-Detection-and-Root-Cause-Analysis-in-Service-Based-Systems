"""Capture the exact typed edges behind the development graph tensors."""
from collections import Counter, defaultdict
from unittest.mock import patch

import numpy as np
import torch

import build_gnn1_joint_telemetry_history as builder
from independent_v1_data import development, disk_guard, graph_inputs
from independent_v1_features import concatenate_frames, example
from split_v2_sprint_common import RUNS, status, write

RUN=RUNS/"relation-type-v1"
HARD=("Certificate","Application","Task","Job","Container","CronJob")
FIELDS={
    "CONTAINS":("namespace membership and object UID","Kubernetes API"),
    "OWNS_RESOURCE":("ownerReferences UID/kind matched to captured resource; Deployment→ReplicaSet or ReplicaSet/DaemonSet/StatefulSet→Pod","Kubernetes API"),
    "SCALE_TARGET":("HPA spec.scaleTargetRef to apps/v1 Deployment","Kubernetes API"),
    "SELECTS_POD":("NetworkPolicy podSelector.matchLabels and Pod labels","Kubernetes API"),
    "CONFIG_INPUT":("Pod fixture references to ConfigMap or Secret","API and fixture reference selection"),
    "MOUNTED_BY":("Pod spec.volumes index and claim reference","Kubernetes API"),
    "SUPPORTS_VOLUME":("PVC claimName matched in namespace","Kubernetes API"),
    "OWNS_POD":("deployment_uid and enumerated pods[].uid","periodic Kubernetes API sample"),
    "READY_BACKEND":("EndpointSlice owner plus ready Pod target UID, or ready endpoint IDs","API or periodic endpoint sample"),
    "CONFIGURES_BACKEND":("Ingress service backend or HTTPRoute backendRef","Kubernetes API"),
    "BINDS_ROLE":("RoleBinding roleRef name, group and kind","Kubernetes API"),
    "GRANTS_SUBJECT":("RoleBinding subjects and matched ServiceAccount UID","Kubernetes API"),
    "PROVISIONS_CLAIM":("PVC storageClassName","Kubernetes API"),
    "BOUND_CLAIM":("PVC volumeName and PV claimRef UID","Kubernetes API"),
    "ACCEPTS_ROUTE":("HTTPRoute accepted parentRef, status and Gateway listener","Kubernetes API"),
    "PRESENTS_CERTIFICATE":("TLS peer fingerprint and observed application ID","TLS runtime, witness alignment checked in replay"),
    "REQUESTS_APPLICATION":("runtime task ID and application ID","TLS runtime, fixture identities"),
    "FORWARDS_TO_APPLICATION":("runtime route/application IDs and destination path observed","HTTP runtime, witness alignment checked in replay"),
    "SCHEDULED_JOB":("cronjob_uid and job_uid","runtime ownership, witness alignment checked in replay"),
    "OWNS_JOB_POD":("job_uid and pod_uid","runtime ownership, witness alignment checked in replay"),
    "RUNS_CONTAINER":("pod_uid and container_id","container runtime, witness alignment checked in replay"),
}
GENERIC={"CONTAINS","OWNS_RESOURCE","CONFIG_INPUT","READY_BACKEND","CONFIGURES_BACKEND"}


def replay():
    rows,origins,source=development()
    captured={}
    original=builder.build_entity_history

    def capture(graph,windows,**args):
        frames=original(graph,windows,**args)
        stamps=[]
        for window,frame in zip(windows,frames,strict=True):
            snap=graph.snapshot(split=args["split"],group_id=args["group_id"],as_of=window.cutoff)
            classes={n["entity_id"]:n["entity_class"] for n in snap["nodes"]}
            uids=tuple(window.observations)
            idx={uid:i for i,uid in enumerate(uids)}
            used=set(map(tuple,frame.edge_index.T.tolist()))
            edges=set()
            for edge in snap["edges"]:
                u,v=edge["source_entity_id"],edge["target_entity_id"]
                kind=edge["relation_type"]
                if edge.get("available_at",float("inf"))>=window.cutoff or u not in idx or v not in idx:
                    continue
                included=(idx[u],idx[v]) in used and kind in args["relation_types"] and (
                    edge["evidence_ref"].get("kind") in ("kubernetes_sample","measured_runtime_sample")
                    or window.start<=edge["timestamp"])
                edges.add((idx[u],idx[v],kind,classes[u],classes[v],included))
            if {(u,v) for u,v,*_,included in edges if included}!=used:
                raise ValueError("Typed reconstruction differs from V0 adjacency")
            stamps.append((uids,window.cutoff,tuple(sorted(edges))))
        captured[(args["group_id"],args["target_ids"][0],tuple(w.cutoff for w in windows))]=stamps
        return frames

    with patch.object(builder,"build_entity_history",capture):
        histories,_,_,width=graph_inputs(rows,source)
    classes=sorted(source["classes"])
    records,metadata=[],[]
    used,physical=Counter(),Counter()
    for ((row,_),origin,frames) in zip(rows,origins,histories,strict=True):
        stamps=captured[(row["group_id"],row["target_entity_id"],tuple(w["cutoff"] for w in row["windows"]))]
        x,e,target=concatenate_frames(frames,width)
        records.append(example(row,origin,x,e,target,classes.index(row["target_entity_class"]),np.empty(0)))
        offset=0
        edge_rows,nodes=[],[]
        for uids,cutoff,edges in stamps:
            nodes.extend((uid,cutoff) for uid in uids)
            for u,v,t,c,d,included in edges:
                physical[t,c,d]+=1
                if included:
                    edge_rows.append((u+offset,v+offset,t))
                    used[t,c,d]+=1
            offset+=len(uids)
        metadata.append((nodes,edge_rows))
    return records,metadata,classes,used,physical


def provenance():
    disk_guard()
    torch.set_num_threads(1)
    _,_,_,used,physical=replay()
    endpoints=defaultdict(lambda:(set(),set()))
    for t,s,d in used:
        endpoints[t][0].add(s)
        endpoints[t][1].add(d)
    categories={t:("A" if t in GENERIC and len(s)>1 and len(d)>1 else "B")
                for t,(s,d) in endpoints.items()}
    lines=["# Nguồn gốc kiểu quan hệ trên development","",
           "Đếm theo dòng × cửa sổ, với hai đầu quan sát được. Một cạnh vật lý có thể lặp trong nhiều lịch sử.",
           "A yêu cầu trường quan sát được, tên tổng quát và nhiều lớp ở cả hai đầu trong tensor. B gồm tên mang lớp hoặc vai trò giới hạn một lớp. OWNS_RESOURCE vẫn bị giới hạn bởi danh sách cặp của fixture.",
           "Trường API/runtime cần được thu trước cutoff để dùng khi suy luận. Việc xác thực ID với witness cuối pha thuộc replay; sự hiện diện của fixture có thể gợi ý họ.",
           "", "| Kiểu | Trường | Nguồn tại cutoff | Nhóm | Định danh lớp nguồn |","|---|---|---|---|---|"]
    for relation,(field,source) in FIELDS.items():
        s={c for t,c,_ in used if t==relation} or {c for t,c,_ in physical if t==relation}
        identity=f"định danh lớp {next(iter(s))}" if len(s)==1 else "—"
        lines.append(f"| {relation} | {field} | {source} | {categories.get(relation,'ngoài tensor')} | {identity} |")
    lines.extend(["","| Kiểu | Nguồn | Đích | Cạnh snapshot | Cạnh tensor V0 |","|---|---|---|---:|---:|"])
    for t,s,d in sorted(set(physical)|set(used)):
        if t not in FIELDS:
            raise ValueError(f"Unclassified relation {t}")
        lines.append(f"| {t} | {s} | {d} | {physical[t,s,d]} | {used[t,s,d]} |")
    with (RUN/"provenance.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")
    write(RUN/"provenance.json",{"categories":categories,"rows":1508,"edges":[
        {"relation":t,"source":s,"target":d,"snapshot":physical[t,s,d],"tensor":used[t,s,d]}
        for t,s,d in sorted(set(physical)|set(used))]})
    status("Relation-type v1 provenance sealed before fitting.")


if __name__=="__main__":
    provenance()
