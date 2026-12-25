"""Raw-feature adapters for GNN0-I, GNN1-I and GNN2-I."""
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import torch

from gnn1_precutoff_telemetry import FEATURES as PRE_FEATURES
from independent_v1_data import development, graph_inputs
from split_v2_sprint_common import DATASET, family, key, read
from train_gnn2_dkg_26_proxy import anomaly_inputs_for_root
from train_split_v2_gnn1 import rf_features


@dataclass
class Example:
    x: np.ndarray
    edges: np.ndarray
    target: np.ndarray
    label: int
    keys: str
    bundle: str
    original_split: str
    record: dict
    baseline: np.ndarray
    candidate_ids: tuple = ()


def example(row, split, x, edges, target, label, baseline, candidate_ids=()):
    return Example(np.asarray(x, dtype=np.float32), np.asarray(edges, dtype=np.int64).reshape(2,-1),
                   np.asarray(target,dtype=np.int64),int(label),key(row["group_id"]),row["source_bundle"],
                   split,row,np.asarray(baseline,dtype=np.float32),candidate_ids)


def concatenate_frames(frames,width):
    edges=[]; values=[]; target=[]; offset=0
    for frame in frames:
        f=frame.node_features[:,:width].numpy()
        values.append(f)
        target.extend((frame.target_rows+offset).tolist())
        edges.append(frame.edge_index.numpy()+offset)
        offset+=len(f)
    return np.concatenate(values),np.concatenate(edges,axis=1),np.asarray(target)


def drifts(series):
    delta=np.diff(series,axis=0,prepend=series[:1])
    prior=series[:-1]
    z=(series[-1]-prior.mean(0))/np.maximum(.05,prior.std(0))
    return np.clip(delta,-20,20),np.clip(z,-20,20)


def task_inputs(task, rows, split, source, mode=None):
    classes=sorted(read(DATASET/"report.json")["classes"])
    width=len(source["model_feature_columns"])
    output=[]
    if task in ("gnn0","gnn1"):
        histories,y,_,width=graph_inputs(rows,source)
        reference=rf_features([r for r,_ in rows])
        for i,((row,_),frames) in enumerate(zip(rows,histories,strict=True)):
            if task=="gnn0":
                x,e,target=concatenate_frames(frames,width)
                own=x[target]
                neighbors=[]
                for j in target:
                    ix=np.unique(np.r_[e[1,e[0]==j],e[0,e[1]==j]])
                    neighbors.append(x[ix].mean(0) if len(ix) else np.zeros(width))
                baseline=np.r_[own.flatten(),np.asarray(neighbors).flatten()]
                output.append(example(row,split[i],x,e,target,classes.index(row["target_entity_class"]),baseline))
            else:
                n=width if mode=="telemetry_only" else (
                    width+len(PRE_FEATURES) if mode=="no_context" else frames[0].node_features.shape[1])
                raw=np.concatenate([f.node_features[f.target_rows,:n].numpy() for f in frames],axis=0)
                delta,_=drifts(raw[:,:width])
                x=np.concatenate((raw,delta),axis=1)
                output.append(example(row,split[i],x,np.empty((2,0)),[2],y[i],reference[i]))
        return output,classes
    for i,(row,approval) in enumerate(rows):
        if approval["proposed_label"]!="fault" or approval["label_pointer"]!="/phases/fault/confirmed":
            continue
        desc=anomaly_inputs_for_root(DATASET,row,classes,width)
        if desc is None:
            continue
        h=desc["gnn1_history"]
        series=np.stack([f.node_features[f.target_rows,:width].numpy() for f in h])
        delta,z=drifts(series)
        e=desc["edge_index"].numpy()
        adj=defaultdict(set)
        for a,b in e.T.tolist():
            adj[a].add(b);adj[b].add(a)
        n=series.shape[1]
        observed_excursion=np.abs(delta[-1,:,0])
        distance=np.full(n,n+1,dtype=np.float32)
        if np.any(observed_excursion>1e-5):
            seed=int(observed_excursion.argmax())
            distance[seed]=0
            queue=deque([seed])
            while queue:
                at=queue.popleft()
                for neighbor in adj[at]:
                    if distance[neighbor]>distance[at]+1:
                        distance[neighbor]=distance[at]+1
                        queue.append(neighbor)
        near=np.vstack([series[-1,list(sorted(adj[j]))].mean(0) if adj[j] else np.zeros(width) for j in range(n)])
        raw=np.column_stack((series.transpose(1,0,2).reshape(n,-1),delta[-1],z,distance,
                             [len(adj[j]) for j in range(n)],near))
        # Per-candidate-set normalization is deterministic and uses only contemporaneous feature rows.
        x=np.clip((raw-raw.mean(0))/np.maximum(.05,raw.std(0)),-20,20)
        output.append(example(row,split[i],x,e,np.arange(n),desc["root_index"],x,desc["candidate_ids"]))
    return output,classes
