"""GATv2 heads and label-blind batching shared by the application experiments."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import global_max_pool, global_mean_pool

from pretrain_rcaeval_gnn_app import Encoder
from replay_rcaeval_blind_dev import BASE
from rcaeval_disk_guard import check_resources
from run_rcaeval_phase_b import shuffle

SEEDS=(1305,1306,1307)


@dataclass
class Features:
    case: str
    x: np.ndarray
    edges: list


class AppModel(nn.Module):
    def __init__(self, task, width, classes=1):
        super().__init__()
        self.task=task
        self.adapter=nn.Linear(width,14)
        self.encoder=Encoder()
        self.head=nn.Linear(32 if task=="fault" else 16,classes)

    def embeddings(self,d):
        return self.encoder(self.adapter(d.x),d.edge_index)

    def forward(self,d):
        h=self.embeddings(d)
        if self.task=="fault":
            h=torch.cat((global_mean_pool(h,d.batch),global_max_pool(h,d.batch)),dim=1)
        value=self.head(h)
        return value.squeeze(-1) if value.shape[-1]==1 else value


def make_data(features,condition,seed):
    if set(vars(features))!={"case","x","edges"}:
        raise ValueError("Prediction expects label-free metadata")
    e=[tuple(x) for x in features.edges]
    if condition=="edge_free":
        e=[]
    elif condition=="shuffled":
        import hashlib
        salt=int(hashlib.sha256(features.case.encode()).hexdigest()[:8],16)
        e=shuffle(e,seed+salt)[0]
    x=torch.as_tensor(features.x,dtype=torch.float32)
    edge=torch.as_tensor(e,dtype=torch.long).reshape(-1,2).T.contiguous()
    if not len(x) or not torch.isfinite(x).all():
        raise ValueError(f"Empty/invalid prediction features: {features.case}")
    return Data(x=x,edge_index=edge)


def batches(items, itinerary, size=64):
    for start in range(0,len(itinerary),size):
        ix=itinerary[start:start+size]
        yield ix,Batch.from_data_list([items[i] for i in ix])


def loss(task, logits, target, ptr):
    if task=="fault":
        return nn.functional.binary_cross_entropy_with_logits(logits,torch.tensor(target,dtype=torch.float32))
    if task=="root":
        return torch.stack([-logit.log_softmax(dim=0)[idx] for logit,idx in
                            zip(logits.split(ptr.diff().tolist()),target,strict=True)]).mean()
    labels=torch.as_tensor(np.concatenate(target))
    if task=="role":
        return nn.functional.cross_entropy(logits,labels.long(),ignore_index=-1)
    mask=labels>=0
    if not mask.any():
        return None
    return nn.functional.binary_cross_entropy_with_logits(logits[mask],labels[mask].float())


def fit(task,features,labels,condition,seed,epochs,*,classes=1,encoder=None):
    if len(features)!=len(labels) or not features:
        raise ValueError("Missing training scope")
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    arrays=[make_data(x,condition,seed) for x in features]
    model=AppModel(task,arrays[0].x.shape[-1],classes)
    if encoder is not None:
        model.encoder.load_state_dict(encoder)
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for _ in range(epochs):
        check_resources(BASE)
        model.train()
        for ix,d in batches(arrays,rng.permutation(len(arrays)).tolist()):
            optim.zero_grad(set_to_none=True)
            v=loss(task,model(d),[labels[i] for i in ix],d.ptr)
            if v is not None:
                v.backward()
                optim.step()
    return model.eval()


def predict(model,features,condition="real",seed=1305):
    items=[make_data(x,condition,seed) for x in features]
    scores=[]
    with torch.no_grad():
        for _,d in batches(items,list(range(len(items)))):
            v=model(d)
            if model.task=="fault":
                scores.extend(v.sigmoid().tolist())
            else:
                if model.task=="role":
                    v=v.softmax(dim=1)
                elif model.task=="impact":
                    v=v.sigmoid()
                scores.extend(x.numpy() for x in v.split(d.ptr.diff().tolist()))
    return scores


def verify_manifest(directory, name):
    import hashlib

    for row in (directory / name).read_text(encoding="utf-8").splitlines():
        digest, relative = row.split(maxsplit=1)
        with (directory / relative).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checkpoint digest mismatch: {relative}")
