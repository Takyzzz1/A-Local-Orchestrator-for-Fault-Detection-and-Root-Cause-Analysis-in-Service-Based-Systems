"""Prompt B, using only the committed Prompt A pairs and their OOF sources."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from torch import nn
from torch_geometric.nn import global_mean_pool

import train_base_models as base
from gatv2_shared_encoder import EncoderConfig, SharedEncoder


gat = base.gat
OUT = Path('experiments/logrca-fusion-dense-20261209')
MASKS = {'real':'GATv2_FULL', 'no_edge':'GATv2_no_edge',
         'shuffled':'GATv2_shuffled', 'no_gat':None}


def lock():
    base.lock()
    for p in (OUT/'PREREG_PROMPT_B.md',OUT/'PROMPT_B_INPUTS.sha256'):
        if subprocess.check_output(['git','show',f'HEAD:{p.as_posix()}'])!=p.read_bytes():
            raise ValueError(f'Uncommitted Prompt B registration: {p}')
    for manifest in (OUT/'PROMPT_B_INPUTS.sha256',base.OUT/'PROMPT_A_ARTIFACTS.sha256'):
        for line in manifest.read_text().splitlines():
            sha,p=line.split(maxsplit=1)
            if gat.digest(p)!=sha:
                raise ValueError(f'Input SHA-256 differs: {p}')


def key(k):
    return tuple(k) if isinstance(k,list) else k


def as_rows(logits,keys):
    if any(len(v)!=len(keys) for v in logits.values()):
        raise ValueError('Logit length differs from observation keys')
    return {key(k):{s:np.asarray(values[i],dtype=np.float64) for s,values in logits.items()}
            for i,k in enumerate(keys)}


def load(path):
    doc=base.report.payload(path)
    source=Path(doc['source']['path'])
    if gat.digest(source)!=doc['source']['sha256']:
        raise ValueError('Source GAT checksum differs')
    aux=base.report.payload(source)
    for field in ('dataset','task','axis','outer','seed','fit','val','keys','node_ids','target_mapping','snapshot','depth','k','alpha'):
        if doc[field]!=aux[field]:
            raise ValueError(f'Prompt A lineage mismatch: {field}')
    base.validate_oof(aux)
    if doc['logits']['GATv2_FULL']!=aux['logits'][f"full:{doc['depth']}"]:
        raise ValueError('Prompt A selected-depth logits replaced')
    val=as_rows(doc['logits'],doc['keys'])
    fit={}
    for paired,original in zip(doc['oof'],aux['oof'],strict=True):
        for field in ('train','predict','keys','depth','k','alpha'):
            if paired[field]!=original[field]:
                raise ValueError(f'OOF provenance differs: {field}')
        for name,flag in MASKS.items():
            if flag is not None:
                old={'real':'full','no_edge':'isolated','shuffled':'shuffled'}[name]
                if paired['logits'][flag]!=original['logits'][old]:
                    raise ValueError('OOF edge-mask logits replaced')
                expected=f"full:{doc['depth']}" if old=='full' else old
                if doc['logits'][flag]!=aux['logits'][expected]:
                    raise ValueError('Validation edge-mask logits replaced')
        rows=as_rows(paired['logits'],paired['keys'])
        if set(fit)&set(rows):
            raise ValueError('Repeated OOF prediction key')
        if doc['task']=='impact':
            for k,z in zip(paired['keys'],original['max_z'],strict=True):
                rows[key(k)]['max_z']=np.asarray(z)
        fit.update(rows)
    if doc['task']=='impact':
        for k,z in zip(doc['keys'],aux['max_z'],strict=True):
            val[key(k)]['max_z']=np.asarray(z)
    return doc,fit,val


def alignment(a,b):
    if a['snapshot']!='early' or b['snapshot']!='early':
        return False
    if any(a[k]!=b[k] for k in ('dataset','axis','outer','seed','fit','val','keys','node_ids')):
        return False
    return ([(x['train'],x['predict'],x['keys']) for x in a['oof']] ==
            [(x['train'],x['predict'],x['keys']) for x in b['oof']])


def channels(row,condition):
    selected=MASKS[condition]
    return {name:score for name,score in row.items()
            if not name.startswith('GATv2_') or name==selected}


def design_rows(rows,keys,condition,other=None):
    def design(row):
        return [np.atleast_2d(v[:,None] if v.ndim==1 else v)
                for v in channels(row,condition).values()]
    return [np.column_stack(design(rows[key(k)])+([] if other is None else design(other[key(k)])))
            for k in keys]


class Dense(nn.Module):
    def __init__(self,width,outputs,task,kind):
        super().__init__()
        self.task=task
        self.kind=kind
        self.encoder=(nn.Sequential(nn.Linear(width,32),nn.ELU(),nn.Dropout(.10)) if kind=='dense'
                      else SharedEncoder(width,EncoderConfig(depth=1,jk=False,virtual=False,width=32)))
        self.head=nn.Linear(32,outputs)

    def forward(self,graph):
        h=self.encoder(graph.x) if self.kind=='dense' else self.encoder(graph)
        if self.task=='fault':
            h=global_mean_pool(h,graph.batch)
        z=self.head(h)
        return z.squeeze(-1) if self.task in ('root','fault') else z


def edges(task,dataset,k,condition):
    case=k[0] if task=='fault' else k
    if dataset=='rcaeval':
        return gat.ROLE['rows'][case][2] if task=='role' else gat.rw.TEMP['data'][case]['edges']
    return list(gat.corpus.windows(gat.CORPUS[case]))[1][2]


def fit_p3(doc,fit,val,fit_keys,val_keys,y,condition,kind):
    task,dataset,seed=doc['task'],doc['dataset'],doc['seed']
    concat=np.concatenate(fit)
    center=concat.mean(0)
    scale=concat.std(0)
    scale=np.where(scale>1e-8,scale,1.)

    def make(rows,keys):
        result=[]
        for x,k in zip(rows,keys,strict=True):
            graph_edges=[] if kind=='dense' or task=='fault' else edges(task,dataset,k,condition)
            size=len(doc['node_ids'][k[0] if task=='fault' else k])
            if task=='fault' and kind=='gatv2':
                graph_edges=edges(task,dataset,k,condition)
                x=np.repeat(x,size,axis=0)
            disposition={'real':'real','no_edge':'edge_free','shuffled':'shuffled','no_gat':'real'}[condition]
            edge=gat.rw.app.Features(str(k),np.clip((x-center)/scale,-20,20),graph_edges)
            result.append(gat.rw.app.make_data(edge,disposition,seed))
        return result

    a,b=make(fit,fit_keys),make(val,val_keys)
    outputs=1 if task in ('root','fault') else y[0].shape[-1] if task=='impact' else len(doc['target_mapping'])
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Dense(a[0].x.shape[1],outputs,task,kind)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for _ in range(15):
        gat.rw.app.check_resources(OUT)
        for ix,d in gat.rw.app.batches(a,rng.permutation(len(a)).tolist()):
            optimizer.zero_grad(set_to_none=True)
            logits=model(d)
            target=[y[i] for i in ix]
            if task=='root' and dataset=='corpus':
                candidate=torch.stack([s[:3] for s in logits.split(d.ptr.diff().tolist())])
                loss=nn.functional.cross_entropy(candidate,torch.tensor(target))
            else:
                loss=gat.rw.app.loss(task,logits,target,d.ptr)
            if loss is not None:
                loss.backward()
                optimizer.step()
    output=[]
    with torch.inference_mode():
        model.eval()
        for _,d in gat.rw.app.batches(b,list(range(len(b)))):
            z=model(d)
            output.extend(z.tolist() if task=='fault' else [s.numpy() for s in z.split(d.ptr.diff().tolist())])
    return output


def zscore(a,axis):
    sd=a.std(axis=axis,keepdims=True)
    return (a-a.mean(axis=axis,keepdims=True))/np.where(sd>1e-8,sd,1.)


def p1_data(task,dataset,fit,val,fit_keys,val_keys,condition):
    names=list(channels(fit[key(fit_keys[0])],condition))
    def matrix(store,keys):
        out=[]
        for k in keys:
            row=store[key(k)]
            parts=[row[n] for n in names]
            if task=='fault':
                a=np.asarray(parts).reshape(-1)
            elif task=='root':
                a=zscore(np.column_stack(parts)[:3 if dataset=='corpus' else None],0)
            elif task=='role':
                a=zscore(np.stack(parts,axis=-1),1)
            else:
                logits=row[names[0]]
                parts=[np.broadcast_to(s[:,None],logits.shape) if s.ndim==1 else s for s in parts]
                a=zscore(np.stack(parts,axis=-1),0)
            out.append(a)
        return out
    x,v=matrix(fit,fit_keys),matrix(val,val_keys)
    if task=='fault':
        x,v=np.asarray(x),np.asarray(v)
        center=x.mean(0)
        scale=np.where(x.std(0)>1e-8,x.std(0),1.)
        x,v=(x-center)/scale,(v-center)/scale
    return x,v,names


def p1_fit(task,x,y):
    size=x[0].shape[-1]
    if task=='root':
        n,m=len(x),max(map(len,x))
        a=np.zeros((n,m,size))
        mask=np.zeros((n,m),bool)
        for i,row in enumerate(x):
            a[i,:len(row)]=row
            mask[i,:len(row)]=True
        target=np.asarray(y,dtype=int)
    elif task=='role':
        a,target=np.concatenate(x),np.concatenate(y)
        mask=np.ones(a.shape[:2],bool)
    elif task=='impact':
        cases=[(row[t>=0],t[t>=0]) for row,t in zip(x,y,strict=True) if (t>=0).any()]
        if not cases:
            return np.zeros(size)
        a=np.concatenate([q for q,_ in cases])
        target=np.concatenate([t for _,t in cases])
        weight=np.concatenate([np.full(len(t),1/(len(cases)*len(t))) for _,t in cases])
    else:
        a,target=np.asarray(x),np.asarray(y)
        weight=np.full(len(target),1/len(target))

    if task in ('root','role'):
        ix=np.arange(len(target))
        def objective(w):
            z=np.where(mask,a@w,-np.inf)
            norm=logsumexp(z,axis=1)
            grad=np.einsum('ij,ijk->ik',np.exp(z-norm[:,None]),a)-a[ix,target]
            return np.mean(norm-z[ix,target])+.005*(w@w),grad.mean(0)+.01*w
    else:
        def objective(w):
            z=a@w
            return weight@(np.logaddexp(0,z)-target*z)+.005*(w@w),((expit(z)-target)*weight)@a+.01*w
    opt=minimize(objective,np.ones(size)/size,jac=True,method='L-BFGS-B',
                 bounds=[(0,None)]*size,options={'maxiter':100,'ftol':1e-9})
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError(f'P1 failed to converge: {opt.message}')
    return opt.x


def ci_weights(task,dataset,x,y,keys,seed,names):
    grouped=defaultdict(list)
    for i,k in enumerate(keys):
        c=k[0] if task=='fault' else k
        grouped[gat.scope_key(task,dataset,c)].append(i)
    blocks=list(grouped.values())
    rng=np.random.default_rng(seed)
    draws=[]
    for _ in range(100):
        indices=[i for j in rng.integers(len(blocks),size=len(blocks)) for i in blocks[j]]
        if task=='fault' and len({y[i] for i in indices})<2:
            continue
        draws.append(p1_fit(task,[x[i] for i in indices],[y[i] for i in indices]))
    return dict(zip(names,np.quantile(draws,[.025,.975],axis=0).T.tolist(),strict=True)) if draws else {}


def evaluate(path):
    gat.rw.app.check_resources(OUT)
    target=OUT/path.name.replace('BASE-','FUSION-',1)
    if base.complete(target):
        return
    doc,fit,val=load(path)
    task,dataset,seed=doc['task'],doc['dataset'],doc['seed']
    fit_keys,y=base.report.truth(task,dataset,doc['fit'])
    val_keys,vy=base.report.truth(task,dataset,doc['val'])
    partner_fit=partner_val=None
    partner=None
    if task in ('root','impact'):
        other='impact' if task=='root' else 'root'
        other_path=path.with_name(path.name.replace(f'-{task}-',f'-{other}-',1))
        p,a,b=load(other_path)
        if alignment(doc,p):
            partner,partner_fit,partner_val=other,a,b
    scores={}
    predictions={}
    weights={}
    for condition in MASKS:
        x,v,names=p1_data(task,dataset,fit,val,fit_keys,val_keys,condition)
        w=p1_fit(task,x,y)
        p=[a@w for a in v]
        name=f'P1/{condition}'
        scores[name]=gat.metrics(task,dataset,val_keys,p,vy)
        predictions[name]=gat.freeze_value(p)
        weights[name]=dict(values=dict(zip(names,w.tolist(),strict=True)),
                          ci95=ci_weights(task,dataset,x,y,fit_keys,seed,names) if condition=='real' else {})
        a=design_rows(fit,fit_keys,condition,partner_fit)
        b=design_rows(val,val_keys,condition,partner_val)
        for kind in ('dense','gatv2'):
            p=fit_p3(doc,a,b,fit_keys,val_keys,y,condition,kind)
            name=f'P3-{kind}/{condition}'
            scores[name]=gat.metrics(task,dataset,val_keys,p,vy)
            predictions[name]=gat.freeze_value(p)
    base.write(target,dict(dataset=dataset,task=task,seed=seed,axis=doc['axis'],outer=doc['outer'],
                           depth=doc['depth'],partner=partner,keys=doc['keys'],scores=scores,
                           logits=predictions,weights=weights,source_sha256=gat.digest(path)))
    print(target.name,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',choices=('rcaeval','corpus'))
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    lock()
    dataset=args.dataset
    _,ram=gat.rw.app.check_resources(OUT)
    temporal=gat.rw.temporal_data() if dataset=='rcaeval' else {'targets':{}}
    cr=list(gat.corpus.inputs()) if dataset=='corpus' else []
    role=gat.role_inputs() if dataset=='rcaeval' else {}
    paths=sorted(base.OUT.glob(f'BASE-{dataset}-*.json'))
    if len(paths)!=(135 if dataset=='rcaeval' else 45):
        raise ValueError('Incomplete Prompt A seed roster')
    workers=max(1,min(args.workers,int((ram/2**30-3.5)/1.0)))
    with ProcessPoolExecutor(max_workers=workers,initializer=gat.datasets_init,
                             initargs=(temporal,cr,role)) as pool:
        list(pool.map(evaluate,paths))


if __name__=='__main__':
    main()
