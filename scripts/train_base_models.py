"""Prompt A: match an edge-independent MLP and RF sources to sealed development P0 logits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import global_max_pool, global_mean_pool

import report_rw_shared_encoder as report
import run_rw_shared_encoder as gat


OUT = Path('experiments/logrca-base-dense-20261209')
GAT_VARIANTS = {'GATv2_FULL': 'full', 'GATv2_no_edge': 'isolated',
                'GATv2_no_call': 'edge_free', 'GATv2_shuffled': 'shuffled'}


class NodeMLP(nn.Module):
    """Use the same node attributes as FULL, without reading edge_index."""
    def __init__(self,width,task,outputs):
        super().__init__()
        self.task=task
        self.layers=nn.Sequential(nn.Linear(width,16),nn.ELU(),nn.LayerNorm(16),
                                  nn.Linear(16,16),nn.ELU(),nn.LayerNorm(16))
        self.head=nn.Linear(32 if task=='fault' else 16,outputs)

    def forward(self,graph):
        x=self.layers(graph.x)
        if self.task=='fault':
            x=torch.cat((global_mean_pool(x,graph.batch),global_max_pool(x,graph.batch)),dim=1)
        z=self.head(x)
        return z.squeeze(-1) if self.task in ('fault','root') else z


def lock():
    gat.lock()
    manifest=OUT/'PROMPT_A_INPUTS.sha256'
    for p in (OUT/'PREREG_PROMPT_A.md',manifest):
        if subprocess.check_output(['git','show',f'HEAD:{p.as_posix()}'])!=p.read_bytes():
            raise ValueError(f'Prompt A registration not committed: {p}')
    for line in manifest.read_text().splitlines():
        sha,path=line.split(maxsplit=1)
        if gat.digest(path)!=sha:
            raise ValueError(f'Prompt A input checksum mismatch: {path}')


def validate_oof(doc):
    fit,val=doc['fit'],doc['val']
    task,dataset=doc['task'],doc['dataset']
    expected_fit,expected_val=expected_scope(doc)
    report.same_scope(doc,expected_fit,expected_val)
    # Also reject unexpected mappings or a second version of a case catalog.
    if doc['node_ids']!=gat.node_ids(task,dataset,fit+val):
        raise ValueError('GATv2 catalog does not match the locked node order')
    get=lambda v:set(gat.groups(task,dataset,v))
    if set(fit)&set(val) or get(fit)&get(val):
        raise ValueError('GATv2 fit and val share cases or groups')
    seen=set()
    for block in doc['oof']:
        a,b=block['train'],block['predict']
        if set(a)|set(b)!=set(fit) or get(a)&get(b) or set(b)&seen:
            raise ValueError('GATv2 logits are not group-held OOF')
        seen.update(b)
        keys,_=report.truth(task,dataset,b)
        true_keys=[list(v) for v in keys] if task=='fault' else keys
        if true_keys!=block['keys']:
            raise ValueError('GATv2 OOF keys or slot order differ')
        if not set(GAT_VARIANTS.values())<=set(block['logits']):
            raise ValueError('Missing registered GATv2 OOF edge mask')
    if seen!=set(fit):
        raise ValueError('Incomplete GATv2 cross-fit')


def expected_scope(doc):
    task,dataset,axis,outer=(doc[k] for k in ('task','dataset','axis','outer'))
    if task=='role' and dataset=='rcaeval':
        return [s for s in sorted(gat.ROLE['rows']) if s!=outer],[outer]
    if dataset=='corpus':
        ids=list(gat.CORPUS)
        return ([c for c in ids if gat.CORPUS[c]['family']!=outer],
                [c for c in ids if gat.CORPUS[c]['family']==outer])
    registered=gat.rw.blind.read(gat.rw.blind.PHASE/'SPLITS.json')['folds']
    selected,=[f for f in registered if (f['axis'],f['outer'])==(axis,outer)]
    return selected['fit'],selected['val']


def mlp(task,dataset,train,val,k,alpha,seed):
    x,y=gat.features(train[0],val[0],'full',k,alpha,seed)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    width=len(gat.ROLE['classes']) if task=='role' else 3 if task=='impact' and dataset=='rcaeval' else 1
    model=NodeMLP(x[0].x.shape[1],task,width)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for _ in range(gat.EPOCHS):
        gat.rw.app.check_resources(OUT)
        for indexes,graph in gat.rw.app.batches(x,rng.permutation(len(x)).tolist()):
            optimizer.zero_grad(set_to_none=True)
            raw=model(graph)
            labels=[train[2][ix] for ix in indexes]
            if task=='root' and dataset=='corpus':
                candidate=torch.stack([s[:3] for s in raw.split(graph.ptr.diff().tolist())])
                loss=nn.functional.cross_entropy(candidate,torch.tensor(labels))
            else:
                loss=gat.rw.app.loss(task,raw,labels,graph.ptr)
            if loss is not None:
                loss.backward()
                optimizer.step()
    output=[]
    with torch.inference_mode():
        model.eval()
        for _,graph in gat.rw.app.batches(y,list(range(len(y)))):
            z=model(graph)
            output.extend(z.tolist() if task=='fault' else [v.numpy() for v in z.split(graph.ptr.diff().tolist())])
    return output


def rf_log_score(p):
    a=np.clip(p,1e-6,1-1e-6)
    return np.log(a)-np.log1p(-a)


def rf(task,dataset,train,val,seed,existing=None):
    if existing is not None:
        return 'RF_full',[rf_log_score(v) for v in existing]
    to_features=lambda rows:[gat.rw.app.Features(c,x,e) for c,x,e,*_ in rows]
    a,b=(to_features(rows[0]) for rows in (train,val))
    if task=='role':
        model=gat.rw.blind.phase.model().set_params(random_state=seed)
        model.fit(np.concatenate([x.x for x in a]),np.concatenate(train[2]))
        scores=[]
        for row in b:
            votes=np.full((len(row.x),len(gat.ROLE['classes'])),1e-6)
            votes[:,model.classes_]=model.predict_proba(row.x)
            scores.append(np.log(np.maximum(votes,1e-6)))
        return 'RF_STRICT',scores
    learner=gat.corpus.rf if dataset=='corpus' else gat.rw.rf_scores
    return 'RF_diagnostic',[rf_log_score(v) for v in learner(task,a,b,train[2],seed)]


def write(path,doc):
    with path.open('x',encoding='utf-8',newline='\n') as out:
        json.dump(doc,out,allow_nan=False,separators=(',',':'))
    with path.with_suffix('.sha256').open('x',encoding='ascii') as out:
        out.write(gat.digest(path)+'\n')


def run_seed(source,target):
    gat.rw.app.check_resources(OUT)
    doc=report.payload(source)
    validate_oof(doc)
    task,dataset,seed=(doc[k] for k in ('task','dataset','seed'))
    fit,val=doc['fit'],doc['val']
    raw=doc['logits']
    gat_val={name:raw[f"full:{doc['depth']}" if key=='full' else key] for name,key in GAT_VARIANTS.items()}
    train,test=gat.rows(task,dataset,fit,val,seed)
    val_mlp=mlp(task,dataset,train,test,doc['k'],doc['alpha'],seed)
    cols,rf_values=rf(task,dataset,train,test,seed,doc['auxiliary'].get('RF_full'))
    joined=[]
    for b in doc['oof']:
        train,test=gat.rows(task,dataset,b['train'],b['predict'],seed)
        result=mlp(task,dataset,train,test,b['k'],b['alpha'],seed)
        col,reference=rf(task,dataset,train,test,seed,b['logits'].get('RF_full'))
        if col!=cols:
            raise ValueError('RF mapping differs between fit and val')
        logits={key:b['logits'][v] for key,v in GAT_VARIANTS.items()}
        logits.update(MLP=gat.freeze_value(result))
        logits[col]=gat.freeze_value(reference)
        joined.append(dict(train=b['train'],predict=b['predict'],keys=b['keys'],logits=logits,
                           k=b['k'],alpha=b['alpha'],depth=b['depth']))
    val_logits={**gat_val,'MLP':gat.freeze_value(val_mlp),cols:gat.freeze_value(rf_values)}
    k,y=report.truth(task,dataset,val)
    doc_out={key:doc[key] for key in ('dataset','task','seed','fit','val','axis','outer','node_ids',
                                     'keys','target_mapping','snapshot','k','alpha','depth')}
    doc_out.update(oof=joined,logits=val_logits,scores={**doc['scores'],
                       'MLP':gat.metrics(task,dataset,k,val_mlp,y),cols:gat.metrics(task,dataset,k,rf_values,y)},
                   source={'path':source.as_posix(),'sha256':gat.digest(source)},
                   max_z=doc['max_z'],ppr=doc['ppr'])
    write(target,doc_out)
    print(target.name,flush=True)


def complete(path):
    if path.is_file():
        report.payload(path)
        return True
    if path.with_suffix('.sha256').is_file():
        raise ValueError(f'Orphan checksum: {path}')
    return False


def sources(task,dataset):
    paths=sorted(gat.OUT.glob(f'STEP2-{dataset}-{task}-*.json'))
    for source in paths:
        if source.name.endswith('-DONE.json') or not source.with_suffix('.sha256').exists():
            continue
        target=OUT/source.name.replace('STEP2-','BASE-',1)
        if not complete(target):
            yield source,target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('root','impact','fault','role'))
    parser.add_argument('--corpus',choices=('rcaeval','corpus'),required=True)
    parser.add_argument('--ready',action='store_true',help='Process currently checksum-complete GATv2 seeds only.')
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    lock()
    _,ram=gat.rw.app.check_resources(OUT)
    d,t=args.corpus,args.task
    if t=='role' and d=='corpus':
        raise SystemExit('BLOCKED: Corpus B lacks matching L1/L2_COARSE ground truth')
    jobs=list(sources(t,d))
    expected=3*(3 if t=='role' else 14 if d=='rcaeval' else 5)
    completed=list(OUT.glob(f'BASE-{d}-{t}-*.json'))
    if not args.ready and len(jobs)+len(completed)!=expected:
        raise SystemExit(f'Incomplete registered GATv2 inputs: {len(jobs)+len(completed)}/{expected}')
    if not jobs:
        print(f'{d}/{t}: no new completed GATv2 inputs',flush=True)
        return
    temporal=gat.rw.temporal_data() if d=='rcaeval' and t!='role' else {'targets':{}}
    corpus=list(gat.corpus.inputs()) if d=='corpus' else []
    role=gat.role_inputs() if t=='role' else {}
    workers=max(1,min(args.workers,len(jobs),int((ram/2**30-3.5)/.8)))
    if workers==1:
        gat.datasets_init(temporal,corpus,role)
        for source,target in jobs:
            run_seed(source,target)
    else:
        with ProcessPoolExecutor(max_workers=workers,initializer=gat.datasets_init,
                                 initargs=(temporal,corpus,role)) as pool:
            futures=[pool.submit(run_seed,a,b) for a,b in jobs]
            for f in futures:
                f.result()


if __name__=='__main__':
    main()
