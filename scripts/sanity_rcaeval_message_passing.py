"""Smoke-test production message passing with synthetic inputs and public topology."""
import csv
import json
import subprocess
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch_geometric.nn import SAGEConv

import train_rcaeval_full_dev as project
from rcaeval_disk_guard import check_resources


OUT = Path('runs/rcaeval-v2/gnn-app/sanity')
SEEDS = (1305,1306,1307)
MOTIFS = {
    'OB': (('loadgenerator','frontend','adservice'),
           ('loadgenerator','frontend','cartservice','redis-cart'),
           (('loadgenerator','frontend','adservice'),('checkoutservice','cartservice','redis-cart'))),
    'SS': (('front-end','carts','carts-db'),
           ('front-end','orders','shipping','rabbitmq'),
           (('front-end','catalogue','catalogue-db'),('orders','shipping','rabbitmq'))),
    'TT': (('ts-cancel-service','ts-order-service','ts-station-service'),
           ('ts-travel-plan-service','ts-travel-service','ts-basic-service','ts-price-service'),
           (('ts-cancel-service','ts-order-service','ts-station-service'),
            ('ts-travel-plan-service','ts-travel-service','ts-basic-service'))),
}


class SageRanker(project.ResidualRanker):
    def __init__(self,depth):
        super().__init__('GNN2','flat',2,depth,16,.1)
        self.convs = torch.nn.ModuleList(SAGEConv(16,16) for _ in range(depth))


def distance(edges,start,end):
    forward=defaultdict(list)
    for u,v in edges:
        forward[u].append(v)
    seen={start}
    queue=deque([(start,0)])
    while queue:
        u,d=queue.popleft()
        if u==end:
            return d
        for v in forward[u]:
            if v not in seen:
                queue.append((v,d+1))
                seen.add(v)
    return float('inf')


def topologies():
    edges=defaultdict(set)
    with (OUT/'TOPOLOGY.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            edges[r['system']].add((r['caller'],r['callee']))
    result={}
    for s,paths in edges.items():
        ids=sorted({v for e in paths for v in e})
        index={v:i for i,v in enumerate(ids)}
        e=sorted((index[u],index[v]) for u,v in paths)
        motifs=[tuple(index[n] for n in x) for x in MOTIFS[s][:2]]
        motifs.append([tuple(index[n] for n in x) for x in MOTIFS[s][2]])
        for t,m in enumerate(motifs[:2],2):
            assert all((u,v) in e for u,v in zip(m,m[1:]))
            assert len(set(m))==len(m) and distance(e,m[0],m[-1])==t
        for j,(r,o,c) in enumerate(motifs[2]):
            other=motifs[2][1-j]
            assert c not in (r,o,*other) and (r,o) in e and (o,c) in e
            assert distance(e,c,r)>2 and distance(e,c,other[0])>2
            assert distance(e,r,c)==2 and distance(e,other[0],c)>2
        result[s]=(ids,e,motifs)
    assert set(result)==set(MOTIFS)
    return result


def generate(task,graph,seed,partition):
    rng=np.random.default_rng(seed+{'train':10_000,'test':20_000}[partition])
    result=[]
    for s,(ids,edges,motifs) in sorted(graph.items()):
        for i in range(192 if partition=='train' else 128):
            x=rng.uniform(0,4,size=(len(ids),2,7))
            if task in ('T1','T2'):
                path=motifs[0 if task=='T1' else 1]
                carrier,owner,target=path[0],path[1],path[-1]
                hidden=rng.random((len(ids),2))<(0.5 if task=='T1' else 1-np.sqrt(.5))
                width=1 if task=='T1' else 2
                x[carrier,:,0:width]=2+24*hidden[owner,:width]
                label=int(hidden[owner,:width].any())
                candidates=[target]
                carriers=[carrier]
            else:
                paths=motifs[2]
                label=int(rng.integers(2))
                candidates=[p[0] for p in paths]
                carriers=[p[2] for p in paths]
                for j,p in enumerate(paths):
                    x[p[2],:,0]=rng.uniform(24,28) if j==label else rng.uniform(2,6)
            assert set(candidates).isdisjoint(carriers)
            truth=candidates[label] if task=='T3' else candidates[0]
            name=f'{task}-{partition}-{s}-{seed}-{i}'
            record=(name,truth,edges,np.ones((len(ids),7)),x,None)
            result.append(dict(system=s,case=name,record=record,candidates=candidates,carriers=carriers,label=label))
    return result


def built(rows,seed,condition,direction):
    result=[]
    for r in rows:
        name,target,edges,anchor,frames,_=r['record']
        if direction=='reverse':
            edges=[(b,a) for a,b in edges]
        d=project.assemble([(name,target,edges,anchor,frames,None)],condition,seed,'GNN2')[0]
        result.append(d)
    return result


def raw_logits(model,d):
    x=torch.cat([d.base,d.x.flatten(1)],dim=1)
    return model.head(model.encode(x,d.edge_index)).flatten()


def fit_eval(task,train,test,seed,architecture,depth,condition,direction):
    check_resources(Path('.'))
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=(project.ResidualRanker('GNN2','flat',2,depth,16,.1) if architecture=='GATv2'
           else SageRanker(depth))
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    data=built(train,seed,condition,direction)
    for _ in range(30):
        for start in range(0,len(data),project.BATCH_SIZE):
            if start==0:
                order=rng.permutation(len(data))
            ix=order[start:start+project.BATCH_SIZE]
            d=next(project.minibatches(data,ix))
            opt.zero_grad(set_to_none=True)
            if task=='T3':
                loss=project.loss_for(model,d,'GNN2')
            else:
                prob=raw_logits(model,d)[d.ptr[:-1]+d.y]
                y=torch.tensor([train[i]['label'] for i in ix],dtype=torch.float32)
                loss=torch.nn.functional.binary_cross_entropy_with_logits(prob,y)
            loss.backward()
            opt.step()
    model.eval()
    dtest=built(test,seed,condition,direction)
    pred=[]
    with torch.inference_mode():
        for d in project.minibatches(dtest,range(len(dtest))):
            logits=model(d) if task=='T3' else raw_logits(model,d)
            pred.extend(x.numpy() for x in logits.split(d.ptr.diff().tolist()))
    return pred,dtest


def rf(task,train,test,seed,neighbor):
    def matrices(rows):
        data=built(rows,seed,'graph','forward')
        result=[]
        for r,d in zip(rows,data,strict=True):
            base=torch.cat((d.base,d.x.flatten(1)),dim=1).numpy()
            edges=d.edge_index.T.tolist()
            matrix=[]
            for i in r['candidates']:
                x=[base[i]]
                if neighbor:
                    for a,b in ((0,1),(1,0)):
                        other=[base[e[b]] for e in edges if e[a]==i]
                        x.extend([np.mean(other,axis=0),np.max(other,axis=0)] if other else [np.zeros(base.shape[1])]*2)
                matrix.append(np.concatenate(x))
            result.append(matrix)
        return np.asarray(result)
    x,q=(matrices(r) for r in (train,test))
    y=np.asarray([[int(i==r['label']) for i in range(len(r['candidates']))] if task=='T3' else [r['label']] for r in train])
    model=RandomForestClassifier(n_estimators=128,max_depth=6,n_jobs=1,random_state=seed)
    model.fit(x.reshape(-1,x.shape[-1]),y.flatten())
    return model.predict_proba(q.reshape(-1,q.shape[-1]))[:,1].reshape(len(test),-1)


def audit(graph):
    torch.manual_seed(1305)
    result=[]
    for task,depth in (('T1',2),('T2',3),('T3',2)):
        test=generate(task,graph,1305,'test')
        example=[next(r for r in test if r['system']==s) for s in sorted(graph)]
        for direction in ('forward','reverse') if task=='T3' else ('forward',):
            ds=built(example,1305,'graph',direction)
            model=project.ResidualRanker('GNN2','flat',2,depth,16,.1).eval()
            batch=next(project.minibatches(ds,range(len(ds))))
            together=model(batch).split(batch.ptr.diff().tolist())
            alone=[model(next(project.minibatches([d],range(1)))) for d in ds]
            batch_error=max(float((x-y).abs().max().detach()) for x,y in zip(together,alone,strict=True))
            mass_error=max(abs(float(x.exp().sum().detach())-1) for x in together)
            assert batch_error<1e-5 and mass_error<1e-5
            for r,d in zip(example,ds,strict=True):
                d.x.requires_grad_(True)
                g=torch.autograd.grad(raw_logits(model,d)[r['candidates'][0]],d.x)[0]
                chosen=float(g[r['carriers'][0]].abs().sum())
                candidate=r['candidates'][0]
                carrier=r['carriers'][0]
                expected=r['record'][2] if direction=='forward' else [(v,u) for u,v in r['record'][2]]
                assert d.edge_index.T.tolist()==[list(e) for e in expected]
                assert not torch.any(d.edge_index[0]==d.edge_index[1])
                assert all(c.add_self_loops for c in model.convs)
                assert bool(torch.isfinite(d.x).all()) and 0<=float(d.x.detach().min())<=float(d.x.detach().max())<=1
                assert bool((d.x[:,:,7:]==1).all())
                reachable=distance([tuple(p) for p in d.edge_index.T.tolist()],carrier,candidate)<=depth
                assert (chosen>1e-9)==reachable
                result.append(dict(task=task,system=r['system'],direction=direction,batch_error=batch_error,
                                   mass_error=mass_error,carrier_gradient=chosen,carrier_reachable=reachable))
    return result


def audit_losses(graph):
    """Check per-graph index offsets and the T2 receptive field at app depth."""
    torch.manual_seed(1305)
    result = []
    for task,depth in (('T1',2),('T2',3),('T3',2)):
        examples = generate(task,graph,1305,'test')
        selected = [next(x for x in examples if x['system']==s) for s in sorted(graph)]
        ds = built(selected,1305,'graph','forward')
        batch = next(project.minibatches(ds,range(len(ds))))
        model = project.ResidualRanker('GNN2','flat',2,depth,16,.1).eval()
        ix = batch.ptr[:-1]+batch.y
        raw = raw_logits(model,batch)
        if task == 'T3':
            model_loss = project.loss_for(model,batch,'GNN2')
            correct = torch.stack([p.log_softmax(dim=0)[g.y.item()]
                                   for p,g in zip(raw.split(batch.ptr.diff().tolist()),ds,strict=True)])
            delta = abs(float((model_loss+correct.mean()).detach()))
            assert delta<1e-6
            result.append(dict(test='ranking_batch_loss',task=task,error=delta))
        else:
            y = torch.tensor([r['label'] for r in selected],dtype=torch.float32)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(raw[ix],y)
            grad = torch.autograd.grad(loss,raw)[0]
            assert torch.equal(torch.nonzero(grad).flatten(),ix)
            result.append(dict(test='bce_mask',task=task,batch_nodes=batch.num_nodes,loss_nodes=len(ix)))
        if task=='T2':
            shallow = project.ResidualRanker('GNN2','flat',2,2,16,.1).eval()
            for r,d in zip(selected,ds,strict=True):
                d.x.requires_grad_(True)
                g=torch.autograd.grad(raw_logits(shallow,d)[r['candidates'][0]],d.x)[0]
                v=float(g[r['carriers'][0]].abs().sum())
                assert v==0.
                result.append(dict(test='t2_l2_receptive_field',system=r['system'],carrier_gradient=v))
    return result


def task_run(task):
    torch.set_num_threads(1)
    graph=topologies()
    variants=[('GATv2',2,'graph','forward'),('GraphSAGE',2,'graph','forward')]
    if task=='T2':
        variants.extend((a,3,'graph','forward') for a in ('GATv2','GraphSAGE'))
    depth=3 if task=='T2' else 2
    variants.extend(('GATv2',depth,c,'forward') for c in ('edge-free','shuffled'))
    if task=='T3':
        variants.extend((a,2,'graph','reverse') for a in ('GATv2','GraphSAGE'))
        variants.append(('GATv2',2,'shuffled','reverse'))
    output=[]
    for seed in SEEDS:
        train,test=(generate(task,graph,seed,x) for x in ('train','test'))
        for a,d,c,direction in variants:
            scores,dtest=fit_eval(task,train,test,seed,a,d,c,direction)
            for r,p,g in zip(test,scores,dtest,strict=True):
                neighbours=[tuple(e) for e in g.edge_index.T.tolist()]
                reached=any(distance(neighbours,u,v)<=d for u in r['carriers'] for v in r['candidates'])
                v=np.asarray(r['candidates'])
                pred=int(np.argmax(p[v])) if task=='T3' else int(p[v[0]]>=0)
                reciprocal=float(1/(np.flatnonzero(np.argsort(-p,kind='stable')==v[r['label']])[0]+1)) if task=='T3' else None
                output.append(dict(task=task,seed=seed,system=r['system'],case=r['case'],method=a,depth=d,
                                   condition=c,direction=direction,correct=int(pred==r['label']),
                                   mrr_full=reciprocal,carrier_reachable=int(reached)))
        for neighbor in (False,True):
            probs=rf(task,train,test,seed,neighbor)
            for r,p in zip(test,probs,strict=True):
                pred=int(np.argmax(p)) if task=='T3' else int(p[0]>=.5)
                output.append(dict(task=task,seed=seed,system=r['system'],case=r['case'],
                                   method='RF_neighbors' if neighbor else 'RF_node',depth=1 if neighbor else 0,
                                   condition='none',direction='forward',correct=int(pred==r['label']),
                                   mrr_full=None,carrier_reachable=None))
        print(task,seed,flush=True)
    return output


def main():
    for name in ('PREREG.md','TOPOLOGY.csv'):
        p=OUT/name
        assert subprocess.check_output(['git','show',f'HEAD:{p.as_posix()}'])==p.read_bytes()
    torch.set_num_threads(1)
    checks=audit(topologies())
    with (OUT/'CHECKS.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(checks,f,indent=2,allow_nan=False)
    with (OUT/'LOSS_CHECKS.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(audit_losses(topologies()),f,indent=2,allow_nan=False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[r for task in pool.map(task_run,('T1','T2','T3')) for r in task]
    with (OUT/'PREDICTIONS.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    grouped=defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in ('task','seed','system','method','depth','condition','direction'))].append(r)
    with (OUT/'METRICS.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('task','seed','system','method','depth','condition','direction','cases','accuracy','mrr_full','carrier_reachable'))
        for k,g in sorted(grouped.items()):
            w.writerow((*k,len(g),np.mean([r['correct'] for r in g]),
                        np.mean([r['mrr_full'] for r in g]) if g[0]['mrr_full'] is not None else None,
                        np.mean([r['carrier_reachable'] for r in g]) if g[0]['carrier_reachable'] is not None else None))


if __name__=='__main__':
    main()
