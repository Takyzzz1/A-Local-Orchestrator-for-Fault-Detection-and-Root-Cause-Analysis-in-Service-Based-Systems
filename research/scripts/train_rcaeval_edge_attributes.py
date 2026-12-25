"""Fold-local GATv2 edge-attribute study on complete trace pairs."""
import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch_geometric.nn import GATv2Conv

import audit_rcaeval_edge_spans as audit
import gnn_app_telemetry as telemetry
import improve_rcaeval_application as previous
import replay_rcaeval_blind_dev as blind
import train_rcaeval_full_dev as legacy
from evaluate_rcaeval_outer_v2 import fold_members
from prepare_rcaeval_phase1 import canonical, opaque


OUT = audit.OUT
SEEDS = (1305,1306,1307)
DATA = {}
TRACE = {}
TARGET = {}
CV = {}


class EdgeRanker(legacy.ResidualRanker):
    def __init__(self):
        super().__init__('GNN2','flat',2,2,16,.1)
        self.convs = torch.nn.ModuleList(GATv2Conv(16,16,dropout=.1,edge_dim=5,fill_value=0.)
                                         for _ in range(2))

    def forward(self,d):
        h = self.stem(torch.cat([d.base,d.x.flatten(1)],dim=1))
        for conv,norm in zip(self.convs,self.norms,strict=True):
            update = torch.nn.functional.gelu(norm(conv(h,d.edge_index,d.edge_attr)))
            h = h + torch.nn.functional.dropout(update,self.dropout,self.training)
        return legacy.softmax(self.head(h).flatten(),d.batch).clamp_min(1e-12).log()


def shuffled_edges(edges, seed):
    edges = list(edges)
    occupied = set(edges)
    rng = np.random.default_rng(seed)
    if len(edges) < 2:
        return edges
    for i,j in rng.integers(0,len(edges),size=(12*len(edges),2)):
        a,b = edges[i]
        c,d = edges[j]
        if a==c or b==d or a==d or c==b or (a,d) in occupied or (c,b) in occupied:
            continue
        occupied.difference_update(((a,b),(c,d)))
        edges[i],edges[j] = (a,d),(c,b)
        occupied.update((edges[i],edges[j]))
    return edges


def graph(case, seed, condition, training):
    row = DATA[case]
    original = [tuple(e) for e in row['edges']]
    edges = shuffled_edges(original,seed+int(case[:8],16)) if condition=='shuffled' else original
    y = TARGET[case][0] if training else 0
    d = legacy.assemble([(case,y,edges,row['anchor'],row['frames'],None)],'graph',seed,'GNN2')[0]
    d.edge_attr = torch.tensor([TRACE[case].get(edge,[0.]*5) for edge in original],dtype=torch.float32).reshape(-1,5)
    return d


def node_matrix(case):
    row = DATA[case]
    values = np.zeros((len(row['ids']),20),dtype=float)
    for side in (0,1):
        by = defaultdict(list)
        for pair,feat in TRACE[case].items():
            by[pair[side]].append(feat)
        for node,x in by.items():
            values[node,10*side:10*(side+1)] = np.r_[np.mean(x,axis=0),np.max(x,axis=0)]
    return np.column_stack((row['old_root'],values))


def init(data,trace,target,cv):
    global DATA,TRACE,TARGET,CV
    DATA,TRACE,TARGET,CV = data,trace,target,cv
    torch.set_num_threads(1)


def run_fold(job):
    axis,outer,fit,test = job
    label = f'{axis}-{outer}'
    results = []
    for seed in SEEDS:
        for condition in ('real','shuffled'):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            train = [graph(c,seed,condition,True) for c in fit]
            model = EdgeRanker()
            opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
            for epoch in range(60):
                blind.phase.pilot.check_resources(blind.BASE)
                for batch in legacy.minibatches(train,rng.permutation(len(train))):
                    opt.zero_grad(set_to_none=True)
                    legacy.loss_for(model,batch,'GNN2').backward()
                    opt.step()
            model.eval()
            test_graphs = [graph(c,seed,condition,False) for c in test]
            with torch.inference_mode():
                for ix,batch in enumerate(legacy.minibatches(test_graphs,range(len(test)))):
                    offset = ix*legacy.BATCH_SIZE
                    scores = model(batch).split(batch.ptr.diff().tolist())
                    for c,p in zip(test[offset:offset+len(scores)],scores,strict=True):
                        results.append(dict(case=c,method=f'edge_{condition}',seed=seed,scores=p.tolist()))
        rf = blind.phase.model().set_params(random_state=seed)
        rf.fit(np.concatenate([node_matrix(c) for c in fit]),
               np.concatenate([np.arange(len(DATA[c]['ids']))==TARGET[c][0] for c in fit]))
        for c in test:
            results.append(dict(case=c,method='RF_edges',seed=seed,scores=rf.predict_proba(node_matrix(c))[:,1].tolist()))
    for c in test:
        results.append(dict(case=c,method='GATv2_historical',seed=1305,scores=CV[axis,outer,c]['scores']['GATv2_real']))
    path = OUT/'edge-predictions'/f'{label}.json'
    previous.write(path,results)
    print(label,len(fit),len(test),flush=True)
    return axis,outer,path


def features(data, key):
    with (OUT/'SPAN_INVENTORY.csv').open() as f:
        candidates = {r['case'] for r in csv.DictReader(f) if int(r['both_windows_pairs_complete'])}
    output = {}
    for manifest in sorted(blind.BASE.glob('parquet-*/validation.json')):
        for r in blind.read(manifest)['cases']:
            ds,s,case,t = (r[k] for k in ('dataset','system','case_id','inject_time_unix_s'))
            c = opaque(key,case)
            if c not in candidates:
                continue
            path = manifest.parent/f'dataset={ds}'/f'system={s}'/f'case_id={case}'/'traces.parquet'
            stats = {}
            audit.read_span(path,t,s,stats)
            ids = data[c]['ids']
            edges = {tuple(e) for e in data[c]['edges']}
            index = {n:i for i,n in enumerate(ids)}
            mapped = {}
            for (u,v),x in stats.items():
                pair = index.get(opaque(key,f'{c}:{u}')),index.get(opaque(key,f'{c}:{v}'))
                if pair in edges:
                    mapped[pair] = x
            if mapped:
                output[c] = mapped
    return output


def run():
    torch.set_num_threads(1)
    spec = OUT/'PREREG_EDGE_DETAILS.md'
    assert subprocess.check_output(['git','show',f'HEAD:{spec.as_posix()}']) == spec.read_bytes()
    split = blind.PHASE/'SPLITS.json'
    assert blind.digest(split) == '1159047f167a695c9fe77b2a5bc4e97c2050f56dfe278ba1ae057070e610abe9'
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    key = blind.phase.pilot.common.verified(blind.SOURCE,seal,'scorer-key').read_bytes()
    members,_ = fold_members(seal)
    data = telemetry.cache()
    trace = features(data,key)
    if not trace:
        raise ValueError('No complete span pairs match the pre-injection DKG')
    CVrows = previous.locked(blind.BASE/'holdout-final'/'CV_PREDICTIONS_v2.jsonl')
    cv = {(r['axis'],r['outer'],r['case']):r for r in CVrows}
    assert set(cv) == {(a,o,c) for (a,o),vs in members.items() for c in vs}
    target = {}
    scopes = []
    for manifest in sorted(blind.BASE.glob('parquet-*/validation.json')):
        for r in blind.read(manifest)['cases']:
            c = opaque(key,r['case_id'])
            if c in trace:
                name = canonical(r['system'],r['root_service'])
                target[c] = data[c]['ids'].index(opaque(key,f'{c}:{name}')),r['fault_type']
                scopes.append(dict(case=c,system=r['system'],family=r['fault_type'],edges=len(trace[c])))
    save('EDGE_CASES.csv',scopes)
    jobs = []
    coverage = []
    for f in blind.read(split)['folds']:
        a,o=f['axis'],f['outer']
        fit = sorted((set(f['fit']) | set(f['val'])) & trace.keys())
        test = sorted(members[a,o] & trace.keys())
        coverage.append(dict(axis=a,outer=o,fit=len(fit),outer_eligible=len(test),scored=bool(fit and test)))
        if fit and test:
            jobs.append((a,o,fit,test))
    save('EDGE_FOLD_COVERAGE.csv',coverage)
    (OUT/'edge-predictions').mkdir()
    with ProcessPoolExecutor(max_workers=3,initializer=init,initargs=(data,trace,target,cv)) as pool:
        paths=list(pool.map(run_fold,jobs))
    previous.write(OUT/'EDGE_PREDICTIONS_SHA256.json',{p.name:blind.digest(p) for _,_,p in paths})
    grouped = defaultdict(list)
    for a,o,p in paths:
        for row in blind.read(p):
            c = row['case']
            i,family = target[c]
            score = blind.phase.ranks(np.asarray(row['scores']),i)
            for system in ('all',data[c]['system']):
                for kind in ('all',family) if family in ('delay','loss') else ('all',):
                    grouped[a,o,system,kind,row['method'],row['seed']].append(score)
    rows = []
    for (a,o,s,k,m,seed),v in sorted(grouped.items()):
        one,three,mrr=np.mean(v,axis=0)
        rows.append(dict(axis=a,outer=o,system=s,family=k,method=m,seed=seed,cases=len(v),hit1=one,hit3=three,mrr=mrr))
    save('EDGE_METRICS.csv',rows)


def save(name,rows):
    with (OUT/name).open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    run()
