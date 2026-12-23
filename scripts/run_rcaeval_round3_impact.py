"""Nested soft-root GATv2 impact comparison on the registered outer folds."""
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier

import gnn_app_models as app
import gnn_app_telemetry as telemetry
import improve_rcaeval_application as previous
import replay_rcaeval_blind_dev as blind
import train_rcaeval_full_dev as legacy
import train_rcaeval_gnnp_v2 as protocol
from evaluate_rcaeval_outer_v2 import fold_members
from prepare_rcaeval_phase1 import canonical, opaque
from run_rcaeval_round3_roles_sim import OUT, CONDITIONS, table, verify, write

DATA, TARGET, ROOTS, GROUPS, CV = {},{},{},{},{}


def init(data,target,roots,groups,cv):
    global DATA,TARGET,ROOTS,GROUPS,CV
    DATA,TARGET,ROOTS,GROUPS,CV=data,target,roots,groups,cv
    protocol.CASES=target
    torch.set_num_threads(1)


def split(ids):
    groups={k:i for i,k in enumerate(sorted({GROUPS[c] for c in ids}))}
    for a,b in GroupKFold(n_splits=2).split(ids,groups=[groups[GROUPS[c]] for c in ids]):
        yield [ids[i] for i in a],[ids[i] for i in b]


def upstream(train,test):
    seed=1305
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=legacy.ResidualRanker('GNN2','flat',2,2,16,.1)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    def inputs(ids,fit):
        return legacy.assemble([(c,ROOTS[c] if fit else 0,DATA[c]['edges'],DATA[c]['anchor'],DATA[c]['frames'],None)
                                for c in ids],'graph',seed,'GNN2')
    graphs=inputs(train,True)
    for _ in range(20):
        blind.phase.pilot.check_resources(blind.BASE)
        model.train()
        for d in legacy.minibatches(graphs,rng.permutation(len(graphs))):
            opt.zero_grad(set_to_none=True)
            legacy.loss_for(model,d,'GNN2').backward()
            opt.step()
    model.eval()
    out=[]
    with torch.inference_mode():
        for d in legacy.minibatches(inputs(test,False),range(len(test))):
            out.extend(p.numpy() for p in model(d).split(d.ptr.diff().tolist()))
    return dict(zip(test,out,strict=True))


def crossfit(ids):
    return {c:p for a,b in split(ids) for c,p in upstream(a,b).items()}


def soft_features(ids,scores):
    result=[]
    bfs=blind.phase.pilot.bfs
    for c in ids:
        r=DATA[c]
        p=np.asarray(scores[c],dtype=float)
        top=np.argsort(-p,kind='stable')[:5]
        weights=np.exp(p[top]-p[top].max())
        weights/=weights.sum()
        probability=np.zeros(len(p))
        probability[top]=weights
        edges=r['edges']
        distance=[np.average(np.asarray([bfs(direction,len(p),int(i)) for i in top]),axis=0,weights=weights)/len(p)
                  for direction in (edges,[(v,u) for u,v in edges])]
        x=np.column_stack((r['root'][:,:-3],*distance,probability)).astype(np.float32)
        result.append(app.Features(c,x,edges))
    return result


def train_targets(ids):
    return [np.where(TARGET[c]['normal'][:,None],TARGET[c]['target'],-1) for c in ids]


def nested_metric(ids,scores):
    values=[protocol.score(ids,scores,h,True)['ap_case'] for h in range(3)]
    return [x for x in values if x is not None]


def classical(train,test,ys,kind,seed):
    x=np.concatenate([r.x for r in train])
    out=[np.zeros((len(r.x),3)) for r in test]
    y=np.concatenate(ys)
    for h in range(3):
        valid=y[:,h]>=0
        if len(np.unique(y[valid,h]))<2:
            for p in out:
                p[:,h]=float(y[valid,h].mean()) if valid.any() else 0.
            continue
        clf=(blind.phase.model().set_params(random_state=seed) if kind=='RF'
             else MLPClassifier(hidden_layer_sizes=(12,),max_iter=200,random_state=seed))
        clf.fit(x[valid],y[valid,h])
        for r,p in zip(test,out,strict=True):
            p[:,h]=clf.predict_proba(r.x)[:,1]
    return out


def fold(job):
    f,test=job
    a,o=f['axis'],f['outer']
    name=f'{a}-{o}'
    train=sorted(set(f['fit'])|set(f['val']))
    nested=defaultdict(list)
    for fit,check in split(train):
        fx=soft_features(fit,crossfit(fit))
        vx=soft_features(check,upstream(fit,check))
        ys=train_targets(fit)
        for epoch in (15,25):
            for seed in app.SEEDS:
                model=app.fit('impact',fx,ys,'real',seed,epoch,classes=3)
                nested[epoch].extend(nested_metric(check,app.predict(model,vx)))
    if not any(nested.values()):
        raise ValueError(f'Missing nested positive targets: {name}')
    epoch=max((15,25),key=lambda e:(mean(nested[e]) if nested[e] else -1,-e))
    train_x=soft_features(train,crossfit(train))
    test_x=soft_features(test,{c:CV[a,o,c] for c in test})
    ys=train_targets(train)
    output=[]
    def emit(method,seed,p):
        output.append(dict(method=method,seed=seed,scores=[v.tolist() for v in p]))
    emit('max_z',0,[np.repeat(DATA[c]['max_z'][:,None],3,axis=1) for c in test])
    for seed in app.SEEDS:
        for condition in CONDITIONS:
            model=app.fit('impact',train_x,ys,condition,seed,epoch,classes=3)
            emit(condition,seed,app.predict(model,test_x,condition,seed))
            if condition=='real':
                torch.save(dict(state=model.state_dict(),width=train_x[0].x.shape[1]),
                           OUT/'C1-predictions'/f'{name}-{seed}.pt')
        for method in ('RF','MLP'):
            emit(method,seed,classical(train_x,test_x,ys,method,seed))
    write(f'C1-predictions/{name}.json',dict(cases=test,epochs=epoch,predictions=output))
    print('C1',name,epoch,flush=True)
    return a,o


def score(folds,target,data):
    protocol.CASES=target
    rows=[]
    for f in folds:
        a,o=f['axis'],f['outer']
        saved=blind.read(OUT/'C1-predictions'/f'{a}-{o}.json')
        cases=saved['cases']
        for r in saved['predictions']:
            for s in ('all',*sorted({data[c]['system'] for c in cases})):
                ids=[i for i,c in enumerate(cases) if s=='all' or data[c]['system']==s]
                p=[np.asarray(r['scores'][i]) for i in ids]
                for h in range(3):
                    for fresh in (False,True):
                        rows.append(dict(axis=a,outer=o,system=s,method=r['method'],seed=r['seed'],horizon=h+1,
                                         subset='new' if fresh else 'all',
                                         **protocol.score([cases[i] for i in ids],p,h,fresh)))
    table('C1_METRICS.csv',rows)
    means=defaultdict(list)
    for r in rows:
        if r['system']=='all' and r['subset']=='new' and r['ap_case'] is not None:
            means[r['axis'],r['outer'],r['method']].append(r['ap_case'])
    wins={}
    for method in ('max_z','shuffled'):
        diff=[mean(v)-mean(means[a,o,method]) for (a,o,m),v in list(means.items()) if m=='real']
        wins[method]=dict(wins=sum(d>1e-12 for d in diff),mean=mean(diff),folds=len(diff))
    gate=dict(comparisons=wins,passed=all(r['wins']>7 for r in wins.values()))
    write('C1_GATE.json',gate)
    print(gate,flush=True)


def main():
    verify()
    prereg=OUT/'PREREG_C_UPSTREAM.md'
    assert subprocess.check_output(['git','show',f'HEAD:{prereg.as_posix()}'])==prereg.read_bytes()
    splits=blind.PHASE/'SPLITS.json'
    assert blind.digest(splits)=='1159047f167a695c9fe77b2a5bc4e97c2050f56dfe278ba1ae057070e610abe9'
    folds=blind.read(splits)['folds']
    seal=blind.phase.pilot.common.manifest(blind.SOURCE)
    members,_=fold_members(seal)
    key=blind.phase.pilot.common.verified(blind.SOURCE,seal,'scorer-key').read_bytes()
    data=telemetry.cache()
    targetfile=protocol.OUT/'A1_TARGETS.jsonl'
    assert blind.digest(targetfile)=='976b54998b373e8a6e4307dbc58696205bf71a7189e3d9fca3b92c4a22f4f0ba'
    targets=protocol.read_records(targetfile)
    prepared,roots,groups={},{},{}
    for r in targets:
        c=r['case']
        d=data[c]
        ids={i:k for k,i in enumerate(d['ids'])}
        roots[c]=ids[r['oracle']]
        y=np.full((len(ids),3),-1,dtype=np.int8)
        n=(d['max_z']>=0)&(d['max_z']<3)
        for entry in r['targets']:
            i=ids[entry['node']]
            assert n[i]==entry['early_normal']
            y[i]=[-1 if v is None else v for v in entry['labels']]
        prepared[c]=dict(target=y,normal=n)
    for p in sorted(blind.BASE.glob('parquet-*/validation.json')):
        for r in blind.read(p)['cases']:
            groups[opaque(key,r['case_id'])]=r['system'],r['fault_type'],canonical(r['system'],r['root_service'])
    cv={}
    for r in previous.locked(blind.BASE/'holdout-final'/'CV_PREDICTIONS_v2.jsonl'):
        assert r['ids']==data[r['case']]['ids']
        cv[r['axis'],r['outer'],r['case']]=r['scores']['GATv2_real']
    assert set(cv)=={(a,o,c) for (a,o),ids in members.items() for c in ids}
    jobs=[(f,sorted(members[f['axis'],f['outer']])) for f in folds]
    (OUT/'C1-predictions').mkdir()
    with ProcessPoolExecutor(max_workers=2,initializer=init,initargs=(data,prepared,roots,groups,cv)) as pool:
        list(pool.map(fold,jobs))
    score(folds,prepared,data)


if __name__=='__main__':
    main()
