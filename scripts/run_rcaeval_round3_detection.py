"""Round 3 nested GATv2 detection and target-system calibration."""
import hashlib
import hmac
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool

import gnn_app_models as app
import gnn_app_telemetry as telemetry
import improve_rcaeval_application as calibration
import replay_rcaeval_blind_dev as blind
from prepare_rcaeval_phase1 import canonical, opaque
from run_rcaeval_round3_roles_sim import OUT, CONDITIONS, table, verify, write

DATA, GROUPS, SLOTS, PARTITIONS = {},{},{},{}


class Detector(torch.nn.Module):
    def __init__(self,width,depth=2,hidden=16,dropout=.1):
        super().__init__()
        self.stem=torch.nn.Sequential(torch.nn.Linear(width,hidden),torch.nn.LayerNorm(hidden),torch.nn.GELU())
        self.conv=torch.nn.ModuleList(GATv2Conv(hidden,hidden,dropout=dropout) for _ in range(depth))
        self.norm=torch.nn.ModuleList(torch.nn.LayerNorm(hidden) for _ in range(depth))
        self.head=torch.nn.Linear(hidden*2,1)
        self.dropout=dropout

    def forward(self,d):
        h=self.stem(d.x)
        for conv,norm in zip(self.conv,self.norm,strict=True):
            z=torch.nn.functional.gelu(norm(conv(h,d.edge_index)))
            h=h+torch.nn.functional.dropout(z,self.dropout,self.training)
        return self.head(torch.cat((global_mean_pool(h,d.batch),global_max_pool(h,d.batch)),dim=1)).flatten()


def init(data,group,slots,partitions):
    global DATA,GROUPS,SLOTS,PARTITIONS
    DATA,GROUPS,SLOTS,PARTITIONS=data,group,slots,partitions
    torch.set_num_threads(1)


def normal_stats(ids):
    groups=defaultdict(list)
    for c in ids:
        row=DATA[c]
        groups[row['system']].append(row['fault'][SLOTS[c]][:,:-3])
    result={}
    for s,x in groups.items():
        y=np.concatenate(x)
        sd=y.std(axis=0)
        result[s]=(y.mean(axis=0),np.where(sd>1e-6,sd,1.))
    return result


def frames(ids,stats,kind='fault'):
    result=[]
    for c in ids:
        row=DATA[c]
        if any(x is None for x in row[kind]):
            continue
        mu,sd=stats[row['system']]
        for slot,x in enumerate(row[kind]):
            result.append((c,slot,app.Features(c,(x[:,:-3]-mu)/sd,row['edges'])))
    return result


def fit(items,epoch,seed,cond,config):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    model=Detector(items[0][2].x.shape[1],*config)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    blocks=[app.make_data(x,cond,seed) for _,_,x in items]
    y=torch.tensor([i!=SLOTS[c] for c,i,_ in items],dtype=torch.float32)
    for _ in range(epoch):
        blind.phase.pilot.check_resources(blind.BASE)
        model.train()
        for ix,d in app.batches(blocks,rng.permutation(len(blocks)).tolist()):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.binary_cross_entropy_with_logits(model(d),y[ix]).backward()
            opt.step()
    return model.eval()


def predict(model,items,seed,cond):
    blocks=[app.make_data(x,cond,seed) for _,_,x in items]
    with torch.inference_mode():
        return [p for _,d in app.batches(blocks,list(range(len(blocks)))) for p in model(d).sigmoid().tolist()]


def pack(items,p):
    return [[c,i,float(q)] for (c,i,_),q in zip(items,p,strict=True)]


def train_fold(f, stage):
    name=f"{f['axis']}-{f['outer']}"
    fit_ids=f['fit']
    split=PARTITIONS[f['axis'],f['outer']]
    configs=((2,16,.1),) if stage=='B1' else ((2,16,.1),(3,16,.1),(2,24,.2))
    groups={k:i for i,k in enumerate(sorted({GROUPS[c] for c in fit_ids}))}
    nested=defaultdict(list)
    for a,b in GroupKFold(n_splits=2).split(fit_ids,groups=[groups[GROUPS[c]] for c in fit_ids]):
        tr=[fit_ids[i] for i in a]
        va=[fit_ids[i] for i in b]
        source=normal_stats(tr)
        # Only training groups supply normalization for validation.
        supported=[c for c in va if DATA[c]['system'] in source]
        tr_x,va_x=frames(tr,source),frames(supported,source)
        if not va_x:
            raise ValueError(f'Empty normalize-compatible inner validation: {name}')
        for cfg in configs:
            for epoch in (15,25):
                for seed in app.SEEDS:
                    model=fit(tr_x,epoch,seed,'real',cfg)
                    p=predict(model,va_x,seed,'real')
                    nested[cfg,epoch].append(roc_auc_score([i!=SLOTS[c] for c,i,_ in va_x],p))
    config,epoch=max(nested,key=lambda k:(mean(nested[k]),-k[1],-configs.index(k[0])))
    train=frames(fit_ids,normal_stats(fit_ids))
    source=normal_stats(split['calibration'])
    cal=frames(split['calibration'],source)
    test=frames(split['score'],source)
    placebo=frames(split['score'],source,'placebo')
    paths=OUT/f'{stage}-predictions'
    rows=[]
    seeds=app.SEEDS if stage=='B1' else (*app.SEEDS,1308,1309)
    for cond in CONDITIONS:
        probabilities=[]
        for seed in seeds:
            model=fit(train,epoch,seed,cond,config)
            p=[predict(model,x,seed,cond) for x in (cal,test,placebo)]
            probabilities.append(p)
            if cond=='real':
                torch.save(dict(state=model.state_dict(),config=config,width=train[0][2].x.shape[1]),
                           paths/f'{name}-{seed}.pt')
            rows.append(dict(method=cond,seed=seed,cal=pack(cal,p[0]),test=pack(test,p[1]),placebo=pack(placebo,p[2])))
        if stage=='B2':
            combined=[np.mean([p[i] for p in probabilities],axis=0) for i in range(3)]
            rows.append(dict(method=cond,seed='ensemble5',cal=pack(cal,combined[0]),
                             test=pack(test,combined[1]),placebo=pack(placebo,combined[2])))
    if stage=='B1':
        def pool(xs):
            return np.asarray([np.r_[x.x.mean(axis=0),x.x.max(axis=0)] for _,_,x in xs])
        for seed in app.SEEDS:
            for k,clf in [('RF',blind.phase.model().set_params(random_state=seed)),
                          ('MLP',MLPClassifier(hidden_layer_sizes=(12,),max_iter=200,random_state=seed))]:
                clf.fit(pool(train),[i!=SLOTS[c] for c,i,_ in train])
                rows.append(dict(method=k,seed=seed,cal=pack(cal,clf.predict_proba(pool(cal))[:,1]),
                                 test=pack(test,clf.predict_proba(pool(test))[:,1]),
                                 placebo=pack(placebo,clf.predict_proba(pool(placebo))[:,1] if placebo else [])))
    with (paths/f'{name}.json').open('x',encoding='utf-8',newline='\n') as stream:
        import json
        json.dump(dict(config=config,epochs=epoch,results=rows),stream,allow_nan=False)
    print(stage,name,config,epoch,flush=True)
    return f['axis'],f['outer']


def score(stage,folds,data,slots):
    prior=list(blind.rows(blind.BASE/'gnn-app'/'improve2'/'GNN1_METRICS.csv'))
    reference={(r['axis'],r['outer'],r['system']):r for r in prior if r['method']=='target_system' and r['target']=='5'}
    out=[]
    for f in folds:
        a,o=f['axis'],f['outer']
        for r in blind.read(OUT/f'{stage}-predictions'/f'{a}-{o}.json')['results']:
            for s in sorted({data[c]['system'] for c,_,_ in r['test']}):
                cal=[q for c,i,q in r['cal'] if data[c]['system']==s and i==slots[c]]
                ps=[(i!=slots[c],q) for c,i,q in r['test'] if data[c]['system']==s]
                placebo=[(bool(i),q) for c,i,q in r['placebo'] if data[c]['system']==s]
                y,p=map(np.asarray,zip(*ps))
                for level in (5,1):
                    t=calibration.threshold(cal,level)
                    out.append(dict(axis=a,outer=o,system=s,method=r['method'],seed=r['seed'],target=level,
                                    cases=len(y)//2,auc=roc_auc_score(y,p),
                                    placebo_auc=roc_auc_score(*zip(*placebo)) if placebo else None,
                                    far=np.mean(p[~y]>=t),recall=np.mean(p[y]>=t),threshold=t))
    table(f'{stage}_METRICS.csv',out)
    gates=[]
    for f in [f for f in folds if f['axis']=='system']:
        o=f['outer']
        rs=[r for r in out if r['axis']=='system' and r['outer']==o and r['method']=='real'
            and r['target']==5 and (stage=='B1' or r['seed']=='ensemble5')]
        old=reference['system',o,o]
        far,rec,placebo=(float(mean(r[k] for r in rs)) for k in ('far','recall','placebo_auc'))
        gates.append(dict(system=o,far=far,recall=rec,placebo_auc=placebo,old_far=float(old['far']),
                          old_recall=float(old['recall']),wins=far<float(old['far']) and rec>=float(old['recall'])-.03))
    pause=mean(r['placebo_auc'] for r in gates)
    gate=dict(folds=gates,mean_placebo=pause,passed=sum(r['wins'] for r in gates)>=2 and .45<=pause<=.55)
    write(f'{stage}_GATE.json',gate)
    print(gate,flush=True)
    return gate['passed']


def main():
    verify()
    data=telemetry.cache()
    seal=blind.phase.pilot.common.manifest(blind.SOURCE)
    key=blind.phase.pilot.common.verified(blind.SOURCE,seal,'scorer-key').read_bytes()
    slots={c:hmac.digest(key,c.encode(),hashlib.sha256)[0]%2 for c in data}
    group={}
    for p in sorted(blind.BASE.glob('parquet-*/validation.json')):
        for r in blind.read(p)['cases']:
            group[opaque(key,r['case_id'])]=r['system'],r['fault_type'],canonical(r['system'],r['root_service'])
    split=blind.PHASE/'SPLITS.json'
    assert blind.digest(split)=='1159047f167a695c9fe77b2a5bc4e97c2050f56dfe278ba1ae057070e610abe9'
    folds=blind.read(split)['folds']
    parts=defaultdict(lambda:defaultdict(list))
    for r in blind.rows(blind.BASE/'gnn-app'/'improve2'/'GNN1_PARTITIONS.csv'):
        parts[r['axis'],r['outer']][r['partition']].append(r['case'])
    assert len(parts)==14
    for f in folds:
        d=parts[f['axis'],f['outer']]
        assert not set(d['calibration'])&set(d['score']) and not (set(d['calibration'])|set(d['score']))&set(f['fit'])
    for stage in ('B1','B2'):
        (OUT/f'{stage}-predictions').mkdir()
        with ProcessPoolExecutor(max_workers=3,initializer=init,initargs=(data,group,slots,dict(parts))) as pool:
            list(pool.map(train_fold,folds,[stage]*len(folds)))
        if not score(stage,folds,data,slots):
            break


if __name__=='__main__':
    main()
