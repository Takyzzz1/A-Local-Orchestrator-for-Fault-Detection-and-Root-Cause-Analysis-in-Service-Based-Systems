"""Prompt E development-only role and impact experiments."""
import argparse
from collections import defaultdict, deque
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp, softmax
from sklearn.feature_extraction import FeatureHasher
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from refit_prompt_d_dense import dev_data, rf_fit
import run_prompt_c as c
from gnn_app_models import Features, batches, check_resources, fit as fit_graph, loss, make_data

OUT=Path('experiments/logrca-prompt-e-20261209')
SEEDS=(1305,1306,1307)
SYSTEMS=('OB','SS','TT')
DATA=Path('runs/rcaeval-v2')


def lock():
    for name in ('PREREG_PROMPT_E.md','INPUTS.sha256'):
        path=OUT/name
        if subprocess.check_output(['git','show',f'HEAD:{path.as_posix()}'])!=path.read_bytes():
            raise ValueError(f'Uncommitted preregistration: {path}')
    for line in (OUT/'INPUTS.sha256').read_text().splitlines():
        digest,path=line.split(maxsplit=1)
        if c.gat.digest(path)!=digest:
            raise ValueError(f'Input checksum mismatch: {path}')


def scope(case):
    return c.gat.rw.TEMP['data'][case]['system']


def choose_threshold(conf, hit, goal):
    order=np.argsort(-conf,kind='stable')
    if not len(order):
        return None
    x=conf[order]
    last=np.r_[x[1:]!=x[:-1],True]
    ok=last & (np.cumsum(hit[order])/np.arange(1,len(x)+1)>=goal)
    return float(x[np.flatnonzero(ok)[-1]]) if ok.any() else None


def binary_calibration(z,y):
    if not len(y):
        return dict(T=None,threshold=None)
    opt=minimize_scalar(lambda t:np.mean(np.logaddexp(0,z/t)-y*z/t),bounds=(.5,3.),method='bounded')
    p=expit(z/opt.x)
    return dict(T=float(opt.x),threshold=choose_threshold(np.maximum(p,1-p),(p>=.5)==y,.70))


def impact_calibration(raw, target, observed, by_system):
    pooled={k for k in raw if (target[k]>=0).any()}
    def fit(keys):
        x,y=c.flatten_binary([raw[i] for i in keys],[target[i] for i in keys])
        return binary_calibration(x,y)
    default=fit(sorted(pooled))
    return dict(pooled=default,by_system={s:fit(sorted(k for k in pooled if observed[k]==s))
                 for s in SYSTEMS if any(observed[k]==s for k in pooled)} if by_system else {})


def apply_impact(raw,target,systems,config):
    records={}
    for k,z in raw.items():
        y=target[k]
        observed=y>=0
        cfg=config['by_system'].get(systems[k],config['pooled'])
        p=expit(z/(cfg['T'] or 1.))
        conf=np.maximum(p,1-p)
        answered=observed & (conf>=cfg['threshold']) if cfg['threshold'] is not None else np.zeros(y.shape,bool)
        records[k]=[int(observed.sum()),int(answered.sum()),int((answered&((p>=.5)==y)).sum())]
    return records


def distance(edges, root, n, reverse=False):
    graph=defaultdict(list)
    for a,b in edges:
        graph[b if reverse else a].append(a if reverse else b)
    d=np.full(n,n+1,dtype=float)
    d[root]=0
    queue=deque([root])
    while queue:
        u=queue.popleft()
        for v in graph[u]:
            if d[v]>n:
                d[v]=d[u]+1
                queue.append(v)
    return d


def impact_features(data,key,root,condition,seed):
    row=data[key]
    z=row['max_z']
    n=len(z)
    edges=row['edges']
    if condition=='random_root':
        digest=hashlib.sha256(f'{seed}:{key}'.encode()).digest()
        root=int.from_bytes(digest[:8],'little') % n
    base=Features(key,np.zeros((n,1)),edges)
    if condition=='no_edge':
        edges=[]
    elif condition=='shuffled':
        edges=make_data(base,'shuffled',seed).edge_index.T.tolist()
    outgoing=distance(edges,root,n)
    incoming=distance(edges,root,n,True)
    encoded=row['root']
    onset=encoded[:,-3]*60.
    onset_known=(encoded[:,-2]>0)&(encoded[root,-2]>0)
    delta=np.where(onset_known,(onset-onset[root])/60.,0.)
    ppr=c.gat.rw.candidate_ppr(n,tuple(map(tuple,edges)),.15)[root]
    x=np.column_stack((z,ppr,outgoing/(n+1),incoming/(n+1),outgoing<=n,delta,onset_known))
    return Features(key,x.astype(np.float32),edges)


def impact_models(features,keys,target,seed):
    train=[features[k] for k in keys]
    y=[target[k] for k in keys]
    rf=rf_fit([(r.case,r.x) for r in train],y,'impact')
    graphs=[make_data(r,'real',seed) for r in train]
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=c.gat.WholeNetwork(train[0].x.shape[1],c.EncoderConfig(depth=3),{'impact':3})
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for _ in range(12):
        for ix,d in batches(graphs,rng.permutation(len(y)).tolist()):
            opt.zero_grad(set_to_none=True)
            v=loss('impact',model(d,'impact'),[y[i] for i in ix],d.ptr)
            if v is not None:
                v.backward()
                opt.step()
    return rf,model.eval()


def impact_predict(models,features,keys):
    rf,gat=models
    rows=[features[k] for k in keys]
    def predict_rf(x):
        return c.base.rf_log_score(np.column_stack([m.predict_proba(x)[:,list(m.classes_).index(1)]
                    if m is not None and 1 in m.classes_ else np.zeros(len(x)) for m in rf]))
    rf_pred={k:predict_rf(r.x) for k,r in zip(keys,rows,strict=True)}
    gat_pred={}
    data=[make_data(row,'real',1305) for row in rows]
    with torch.inference_mode():
        for ix,d in batches(data,list(range(len(data)))):
            a=gat(d,'impact').split(d.ptr.diff().tolist())
            gat_pred.update({keys[i]:v.numpy() for i,v in zip(ix,a,strict=True)})
    return rf_pred,gat_pred


def fusion_inputs(rf,gat,keys,features):
    return [c.fusion.zscore(np.stack([np.broadcast_to(features[k].x[:,0,None],rf[k].shape),rf[k],gat[k]],axis=-1),0)
            for k in keys]


def groups(ids):
    return c.gat.groups('root','rcaeval',ids)


def evaluate_impact(path, data, target, condition):
    d=c.base.report.payload(path)
    task=d['task']
    assert task=='root'
    stem=path.name.replace('BASE-rcaeval-root-','')
    cal=c.base.report.payload(c.OUT/f'CAL-rcaeval-root-{stem}')
    bpath=c.fusion.OUT/f'FUSION-rcaeval-root-{stem}'
    b=c.base.report.payload(bpath)
    assert cal['base_sha256']==c.gat.digest(path)==b['source_sha256']
    assert cal['fusion_sha256']==c.gat.digest(bpath) and cal['fit_keys']==d['fit'] and d['keys']==b['keys']
    fit,val=d['fit'],d['keys']
    seed=d['seed']
    root={k:int(np.argmax(a)) for k,a in zip(fit+val,cal['fit_logits']+b['logits']['P1/real'],strict=True)}
    assert all(d['node_ids'][k]==data[k]['ids'] for k in fit+val)
    features={k:impact_features(data,k,root[k],condition,seed) for k in fit+val}
    fit_rf,fit_gat,fit_p1={},{},{}
    for block in cal['provenance']:
        # Each block's root logit source was fit outside its prediction set. Its
        # own fusion saw a separate sibling half. Subdivide the prediction set only.
        ids=block['predicted']
        g=groups(ids)
        if len(set(g))<3:
            raise ValueError('Need three independent repeat groups for nested impact fit')
        parts=[[ids[i] for i in v] for _,v in GroupKFold(3).split(ids,groups=g)]
        for j,a in enumerate(parts):
            bfit,v=parts[(j+1)%3],parts[(j+2)%3]
            model=impact_models(features,a,target,seed)
            rf,gat=impact_predict(model,features,bfit+v)
            x=fusion_inputs(rf,gat,bfit,features)
            weight=c.fusion.p1_fit('impact',x,[target[k] for k in bfit])
            fit_rf.update({k:rf[k] for k in v}); fit_gat.update({k:gat[k] for k in v})
            fit_p1.update(zip(v,[z@weight for z in fusion_inputs(rf,gat,v,features)],strict=True))
    assert fit_rf.keys()==fit_gat.keys()==fit_p1.keys()==set(fit)
    model=impact_models(features,fit,target,seed)
    rf,gat=impact_predict(model,features,val)
    weight=c.fusion.p1_fit('impact',fusion_inputs(fit_rf,fit_gat,fit,features),[target[k] for k in fit])
    v_p1=dict(zip(val,[z@weight for z in fusion_inputs(rf,gat,val,features)],strict=True))
    casesystems={k:scope(k) for k in fit+val}
    stages=[('E1-RF',fit_rf,rf),('E1-GATv2',fit_gat,gat),('E2-P1',fit_p1,v_p1)]
    if condition=='real':
        p=c.base.report.payload(c.OUT/f'CAL-rcaeval-impact-{stem}')
        assert p['fit_keys']==fit
        v={k:np.repeat((data[k]['max_z']-p['offset'])[:,None],target[k].shape[1],axis=1) for k in val}
        stages.append(('E3-max_z',dict(zip(fit,map(np.asarray,p['fit_logits']),strict=True)),v))
    results={}
    for name,a,z in stages:
        for by in (False,True):
            cfg=impact_calibration(a,target,casesystems,by)
            results[name+('/system' if by else '/pooled')]=dict(calibration=cfg,
                rows=apply_impact(z,target,casesystems,cfg),fit=apply_impact(a,target,casesystems,cfg))
    return dict(axis=d['axis'],outer=d['outer'],seed=seed,condition=condition,results=results,
                observable={k:dict(system=scope(k),edges=len(data[k]['edges']),labeled=int((target[k]>=0).sum())) for k in val})


def impact_run(condition):
    data,_,_,affected=dev_data()
    target={k:r['target'] for k,r in affected.items()}
    # Freeze e.g. repeat group identifiers from the public dev split metadata;
    # dev_data uses conservative system/fault groups when roots are masked.
    source=sorted(c.base.OUT.glob('BASE-rcaeval-root-*.json'))
    assert len(source)==42
    for p in source:
        check_resources(OUT)
        dest=OUT/p.name.replace('BASE-rcaeval-root-',f'IMPACT-{condition}-')
        if not c.base.complete(dest):
            start=process_time()
            row=evaluate_impact(p,data,target,condition)
            c.base.write(dest,dict(**row,cpu_seconds=process_time()-start))
        print(dest.name,flush=True)


def role_probability(model,x,classes):
    p=model.predict_proba(x)
    out=np.full((len(x),classes),1e-8)
    out[:,model.classes_]=p
    return out


def role_predict(task,train,val,features,truth,seed):
    if task=='GATv2':
        # Single catalog per system; class count is globally fixed.
        mdl=fit_graph('role',[features[k] for k in train],[truth[k] for k in train],'real',seed,20,classes=6)
        with torch.inference_mode():
            v=next(batches([make_data(features[val],'real',seed)], [0]))[1]
            return mdl(v).numpy()
    x=np.concatenate([features[k].x for k in train])
    y=np.concatenate([truth[k] for k in train])
    if task=='LR':
        mdl=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500,random_state=seed))
    else:
        mdl=RandomForestClassifier(n_estimators=48,max_depth=5,random_state=seed,n_jobs=1)
    return np.log(np.maximum(role_probability(mdl.fit(x,y),features[val].x,6),1e-8))


def role_run():
    from name_v2_candidates import CLASSES
    roles=c.gat.role_inputs()
    resolver={(r['system'],r['service']):r for r in csv.DictReader((DATA/'name-rule-v2-dev/PREDICTIONS.csv').open(encoding='utf-8-sig'))
              if (r['cohort'],r['model'])==('RCAEval dev','v2-rule')}
    truth={}
    feats={}
    rule_rows={}
    for sys in SYSTEMS:
        ids=roles['ids'][sys]
        _,x,edges,_,_=roles['rows'][sys]
        tokens=[{n[i:i+3]:1 for i in range(max(1,len(n)-2))} for n in ids]
        word=FeatureHasher(n_features=32,input_type='dict',alternate_sign=False).transform(tokens).toarray()
        edge=make_data(Features(sys,x,edges),'real',1305).edge_index.T.numpy()
        degrees=np.column_stack([np.bincount(edge[:,i],minlength=len(x)) for i in (1,0)])
        marks=np.column_stack([degrees[:,0]==0,degrees[:,1]==0,degrees.sum(1)>=np.quantile(degrees.sum(1),.75)])
        pe=c.gat.rw.walk.rwpe(len(ids),tuple(map(tuple,edge)))
        ratios=degrees/np.maximum(degrees.sum(0),1)
        feats[sys]=Features(sys,np.column_stack([x,degrees,ratios,marks,pe,word]).astype(np.float32),edges)
        r=[resolver[sys,n] for n in ids]
        truth[sys]=np.asarray([CLASSES.index(a['truth']) for a in r])
        rule_rows[sys]=r
    def baseline(train,val):
        allowed=lambda r:r['tier']!='T4' and r['review']=='False' and r['label']!='unknown'
        rows=[r for s in train for r in rule_rows[s]]
        by=defaultdict(list)
        for r in rows:
            by[r['tier']].append(r['label']==r['truth'])
        conf=lambda r:(sum(by[r['tier']])+1)/(len(by[r['tier']])+2)
        fit=[(conf(r),r['label']==r['truth']) for r in rows if allowed(r)]
        limit=c.threshold(fit)
        accept=np.asarray([allowed(r) and limit is not None and conf(r)>=limit for r in rule_rows[val]])
        hit=np.asarray([r['label']==r['truth'] for r in rule_rows[val]])
        return accept,hit
    assert sum(map(len,truth.values()))==89
    for seed in SEEDS:
        for outer in SYSTEMS:
            start=process_time()
            check_resources(OUT)
            train=[s for s in SYSTEMS if s!=outer]
            accepted={s:baseline([t for t in train if t!=s],s)[0] for s in train}
            accepted[outer],resolver_hit=baseline(train,outer)
            scores={}
            for model in ('LR','RF','GATv2'):
                nested={s:role_predict(model,[t for t in train if t!=s],s,feats,truth,seed) for s in train}
                pred=role_predict(model,train,outer,feats,truth,seed)
                for hybrid in (False,True):
                    keep=lambda s:~accepted[s] if hybrid else np.ones(len(truth[s]),bool)
                    x=np.concatenate([nested[s][keep(s)] for s in train]); y=np.concatenate([truth[s][keep(s)] for s in train])
                    opt=minimize_scalar(lambda t:np.mean(logsumexp(x/t,axis=1)-x[np.arange(len(y)),y]/t),
                                        bounds=(.5,3),method='bounded')
                    if not opt.success or not np.isfinite(opt.fun):
                        raise ValueError(f'Role temperature fit failed: {model}/{outer}')
                    p=softmax(x/opt.x,axis=1)
                    threshold=choose_threshold(p.max(1),p.argmax(1)==y,.85)
                    q=softmax(pred/opt.x,axis=1)
                    take=keep(outer)&(q.max(1)>=threshold) if threshold is not None else np.zeros(len(q),bool)
                    good=q.argmax(1)==truth[outer]
                    if hybrid:
                        good=(take&good)|(accepted[outer]&resolver_hit)
                        take|=accepted[outer]
                    scores[('R2-' if hybrid else 'R1-')+model]=dict(T=float(opt.x),threshold=threshold,
                                  rows=np.column_stack([np.ones(len(q),int),take, take&good]).tolist(),
                                  forced=q.argmax(1).tolist(),truth=truth[outer].tolist())
            take=accepted[outer]
            scores['resolver']=dict(rows=np.column_stack([np.ones(len(take),int),take,take&resolver_hit]).tolist())
            c.base.write(OUT/f'ROLE-{outer}-{seed}.json',dict(outer=outer,seed=seed,results=scores,cpu_seconds=process_time()-start))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('impact','role'))
    parser.add_argument('--condition',default='real',choices=('real','no_edge','shuffled','random_root'))
    args=parser.parse_args()
    lock()
    torch.set_num_threads(2)
    role_run() if args.task=='role' else impact_run(args.condition)


if __name__=='__main__':
    main()
