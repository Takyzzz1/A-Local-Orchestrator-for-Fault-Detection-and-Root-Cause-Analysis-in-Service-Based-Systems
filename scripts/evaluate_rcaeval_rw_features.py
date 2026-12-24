"""One-factor walk ablations with the existing RCAEval GATv2 heads."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import hmac
import json
from pathlib import Path
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

import gnn_app_models as app
import gnn_app_telemetry as telemetry
import gnn0_rcaeval_ladder as ladder
import replay_rcaeval_blind_dev as blind
import rw_features as walk
import train_rcaeval_gnnp_v2 as impact
from prepare_rcaeval_phase1 import canonical, opaque


OUT=Path('experiments/gatv2-rw-fusion-20261208')
FAMILIES=('base','legacy','policy','radius','token','rwpe','ppr')
CONDITIONS=('real','edge_free','shuffled')
RADIUS=(2,3,4)
TEMP={}


def lock():
    for n in ('PREREG_STEP1.md','STEP1_INPUTS.sha256'):
        p=OUT/n
        assert subprocess.check_output(['git','show',f'HEAD:{p.as_posix()}'])==p.read_bytes()
    for line in (OUT/'STEP1_INPUTS.sha256').read_text().splitlines():
        sha,p=line.split(maxsplit=1)
        assert blind.digest(Path(p))==sha,p
    torch.set_num_threads(1)


def write(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,allow_nan=False)


def bootstrap(values):
    v=np.asarray(values)
    rng=np.random.default_rng(1305)
    return np.quantile(v[rng.integers(0,len(v),(10000,len(v)))].mean(axis=1),[.025,.975]).tolist()


@lru_cache(maxsize=300)
def candidate_ppr(n, edges, alpha):
    return walk.ppr(n, edges, alpha)


@lru_cache(maxsize=240)
def describe(n,edges,mode,k,alpha,z,anchor,seed):
    if mode=='rwpe':
        return walk.rwpe(n,edges)
    if mode=='ppr':
        a=candidate_ppr(n,edges,alpha)
        s=np.log1p(np.maximum(z,0))
        return np.column_stack((a@s,a[anchor] if anchor>=0 else a.mean(axis=0),a.diagonal()))
    return walk.contexts(n,edges,k,seed,z=z if mode=='token' else None,
                         draws=8,bidirectional=mode!='legacy',restart=mode!='legacy').astype(np.float32)


def build(rows,mode,k,alpha,seed,condition,projection=None,fit=False):
    values=[]
    for c,x,e,z,root in rows:
        real=app.Features(c,x,e)
        view=app.make_data(real,condition,seed).edge_index.T.tolist()
        edges=tuple(map(tuple,view))
        cache_mode = 'policy' if mode == 'radius' else mode
        signal = tuple(z) if mode == 'ppr' else tuple(np.digitize(z, [.5, 1., 3.])) if mode == 'token' else ()
        if mode == 'token':
            # Map bins to canonical values with the same token encoding.
            signal = tuple((0., .5, 1., 3.)[i] for i in signal)
        v = (describe(len(x), edges, cache_mode, k if mode != 'rwpe' else 0,
                      alpha if mode == 'ppr' else 0., signal, root if mode == 'ppr' else -1,
                      seed if context_mode(mode) else 0) if mode != 'base' else None)
        values.append((c,x,edges,v))
    context=context_mode(mode)
    if context and fit:
        v=np.concatenate([x[3] for x in values])
        generator=np.random.default_rng(seed)
        sample=v if len(v)<=4096 else v[generator.choice(len(v),4096,replace=False)]
        projection=TruncatedSVD(n_components=min(8,len(sample),sample.shape[1]-1),random_state=seed).fit(sample)
    features=[]
    for c,x,e,v in values:
        if context:
            v=projection.transform(v)
        features.append(app.Features(c,np.column_stack((x,v)) if v is not None else x,e))
    return features,projection


def context_mode(mode):
    return mode in ('legacy', 'policy', 'radius', 'token')


def pooled(feat):
    return np.asarray([np.r_[r.x.mean(axis=0),r.x.max(axis=0)] for r in feat])


def raw_predict(task,model,features):
    items=[app.make_data(f,'real',1305) for f in features]
    output=[]
    with torch.inference_mode():
        for _,d in app.batches(items,list(range(len(items)))):
            v=model(d)
            if task=='fault':
                output.extend(v.tolist())
            else:
                output.extend(x.numpy() for x in v.split(d.ptr.diff().tolist()))
    return output


def role():
    graphs=blind.read(blind.BASE/'depth-audit/P2_GRAPHS.json')
    src=blind.SOURCE
    seal=ladder.old.manifest(src)
    key=ladder.old.verified(src,seal,'scorer-key').read_bytes()
    cases=list(blind.rows(src/'TIMING_METADATA.csv'))
    labels={(r['system'],r['canonical']):(r['L1'],r['L2']) for r in blind.rows(blind.BASE/'gnn0-clean-dev/CLEAN_IDENTITIES.csv')}
    coarse={r['L2']:r['L2_COARSE'] for r in blind.rows(blind.BASE/'gnn0-teacher-dev/L2_COARSE_MAP.csv')}
    classes=sorted(set(coarse.values()))
    parent={coarse[b]:a for a,b in labels.values()}
    l1=np.asarray([parent[k] for k in classes])
    decisions={(r['system'],r['raw']):r['canonical'] for r in blind.rows(blind.BASE/'gnn0-clean-dev/IDENTITY_AUDIT.csv')}
    rows,y={},{}
    for s in graphs:
        ids,x,e,_=ladder.features.build_features(src,seal,blind.BASE,s,list(graphs),cases,
                    defaultdict(lambda:('unknown','unknown')),decisions,key)
        assert ids==graphs[s]['ids'] and sorted(map(tuple,e))==sorted(map(tuple,graphs[s]['edges']))
        x=np.nan_to_num(x[:,ladder.STRICT],nan=0.)
        anchors=x[:,:7]
        d=np.abs(anchors-np.median(anchors,axis=0))
        z=np.max(d/np.maximum(np.median(d,axis=0)*1.4826,.01),axis=1)
        rows[s]=(s,x,e,z,-1)
        y[s]=np.asarray([classes.index(coarse[labels[s,n][1]]) for n in ids])
    original=list(blind.rows(blind.BASE/'rw-baselines'/'GNN0.csv'))
    def metrics(s,p):
        return dict(l1=float(f1_score(l1[y[s]],l1[p],labels=np.unique(l1[y[s]]),average='macro',zero_division=0)),
                    l2=float(f1_score(y[s],p,labels=np.unique(y[s]),average='macro',zero_division=0)))
    def infer(fit,s,mode,k,alpha,seed,cond,model_type):
        x,project=build([rows[j] for j in fit],mode,k,alpha,seed,cond,fit=True)
        v,_=build([rows[s]],mode,k,alpha,seed,cond,projection=project)
        if model_type=='RF':
            model=blind.phase.model().set_params(random_state=seed).fit(np.concatenate([f.x for f in x]),np.concatenate([y[j] for j in fit]))
            p=model.predict(v[0].x)
            return p,None
        model=app.fit('role',x,[y[j] for j in fit],'real',seed,15,classes=len(classes))
        logits=raw_predict('role',model,v)[0]
        return logits.argmax(axis=1),logits
    for held in sorted(rows):
        fit=[s for s in rows if s!=held]
        def cv(mode,k,alpha):
            return np.mean([metrics(b,infer([a],b,mode,k,alpha,1305,'real','RF')[0])['l1']
                            for a,b in (fit,fit[::-1])])
        k=max(RADIUS,key=lambda a:(cv('radius',a,.55),-a))
        alpha=max(walk.ALPHAS,key=lambda a:(cv('ppr',3,a),-a))
        journal=[]
        for mode in FAMILIES:
            for cond in CONDITIONS:
                for seed in app.SEEDS:
                    for typ in ('RF','GATv2'):
                        radius=k if mode in ('radius','token') else 3
                        p,q=infer(fit,held,mode,radius,alpha,seed,cond,typ)
                        journal.append(dict(task='GNN0',axis='system',outer=held,mode=mode,condition=cond,seed=seed,
                                            model=typ,prediction=p.tolist(),logits=q.tolist() if q is not None else None,
                                            classes=classes,fit=fit,ids=graphs[held]['ids']))
        write(f'GNN0-{held}-PREDICTIONS.json',journal)
        scores=[dict(**{a:r[a] for a in ('mode','condition','seed','model')},**metrics(held,r['prediction'])) for r in journal]
        strongest=[float(r['L1']) for r in original if r['system']==held and r['method']=='RF_STRICT']
        write(f'GNN0-{held}-RESULTS.json',dict(system=held,k=k,alpha=alpha,expected_walk=alpha/(1-alpha),
                                             rf_strict=float(np.mean(strongest)),scores=scores))
        print('GNN0',held,k,alpha,flush=True)


def temporal_data():
    data=telemetry.cache()
    seal=blind.phase.pilot.common.manifest(blind.SOURCE)
    key=blind.phase.pilot.common.verified(blind.SOURCE,seal,'scorer-key').read_bytes()
    scope={}
    roots={}
    for path in sorted(blind.BASE.glob('parquet-*/validation.json')):
        for r in blind.read(path)['cases']:
            c=opaque(key,r['case_id'])
            root=canonical(r['system'],r['root_service'])
            scope[c]=r['system'],r['fault_type'],root
            roots[c]=data[c]['ids'].index(opaque(key,f'{c}:{root}'))
    a1={}
    for r in impact.read_records(impact.OUT/'A1_TARGETS.jsonl'):
        c=r['case']
        ids={n:i for i,n in enumerate(data[c]['ids'])}
        y=np.full((len(ids),3),-1,dtype=np.int8)
        normal=(data[c]['max_z']>=0)&(data[c]['max_z']<3)
        for e in r['targets']:
            assert normal[ids[e['node']]]==e['early_normal']
            y[ids[e['node']]]=[-1 if v is None else v for v in e['labels']]
        a1[c]=dict(target=y,normal=normal)
    slots={c:hmac.digest(key,c.encode(),hashlib.sha256)[0]%2 for c in data}
    return dict(data=data,scope=scope,roots=roots,targets=a1,slots=slots)


def init(data):
    global TEMP
    TEMP=data
    impact.CASES=data['targets']
    torch.set_num_threads(1)


def slots_for(task,ids,root_hint):
    rows=[]
    keys=[]
    for c in ids:
        r=TEMP['data'][c]
        if task=='fault':
            for i,x in enumerate(r['fault']):
                z=np.expm1(x[:,:7]).max(axis=1)
                rows.append((f'{c}-{i}',x[:,:-3],r['edges'],z,-1))
                keys.append((c,i))
        else:
            x=r['root'][:,:-3]
            if task=='impact':
                x=impact.features(dict(ids=r['ids'],edges=r['edges'],x=x),root_hint[c])
            rows.append((c,x,r['edges'],r['max_z'],root_hint.get(c,-1)))
            keys.append(c)
    return rows,keys


def targets(task,keys):
    if task=='fault':
        return [int(i!=TEMP['slots'][c]) for c,i in keys]
    if task=='root':
        return [TEMP['roots'][c] for c in keys]
    return [np.where(TEMP['targets'][c]['normal'][:,None],TEMP['targets'][c]['target'],-1) for c in keys]


def scores(task,keys,p):
    if task=='fault':
        y=targets(task,keys)
        return dict(primary=float(roc_auc_score(y,p)))
    if task=='root':
        a=[blind.phase.ranks(np.asarray(v),TEMP['roots'][c]) for c,v in zip(keys,p,strict=True)]
        one,three,mrr=np.mean(a,axis=0)
        return dict(primary=float(one),hit3=float(three),mrr=float(mrr))
    rows=[impact.score(keys,p,h,fresh) for h in range(3) for fresh in (False,True)]
    present=[r['ap_case'] for r in rows[1::2] if r['ap_case'] is not None]
    return dict(primary=float(np.mean(present)) if present else None,by_horizon=rows)


def rf_scores(task,fit,val,y,seed):
    if task=='fault':
        clf=blind.phase.model().set_params(random_state=seed).fit(pooled(fit),y)
        return clf.predict_proba(pooled(val))[:,1].tolist()
    x=np.concatenate([r.x for r in fit])
    vv=np.concatenate([r.x for r in val])
    bounds=np.cumsum([len(r.x) for r in val])[:-1]
    if task=='root':
        yy=np.concatenate([np.arange(len(r.x))==i for r,i in zip(fit,y,strict=True)])
        clf=blind.phase.model().set_params(random_state=seed).fit(x,yy)
        return np.split(clf.predict_proba(vv)[:,1],bounds)
    yy=np.concatenate(y)
    result=np.zeros((len(vv),3))
    for h in range(3):
        known=yy[:,h]>=0
        if len(np.unique(yy[known,h]))<2:
            result[:,h]=float(yy[known,h].mean()) if known.any() else 0.
        else:
            clf=blind.phase.model().set_params(random_state=seed).fit(x[known],yy[known,h])
            result[:,h]=clf.predict_proba(vv)[:,1]
    return np.split(result,bounds)


def tune_temporal(task,fold,train,keys):
    fit=fold['fit']
    idx=sorted({TEMP['scope'][c] for c in fit})
    rank={k:i for i,k in enumerate(idx)}
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=1305).split(
        fit,groups=[rank[TEMP['scope'][c]] for c in fit]))
    left,right=[{fit[i] for i in part} for part in (a,b)]
    def select(scope):
        keep=[i for i,t in enumerate(keys) if (t[0] if task=='fault' else t) in scope]
        return [train[i] for i in keep],[keys[i] for i in keep]
    tx,ty=select(left)
    vx,vy=select(right)
    def metric(k):
        x,proj=build(tx,'radius',k,.55,1305,'real',fit=True)
        val,_=build(vx,'radius',k,.55,1305,'real',projection=proj)
        value=scores(task,vy,rf_scores(task,x,val,targets(task,ty),1305))['primary']
        return value if value is not None else -1.
    def ppr_metric(alpha):
        pp=[]
        for _,x,e,z,root in train:
            f=describe(len(x),tuple(map(tuple,e)),'ppr',3,alpha,tuple(z),root,1305)
            if task=='fault':
                pp.append(float(f[:,0].max()))
            elif task=='root':
                pp.append(f[:,0])
            else:
                pp.append(np.repeat(f[:,1,None],3,axis=1))
        value=scores(task,keys,pp)['primary']
        return value if value is not None else -1.
    return max(RADIUS,key=lambda k:(metric(k),-k)),max(walk.ALPHAS,key=lambda a:(ppr_metric(a),-a))


def temporal_fold(task,fold):
    axis,outer=fold['axis'],fold['outer']
    key=f'{task}-{axis}-{outer}'
    if (OUT/f'{key}-RESULTS.json').is_file() and (OUT/f'{key}-PREDICTIONS.json').is_file():
        return key
    hints={}
    if task=='impact':
        g=telemetry.OUT/'gnn2'
        path=g/f'{axis}-{outer}.pred.json'
        assert blind.digest(path)==blind.read(g/'PREDICTIONS_SHA256.json')[path.name]
        selected=blind.read(path)['selection']
        assert set(selected['oof'])==set(fold['fit']) and set(selected['validation'])==set(fold['val'])
        hints={**selected['oof'],**selected['validation']}
    tx,ty=slots_for(task,fold['fit'],hints)
    vx,vy=slots_for(task,fold['val'],hints)
    # Structural PPR must use candidate rows, not a root input for GNN2.
    k,alpha=tune_temporal(task,fold,tx,ty)
    truth=targets(task,ty)
    journal=[]
    for mode in FAMILIES:
        if (OUT/f'{key}-RESULTS.json').is_file() and (OUT/f'{key}-PREDICTIONS.json').is_file():
            return key
        radius=k if mode in ('radius','token') else 3
        for cond in CONDITIONS:
            for seed in app.SEEDS:
                x,proj=build(tx,mode,radius,alpha,seed,cond,fit=True)
                val,_=build(vx,mode,radius,alpha,seed,cond,projection=proj)
                rf=rf_scores(task,x,val,truth,seed)
                model=app.fit(task,x,truth,'real',seed,15,classes=3 if task=='impact' else 1)
                logits=raw_predict(task,model,val)
                for typ,values in [('GATv2',logits),('RF',rf)]:
                    journal.append(dict(mode=mode,condition=cond,model=typ,seed=seed,
                         scores=[v.tolist() if hasattr(v,'tolist') else v for v in values]))
        print(task,axis,outer,mode,flush=True)
    write(key+'-PREDICTIONS.json',dict(task=task,axis=axis,outer=outer,fit=fold['fit'],keys=vy,
                                      candidate_ids=[TEMP['data'][c]['ids'] for c in fold['val']],values=journal))
    results=[]
    for record in journal:
        for system in ('all',*sorted({TEMP['data'][c]['system'] for c in fold['val']})):
            keep=[i for i,x in enumerate(vy) if system=='all' or TEMP['data'][x[0] if task=='fault' else x]['system']==system]
            v=[record['scores'][i] for i in keep]
            pred=[np.asarray(a) for a in v] if task!='fault' else v
            results.append(dict(**{a:record[a] for a in ('mode','condition','model','seed')},system=system,
                                cases=len(keep),**scores(task,[vy[i] for i in keep],pred)))
    write(key+'-RESULTS.json',dict(axis=axis,outer=outer,k=k,alpha=alpha,expected_walk=alpha/(1-alpha),rows=results))
    return key


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('GNN0','fault','root','impact'))
    parser.add_argument('--fold', action='append', metavar='AXIS:OUTER',
                        help='Run a subset of the registered development folds.')
    args=parser.parse_args()
    lock()
    if args.task=='GNN0':
        role()
        return
    folds=blind.read(blind.PHASE/'SPLITS.json')['folds']
    if args.fold:
        keys = {f"{fold['axis']}:{fold['outer']}": fold for fold in folds}
        if not set(args.fold) <= set(keys):
            parser.error('Fold selection includes an unregistered key.')
        folds = [keys[key] for key in dict.fromkeys(args.fold)]
    remaining = []
    for fold in folds:
        stem = f"{args.task}-{fold['axis']}-{fold['outer']}"
        pred, metrics = (OUT/f'{stem}-{name}.json' for name in ('PREDICTIONS', 'RESULTS'))
        if pred.exists() != metrics.exists():
            raise SystemExit(f'Incomplete exclusive output pair: {stem}')
        if not metrics.exists():
            remaining.append(fold)
    if not remaining:
        return
    if not args.fold:
        # Keep the queued work in the opposite order from forward subset runs.
        remaining.reverse()
    _, ram = app.check_resources(OUT)
    # Workers hold separate feature caches on Windows. Leave the runtime floor
    # plus headroom for the parent and transient batches.
    workers = min(5, len(remaining), max(1, int((ram / 2**30 - 3.5) / .55)))
    print(f'{args.task}: {len(remaining)} development folds, {workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(temporal_data(),)) as pool:
        list(pool.map(temporal_fold,[args.task]*len(remaining),remaining))


if __name__=='__main__':
    main()
