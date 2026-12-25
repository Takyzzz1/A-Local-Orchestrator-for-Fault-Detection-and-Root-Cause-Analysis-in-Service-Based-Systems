"""Gate frozen Prompt A/B logit sources on development folds."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.model_selection import GroupKFold

import run_prompt_b as b

OUT = Path('experiments/logrca-gated-20261209')
TASKS = ('fault', 'root', 'impact')
VARIANTS = ('G1', 'G2', 'G3')
CONTROLS = ('real', 'no_edge', 'shuffled', 'no_graph_meta')
L2 = (.001, .01, .1)


def lock():
    b.lock()
    for name in ('PREREG_GATED.md', 'GATED_INPUTS.sha256'):
        p = OUT / name
        assert subprocess.check_output(['git', 'show', f'HEAD:{p.as_posix()}']) == p.read_bytes(), p
    for line in (OUT/'GATED_INPUTS.sha256').read_text().splitlines():
        h, p = line.split(maxsplit=1)
        assert b.gat.digest(p) == h, p


def pack(task, keys, values, meta, labels):
    xs, ms, ys, bounds = [], [], [], [0]
    for k, x, y in zip(keys, values, labels, strict=True):
        x = np.atleast_2d(x)
        m = meta[k]
        if task == 'root':
            t = np.arange(len(x)) == y
        else:
            t = np.asarray(y).reshape(-1)
        x = x.reshape(-1, x.shape[-1])
        take = t >= 0
        xs.append(x[take]); ms.append(m[take]); ys.append(t[take])
        if take.any():
            bounds.append(bounds[-1]+int(take.sum()))
    return np.concatenate(xs), np.concatenate(ms), np.concatenate(ys), np.array(bounds)


def loss(task, score, target, bounds):
    if task != 'root':
        return np.mean(np.logaddexp(0, score)-target*score), (expit(score)-target)/len(target)
    sizes = np.diff(bounds)
    peak = np.maximum.reduceat(score, bounds[:-1])
    e = np.exp(score-np.repeat(peak, sizes))
    mass = np.add.reduceat(e, bounds[:-1])
    return (np.sum(np.log(mass)+peak)-score[target == 1].sum())/len(sizes), (e/np.repeat(mass, sizes)-target)/len(sizes)


def mix(kind, x, m, beta):
    if kind == 'G3':
        p = softmax(m@beta.reshape(m.shape[1], x.shape[1]), axis=1)
        return (p*x).sum(1), p
    g = expit(m@beta)
    return x[:, 1]+g*(x[:, 0]-x[:, 1]), np.column_stack([g, 1-g])


def normalize(fit, val, kind):
    if kind == 'G1':
        return np.ones((len(fit), 1)), np.ones((len(val), 1))
    center = fit.mean(0)
    scale = fit.std(0)
    scale[scale <= 1e-8] = 1
    return tuple(np.column_stack([np.clip((x-center)/scale,-10,10), np.ones(len(x))]) for x in (fit,val))


def train(task, kind, packet, l2):
    x, meta, y, bounds = packet
    m, _ = normalize(meta, meta, kind)
    if len(y) == 0:
        raise ValueError('No development targets for gate')
    shape = (m.shape[1], x.shape[1]) if kind == 'G3' else (m.shape[1],)
    def objective(beta):
        score, p = mix(kind, x, m, beta)
        value, grad = loss(task, score, y, bounds)
        if kind == 'G3':
            jac = m.T@(p*(x-score[:,None])*grad[:,None])
        else:
            jac = m.T@(p[:,0]*p[:,1]*(x[:,0]-x[:,1])*grad)
        regular = beta.reshape(shape).copy()
        regular[-1] = 0
        return value + l2*(regular.ravel()@regular.ravel())/2, jac.ravel()+l2*regular.ravel()
    opt = minimize(objective, np.zeros(np.prod(shape)), jac=True, method='L-BFGS-B',
                   bounds=[(-12,12)]*int(np.prod(shape)), options={'maxiter':100,'ftol':1e-8})
    if not np.isfinite(opt.fun) or (not opt.success and opt.nit!=100):
        raise ValueError(str(opt.message))
    return opt.x


def case(k):
    return k[0] if isinstance(k, tuple) else k


def metadata(doc, key, x, raw, ppr, use_graph):
    task, ds = doc['task'], doc['dataset']
    cid = case(key)
    if ds == 'rcaeval':
        row = b.gat.rw.TEMP['data'][cid]
        edges = row['edges']
        frame = (row['fault'][key[1]][:, :14] if task=='fault' else row['root'][:, :14])
        missing = ~frame[:,7:14].astype(bool).all(1)
    else:
        _, frame, edges, *_ = list(b.gat.corpus.windows(b.gat.CORPUS[cid]))[key[1] if task=='fault' else 1]
        missing = ~frame[:,4].astype(bool)
    n = len(missing)
    degree = np.zeros((n,2))
    for a,z in set(map(tuple,edges)):
        degree[z,0]+=1; degree[a,1]+=1
    graph = np.column_stack((degree, np.full(n,len(set(map(tuple,edges)))), ppr))
    x = np.atleast_2d(x)
    if task == 'fault':
        graph, missing = graph.mean(0,keepdims=True), np.asarray([missing.any()])
    elif task == 'root' and ds == 'corpus':
        graph, missing = graph[:3], missing[:3]
    if task == 'impact':
        graph = np.repeat(graph,x.shape[1],axis=0)
        missing = np.repeat(missing,x.shape[1])
    x = x.reshape(-1,x.shape[-1])
    confidence = []
    for v in raw:
        if task == 'fault':
            conf=np.array([expit(abs(float(v)))])
        elif task == 'root':
            conf=softmax(v[:len(x)])
        else:
            v=np.asarray(v)
            if v.ndim==1:
                v=expit(abs(v))[:,None]*np.ones((1, len(x)//len(v)))
                conf=v.reshape(-1)
            else:
                conf=expit(abs(v)).reshape(-1)
        confidence.append(conf)
    local = np.column_stack((abs(x[:,0]-x[:,1]), *confidence, missing))
    return np.column_stack((graph,local)) if use_graph else local


def fit_and_score(doc, store, test, fy, vy, ppr, condition):
    task, ds = doc['task'], doc['dataset']
    fk, vk = list(fy), list(vy)
    cond = 'real' if condition == 'no_graph_meta' else condition
    # P1 uses fold-fit scaling for scalar window logits and within-case node scaling.
    x,z,names = b.p1_data(task,ds,store,test,fk,vk,cond)
    rf = 'RF_full' if 'RF_full' in names else 'RF_diagnostic'
    order = [names.index(b.MASKS[cond]), names.index(rf), names.index('MLP')]
    if task=='impact':
        order.append(names.index('max_z'))
    def rows(keys, matrices, source):
        values=[np.asarray(v)[...,order] for v in matrices]
        meta={k:metadata(doc,k,v,[source[k][names[i]] for i in order],ppr[k],condition!='no_graph_meta')
              for k,v in zip(keys,values,strict=True)}
        return dict(zip(keys,values,strict=True)),meta
    x,xm = rows(fk,x,store)
    z,zm = rows(vk,z,test)
    def gate_meta(m, kind):
        if kind != 'G2':
            return m
        start = 0 if condition == 'no_graph_meta' else 4
        return np.column_stack([m[:, :start+3], m[:, -1]])
    def data(keys, kind, xs=x, ms=xm, y=fy):
        return pack(task,keys,[xs[k][..., :2] if kind!='G3' else xs[k] for k in keys],
                    {k:gate_meta(ms[k],kind) for k in keys},[y[k] for k in keys])
    inner=[]
    for block in doc['oof']:
        ids=block['predict']
        groups=b.gat.groups(task,ds,ids)
        # A Corpus B source block may contain one complete family. Skip it for tuning.
        if len(set(groups))<2:
            continue
        for a,v in GroupKFold(2).split(ids,groups=groups):
            aa,vv=({ids[i] for i in index} for index in (a,v))
            ka,kv=([k for k in fk if case(k) in part] for part in (aa,vv))
            t,u=data(ka,'G2'),data(kv,'G2')
            if len(t[2]) and len(u[2]):
                inner.append((t,u))
    def select():
        if not inner:
            return .01
        def score(l2):
            result=[]
            for a,v in inner:
                w=train(task,'G2',a,l2)
                _,m=normalize(a[1],v[1],'G2')
                s,_=mix('G2',v[0],m,w)
                result.append(loss(task,s,v[2],v[3])[0])
            return np.mean(result)
        return min(L2,key=score)
    records={}
    for kind in VARIANTS:
        fit=data(fk,kind)
        l2=select() if kind=='G2' else .01 if kind=='G3' else 0.
        w=train(task,kind,fit,l2)
        result=[]
        weights=[]
        for k in vk:
            v=z[k][..., :2] if kind!='G3' else z[k]
            _,m=normalize(fit[1],gate_meta(zm[k],kind),kind)
            score,p=mix(kind,np.atleast_2d(v).reshape(-1,v.shape[-1]),m,w)
            result.append(float(score[0]) if task=='fault' else score.reshape(v.shape[:-1]))
            weights.append(p.tolist())
        records[kind]=dict(score=b.gat.metrics(task,ds,vk,result,list(vy.values()))['primary'],
                           l2=l2, inner_splits=len(inner), weights=weights if condition=='real' else None)
    return records


def run(path):
    result=OUT/path.name.replace('BASE-','GATED-')
    if b.base.complete(result):
        return
    b.gat.rw.app.check_resources(OUT)
    d,fit,val=b.load(path)
    ds,task=d['dataset'],d['task']
    fk,y=b.base.report.truth(task,ds,d['fit'])
    vk,z=b.base.report.truth(task,ds,d['val'])
    ppr=dict(zip(map(b.key,d['keys']),d['ppr'],strict=True))
    original=b.base.report.payload(Path(d['source']['path']))
    for block, source in zip(d['oof'],original['oof'],strict=True):
        assert block['keys']==source['keys']
        ppr.update(zip(map(b.key,block['keys']),source['ppr'],strict=True))
    f=b.base.report.payload(b.OUT/path.name.replace('BASE-','FUSION-'))
    assert f['source_sha256']==b.gat.digest(path) and list(map(b.key,f['keys']))==vk
    outcomes={control:fit_and_score(d,fit,val,dict(zip(fk,y)),dict(zip(vk,z)),ppr,control) for control in CONTROLS}
    scope=[]
    for k in vk:
        if ds=='rcaeval':
            system,family,*_=b.gat.rw.TEMP['scope'][case(k)]
            edges=b.gat.rw.TEMP['data'][case(k)]['edges']
        else:
            r=b.gat.CORPUS[case(k)]
            system,family=r['cohort'],r['family']
            edges=r['dependency_edges']
        scope.append([system,family,bool(edges)])
    b.base.write(result,dict(**{k:d[k] for k in ('task','dataset','axis','outer','seed','val','keys')},
                            scope=scope, comparison={k:f['scores'][k]['primary'] for k in ('P1/real','P3-dense/real')},
                            variants=outcomes))
    print(result.name,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',choices=('rcaeval','corpus'))
    a=parser.parse_args()
    lock()
    ds=a.dataset
    b.gat.datasets_init(b.gat.rw.temporal_data() if ds=='rcaeval' else {'targets':{}},
                        list(b.gat.corpus.inputs()) if ds=='corpus' else [],{})
    paths=sorted(p for p in b.base.OUT.glob(f'BASE-{ds}-*.json') if p.name.split('-')[2] in TASKS)
    assert len(paths)==(126 if ds=='rcaeval' else 45)
    for p in paths:
        run(p)


if __name__=='__main__':
    main()
