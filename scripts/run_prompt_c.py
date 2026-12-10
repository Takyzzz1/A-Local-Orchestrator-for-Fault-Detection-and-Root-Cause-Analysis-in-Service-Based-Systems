"""Calibrate and refit the development-only Prompt C product pipeline."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GroupKFold
import torch

import run_prompt_b as fusion
from gatv2_shared_encoder import EncoderConfig, WholeNetwork


base, gat = fusion.base, fusion.gat
OUT = Path('experiments/logrca-product-freeze-20261209')
RULE = Path('runs/rcaeval-v2/name-rule-v2-dev')
CHOICE = {'fault':'P1/real','root':'P1/real','impact':'max_z','role':'resolver'}
SEED = 1305


def lock():
    fusion.lock()
    for p in (OUT/'PREREG_PROMPT_C.md',OUT/'SELECTION.md',OUT/'PROMPT_C_INPUTS.sha256'):
        if subprocess.check_output(['git','show',f'HEAD:{p.as_posix()}'])!=p.read_bytes():
            raise ValueError(f'Uncommitted Prompt C input: {p}')
    for manifest in (OUT/'PROMPT_C_INPUTS.sha256',fusion.OUT/'PROMPT_B_ARTIFACTS.sha256'):
        for line in manifest.read_text().splitlines():
            sha,p=line.split(maxsplit=1)
            if gat.digest(p)!=sha:
                raise ValueError(f'SHA-256 conflict: {p}')


def choose(a,b):
    picks={}
    for task in CHOICE:
        metrics={}
        for model in ('MLP','P0-FULL','RF_full','RF_diagnostic','RF_STRICT','max_z',
                      'P1/real','P3-dense/real','P3-dense/no_gat'):
            matrix=defaultdict(lambda:defaultdict(list))
            for row in a['folds'] if '/' not in model else b['rows']:
                if (row['dataset'],row['task'])!=('rcaeval',task):
                    continue
                score=row.get('values',row.get('scores')).get(model)
                if score and score['primary'] is not None:
                    matrix[row['seed']][row['axis']].append(score['primary'])
            if matrix:
                if set(matrix)!={1305,1306,1307}:
                    raise ValueError(f'Incomplete seed scope for {task}/{model}')
                seed_scores=[mean(mean(v) for v in matrix[s].values()) for s in sorted(matrix)]
                metrics[model]=dict(mean=mean(seed_scores),sd=stdev(seed_scores),seeds=seed_scores)
        peak=max(v['mean'] for v in metrics.values())
        best=min((n for n,v in metrics.items() if peak-v['mean']<.005),
                 key=lambda n:(metrics[n]['sd'],-metrics[n]['mean'],n))
        picks[task]=dict(selected='resolver' if task=='role' and peak<.70 else best,
                         candidate=best,candidates=metrics)
    if {k:v['selected'] for k,v in picks.items()}!=CHOICE:
        raise ValueError('Registered product choices do not match frozen dev scores')
    return picks


def init(temporal):
    gat.datasets_init(temporal,[],{})


def case(k):
    return k[0] if isinstance(k,(tuple,list)) else k


def oof_p1(doc,fit,fit_keys,y):
    """Fit temporary meta weights on siblings never seen by the base of that block."""
    task=doc['task']
    lookup={fusion.key(k):i for i,k in enumerate(fit_keys)}
    output={}
    provenance=[]
    for b in doc['oof']:
        ids=b['predict']
        groups=gat.groups(task,'rcaeval',ids)
        for a,v in GroupKFold(2).split(ids,groups=groups):
            train={ids[i] for i in a}
            test={ids[i] for i in v}
            ka=[fusion.key(k) for k in b['keys'] if case(k) in train]
            kv=[fusion.key(k) for k in b['keys'] if case(k) in test]
            if train&test or set(b['train'])&(train|test) or set(kv)&set(output):
                raise ValueError('Nested calibration has overlapping training and prediction units')
            x,z,_=fusion.p1_data(task,'rcaeval',fit,fit,ka,kv,'real')
            w=fusion.p1_fit(task,x,[y[lookup[k]] for k in ka])
            output.update(zip(kv,[row@w for row in z],strict=True))
            provenance.append(dict(base_train=b['train'],meta_train=sorted(train),predicted=sorted(test)))
    return [output[fusion.key(k)] for k in fit_keys],provenance


def impact_score(keys):
    return [np.repeat(gat.rw.TEMP['data'][c]['max_z'][:,None],3,axis=1) for c in keys]


def cutoff_max_z(raw,y):
    x,t=flatten_binary(raw,y)
    if not len(t) or not t.any():
        raise ValueError('No positive dev labels for max_z breakpoint')
    p,r,threshold=precision_recall_curve(t,x)
    f1=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
    return float(threshold[np.flatnonzero(f1==f1.max())[-1]])


def flatten_binary(logits,y):
    z=np.concatenate([np.asarray(v).reshape(-1) for v in logits])
    t=np.concatenate([np.asarray(v).reshape(-1) for v in y])
    keep=t>=0
    return z[keep],t[keep]


def temperature(task,logits,y):
    if task=='root':
        def nll(t):
            return mean(float(logsumexp(np.asarray(v)/t)-v[i]/t) for v,i in zip(logits,y,strict=True))
    else:
        z,y=flatten_binary(logits,y)
        def nll(t):
            x=z/t
            return float(np.mean(np.logaddexp(0,x)-y*x))
    opt=minimize_scalar(lambda x:nll(np.exp(x)),bounds=(-4,4),method='bounded')
    if not opt.success or not np.isfinite(opt.fun):
        raise ValueError('Temperature fit failed')
    return float(np.exp(opt.x))


def ece(conf,correct):
    conf,correct=np.asarray(conf),np.asarray(correct)
    if not len(conf):
        return None
    bins=np.minimum((conf*10).astype(int),9)
    count=np.bincount(bins,minlength=10)
    prob=np.bincount(bins,weights=conf,minlength=10)
    hit=np.bincount(bins,weights=correct,minlength=10)
    return float(abs(prob-hit).sum()/count.sum())


def units(task,keys,logits,y,temp):
    cases={}
    confidence,correct=[],[]
    grouped=defaultdict(list)
    for k,s,label in zip(keys,logits,y,strict=True):
        z=np.asarray(s)/temp
        if task=='root':
            p=np.exp(z-logsumexp(z))
            c=float(p.max())
            hit=bool(np.sum(z==z.max())==1 and z.argmax()==label)
            confidence.append(c); correct.append(hit)
            cases[k]=(c,hit)
        elif task=='fault':
            p=float(expit(z))
            c=max(p,1-p)
            hit=bool((p>=.5)==label)
            confidence.append(c); correct.append(hit)
            grouped[k[0]].append((c,hit))
        else:
            mask=np.asarray(label)>=0
            v=gat.rw.TEMP['data'][k]['max_z']
            early=(v>=0)&(v<3)
            if np.any(mask&~early[:,None]):
                raise ValueError('An impact target bypassed the locked early-normal eligibility')
            p=expit(z)
            c=np.maximum(p,1-p)
            hit=(p>=.5)==label
            confidence.extend(c[mask].tolist()); correct.extend(hit[mask].tolist())
            if mask.any():
                cases[k]=(float(c[early].min()),bool(hit[mask].all()))
    for k,slots in grouped.items():
        if len(slots)!=2:
            raise ValueError('GNN1 case lost a window')
        cases[k]=(min(c for c,_ in slots),all(h for _,h in slots))
    return cases,confidence,correct


def threshold(rows):
    groups=defaultdict(list)
    for conf,hit in rows:
        groups[conf].append(hit)
    accepted=correct=0
    limit=None
    for conf,h in sorted(groups.items(),reverse=True):
        accepted+=len(h)
        correct+=sum(h)
        if correct/accepted>=.70:
            limit=float(conf)
    return limit


def coverage(rows,limit,eligible=None):
    accepted=[(c,h) for c,h in rows.items()
              if limit is not None and h[0]>=limit and (eligible is None or c in eligible)]
    return dict(n=len(rows),accepted=len(accepted),correct=sum(h[1] for _,h in accepted),
                coverage=len(accepted)/len(rows) if rows else None,
                accuracy=mean(h[1] for _,h in accepted) if accepted else None)


def evaluate(path):
    gat.rw.app.check_resources(OUT)
    name=OUT/path.name.replace('BASE-','CAL-',1)
    if base.complete(name):
        return
    d,fit,_=fusion.load(path)
    task=d['task']
    fit_keys,y=base.report.truth(task,'rcaeval',d['fit'])
    val_keys,vy=base.report.truth(task,'rcaeval',d['val'])
    offset=None
    bpath=fusion.OUT/path.name.replace('BASE-','FUSION-',1)
    if task=='impact':
        raw=impact_score(fit_keys)
        offset=cutoff_max_z(raw,y)
        fitted=[x-offset for x in raw]
        valid=[x-offset for x in impact_score(val_keys)]
        provenance=[]
    else:
        fitted,provenance=oof_p1(d,fit,fit_keys,y)
        b=base.report.payload(bpath)
        if b['source_sha256']!=gat.digest(path) or b['keys']!=d['keys'] or b['depth']!=d['depth']:
            raise ValueError('Selected Prompt B val lineage changed')
        valid=b['logits']['P1/real']
    t=temperature(task,fitted,y)
    fit_cases,*_=units(task,fit_keys,fitted,y,t)
    val_cases,vp,vhit=units(task,val_keys,valid,vy,t)
    _,p0,h0=units(task,val_keys,valid,vy,1.)
    limit=threshold(fit_cases.values())
    base.write(name,dict(task=task,axis=d['axis'],outer=d['outer'],seed=d['seed'],depth=d['depth'],
                         T=t,threshold=limit,offset=offset,fit=coverage(fit_cases,limit),
                         val=coverage(val_cases,limit),n_val=len(d['val']),val_cases=val_cases,
                         ECE_before=ece(p0,h0),ECE_after=ece(vp,vhit),n_ece=len(vhit),
                         fit_keys=fit_keys,fit_logits=gat.freeze_value(fitted),
                         provenance=provenance,base_sha256=gat.digest(path),fusion_sha256=gat.digest(bpath)))
    print(name.name,flush=True)


def fit_rf(task,raw,y,seed):
    if task=='fault':
        feats=[gat.rw.app.Features(c,x,e) for c,x,e,*_ in raw]
        x=gat.rw.pooled(feats)
        labels=y
    else:
        x=np.concatenate([gat.rw.TEMP['data'][c]['old_root'] for c,*_ in raw])
        labels=np.concatenate([np.arange(len(r[1]))==i for r,i in zip(raw,y,strict=True)])
    return gat.rw.blind.phase.model().set_params(random_state=seed).fit(x,labels)


def features(raw,k,alpha,seed,projection=None):
    extra=[]
    fitting=projection is None
    for mode in ('rwpe','ppr','token'):
        f,p=gat.rw.build(raw,mode,k,alpha,seed,'real',projection=projection,fit=fitting)
        if mode=='token':
            projection=p
        extra.append(f)
    out=[]
    for i,(c,x,e,*_) in enumerate(raw):
        inputs=np.column_stack([x]+[a[i].x[:,x.shape[1]:] for a in extra])
        out.append(gat.rw.app.make_data(gat.rw.app.Features(c,inputs,e),'real',seed))
    return out,projection


def fit_underlying(task,fit,valid,hyper,seed,save=False):
    k,alpha,depth=hyper
    train,fit_keys=gat.rw.slots_for(task,fit,{})
    test,val_keys=gat.rw.slots_for(task,valid,{})
    y=gat.rw.targets(task,fit_keys)
    a,projection=features(train,k,alpha,seed)
    v,_=features(test,k,alpha,seed,projection)
    width=a[0].x.shape[1]
    models={}
    predictions={}
    for name in ('GATv2_FULL','MLP'):
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=gat.WholeNetwork(width,EncoderConfig(depth=depth),{task:1}) if name=='GATv2_FULL' else base.NodeMLP(width,task,1)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        for _ in range(15):
            gat.rw.app.check_resources(OUT)
            for ix,d in gat.rw.app.batches(a,rng.permutation(len(a)).tolist()):
                optimizer.zero_grad(set_to_none=True)
                loss=gat.rw.app.loss(task,model(d,task) if name=='GATv2_FULL' else model(d),[y[i] for i in ix],d.ptr)
                loss.backward()
                optimizer.step()
        out=[]
        model.eval()
        with torch.inference_mode():
            for _,d in gat.rw.app.batches(v,list(range(len(v)))):
                z=model(d,task) if name=='GATv2_FULL' else model(d)
                out.extend(z.tolist() if task=='fault' else [s.numpy() for s in z.split(d.ptr.diff().tolist())])
        predictions[name]=out
        if save:
            models[name]=model.state_dict()
    rf=fit_rf(task,train,y,seed)
    rf_name='RF_full' if task=='root' else 'RF_diagnostic'
    if task=='fault':
        x=gat.rw.pooled([gat.rw.app.Features(c,z,e) for c,z,e,*_ in test])
        predictions[rf_name]=base.rf_log_score(rf.predict_proba(x)[:,1])
    else:
        predictions[rf_name]=[base.rf_log_score(rf.predict_proba(gat.rw.TEMP['data'][c]['old_root'])[:,1]) for c in val_keys]
    result=fusion.as_rows(predictions,val_keys)
    if not save:
        return result,None
    return result,dict(models=models,projection=projection,rf=rf,feature_width=width,
                       epochs=15,seed=seed,K=k,alpha=alpha,L=depth,architecture='Prompt A FULL and MLP')


def frozen_sources(task,bundle,raw,keys,old_root=None):
    """Inference entry point. All caller inputs are cutoff-scoped features."""
    graphs,_=features(raw,bundle['K'],bundle['alpha'],bundle['seed'],bundle['projection'])
    predictions={}
    for name,state in bundle['models'].items():
        width=bundle['feature_width']
        model=(gat.WholeNetwork(width,EncoderConfig(depth=bundle['L']),{task:1})
               if name=='GATv2_FULL' else base.NodeMLP(width,task,1))
        model.load_state_dict(state)
        model.eval()
        out=[]
        with torch.inference_mode():
            for _,d in gat.rw.app.batches(graphs,list(range(len(graphs)))):
                z=model(d,task) if name=='GATv2_FULL' else model(d)
                out.extend(z.tolist() if task=='fault' else [s.numpy() for s in z.split(d.ptr.diff().tolist())])
        predictions[name]=out
    rf=bundle['rf']
    if task=='fault':
        x=gat.rw.pooled([gat.rw.app.Features(c,z,e) for c,z,e,*_ in raw])
        predictions['RF_diagnostic']=base.rf_log_score(rf.predict_proba(x)[:,1])
    else:
        predictions['RF_full']=[base.rf_log_score(rf.predict_proba(x)[:,1]) for x in old_root]
    return fusion.as_rows(predictions,keys)


def frozen_logits(task,config,rows,keys):
    names=list(config['weights'])
    weights=np.asarray(list(config['weights'].values()))
    raw=[np.column_stack([np.atleast_1d(rows[k][n]) for n in names]) for k in keys]
    if task=='fault':
        return [float(((x[0]-config['center'])/config['scale'])@weights) for x in raw]
    return [fusion.zscore(x,0)@weights for x in raw]


def role_calibration():
    with (RULE/'PREDICTIONS.csv').open(encoding='utf-8-sig',newline='') as f:
        raw=[r for r in csv.DictReader(f) if (r['cohort'],r['model'])==('RCAEval dev','v2-rule')]
    assert len(raw)==89
    names=lambda r:(r['system'],r['service'])
    allowed=lambda r:r['tier']!='T4' and r['review']=='False' and r['label']!='unknown'
    def tier_fit(rows):
        by=defaultdict(list)
        for r in rows:
            by[r['tier']].append(r['label']==r['truth'])
        return {t:(sum(x)+1)/(len(x)+2) for t,x in by.items()}
    results=[]
    pooled={}
    for system in sorted({r['system'] for r in raw}):
        a=[r for r in raw if r['system']!=system]; b=[r for r in raw if r['system']==system]
        table=tier_fit(a)
        cvt=lambda rows:{names(r):(table.get(r['tier'],.5),r['label']==r['truth']) for r in rows}
        aa,bb=cvt(a),cvt(b)
        l=threshold(aa[names(r)] for r in a if allowed(r))
        good={names(r) for r in b if allowed(r)}
        results.append(dict(task='role',axis='system',outer=system,seed=None,T=None,
                            threshold=l,fit=coverage(aa,l,{names(r) for r in a if allowed(r)}),
                            val=coverage(bb,l,good),n_val=len(b),
                            ECE_before=None,ECE_after=ece(*zip(*bb.values())),n_ece=len(b),ece_values=bb))
        pooled.update({k:v for k,v in bb.items() if k in good})
    return results,dict(resolver='v2-rule',tier_probability=tier_fit(raw),threshold=threshold(pooled.values()),
                        exclude=['T4','review','unknown'],temperature=None)


def refit(task,records,ids):
    gat.rw.app.check_resources(OUT)
    eligible=sorted((r for r in records if r['task']==task and r['seed']==SEED),
                    key=lambda r:(r['axis']!='system',r['outer']))
    logits={}
    for r in eligible:
        for k,v in zip(r['fit_keys'],r['fit_logits'],strict=True):
            logits.setdefault(fusion.key(k),v)
    keys,y=base.report.truth(task,'rcaeval',ids)
    if not set(logits)<=set(keys) or not logits:
        raise ValueError(f'Unexpected refit calibration OOF keys for {task}')
    available=[i for i,k in enumerate(keys) if k in logits]
    ck,cy=[keys[i] for i in available],[y[i] for i in available]
    fitted=[logits[k] for k in ck]
    t=temperature(task,fitted,cy)
    cases,*_=units(task,ck,fitted,cy,t)
    limit=threshold(cases.values())
    config=dict(task=task,method=CHOICE[task],temperature=t,threshold=limit,dev_cases=len(ids),
                calibration_oof_cases=len({case(k) for k in ck}),calibration_cases=len(cases),
                calibration_missing_cases=len(set(ids)-{case(k) for k in ck}),
                calibration_accuracy=coverage(cases,limit)['accuracy'])
    if task=='impact':
        config.update(offset=cutoff_max_z(impact_score(keys),y), eligibility='0 <= max_z < 3',horizons=3)
        return config
    def mode(values):
        counts=Counter(values)
        return min(counts,key=lambda k:(-counts[k],k))
    docs=[base.report.payload(p) for p in sorted(base.OUT.glob(f'BASE-rcaeval-{task}-*-1305.json'))]
    hyper=tuple(mode(d[k] for d in docs) for k in ('k','alpha','depth'))
    oof={}
    for a,b in gat.cuts(task,'rcaeval',ids):
        z,_=fit_underlying(task,a,b,hyper,SEED)
        if set(z)&set(oof):
            raise ValueError('Duplicate production OOF')
        oof.update(z)
    x,_,names=fusion.p1_data(task,'rcaeval',oof,oof,keys,keys,'real')
    weight=fusion.p1_fit(task,x,y)
    sample=ids[:3]
    before,checkpoint=fit_underlying(task,ids,sample,hyper,SEED,save=True)
    if task=='fault':
        raw=np.asarray([[float(oof[k][n]) for n in names] for k in keys])
        config.update(center=raw.mean(0).tolist(),scale=np.where(raw.std(0)>1e-8,raw.std(0),1.).tolist())
    config.update(K=hyper[0],alpha=hyper[1],L=hyper[2],seed=SEED,
                  weights=dict(zip(names,weight.tolist(),strict=True)),fit_cases=ids)
    path=OUT/f'GNN-{task}.joblib'
    with path.open('xb') as f:
        joblib.dump(dict(checkpoint=checkpoint,config=config),f,compress=3)
    restored=joblib.load(path)
    raw,sample_keys=gat.rw.slots_for(task,sample,{})
    static=[gat.rw.TEMP['data'][c]['old_root'] for c in sample] if task=='root' else None
    after=frozen_sources(task,restored['checkpoint'],raw,sample_keys,static)
    assert all(np.array_equal(before[k][n],after[k][n]) for k in sample_keys for n in names)
    assert all(np.array_equal(a,b) for a,b in zip(frozen_logits(task,config,before,sample_keys),
                                                  frozen_logits(task,restored['config'],after,sample_keys),strict=True))
    config.update(checkpoint=path.name,reload_verified=True)
    return config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('calibrate','refit'))
    args=parser.parse_args()
    lock()
    selection=choose(base.report.payload(base.OUT/'PROMPT_A_RESULTS.json'),
                     base.report.payload(fusion.OUT/'PROMPT_B_RESULTS.json'))
    if not base.complete(OUT/'SELECTION_SCORES.json'):
        base.write(OUT/'SELECTION_SCORES.json',selection)
    data=gat.rw.temporal_data()
    if args.phase=='calibrate':
        paths=[p for t in ('fault','root','impact') for p in sorted(base.OUT.glob(f'BASE-rcaeval-{t}-*.json'))]
        assert len(paths)==126
        with ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(data,)) as pool:
            list(pool.map(evaluate,paths))
        return
    init(data)
    records=[base.report.payload(p) for p in sorted(OUT.glob('CAL-*.json'))]
    assert len(records)==126
    if not base.complete(OUT/'ROLE_CALIBRATION.json'):
        roles,resolver=role_calibration()
        base.write(OUT/'ROLE_CALIBRATION.json',dict(rows=[{k:v for k,v in r.items() if k!='ece_values'} for r in roles],resolver=resolver))
    ids=sorted(data['data'])
    assert len(ids)==735
    for task in ('impact','root','fault'):
        path=OUT/f'REFIT-{task}.json'
        if not base.complete(path):
            base.write(path,refit(task,records,ids))
        print('REFIT',task,flush=True)


if __name__=='__main__':
    main()
