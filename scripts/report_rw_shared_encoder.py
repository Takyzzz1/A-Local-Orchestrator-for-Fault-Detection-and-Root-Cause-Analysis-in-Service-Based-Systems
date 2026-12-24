"""Compare registered P0 deep GATv2 folds with their paired development baselines."""
import argparse
from collections import defaultdict
import json

import numpy as np

import report_rw_features as gates
import run_rw_shared_encoder as run


def payload(path):
    if run.digest(path)!=path.with_suffix('.sha256').read_text().strip():
        raise ValueError(f'Output checksum mismatch: {path}')
    return json.loads(path.read_bytes())


def same_scope(doc,fit,val):
    if doc['fit']!=fit or doc['val']!=val:
        raise ValueError('P0 prediction scope differs from development split')
    observed=doc['keys']
    ids=list(dict.fromkeys(v[0] for v in observed)) if doc['task']=='fault' else observed
    if ids!=val:
        raise ValueError('P0 validation key order differs')


def truth(task,dataset,ids):
    if task=='role':
        return ids,[run.ROLE['labels'][c] for c in ids]
    if dataset=='rcaeval':
        keys=[(c,s) for c in ids for s in (0,1)] if task=='fault' else ids
        return keys,run.rw.targets(task,keys)
    _,y,_=run.corpus.task_rows([run.CORPUS[c] for c in ids],task)
    keys=[(c,s) for c in ids for s in (0,1)] if task=='fault' else ids
    return keys,y


def fixed_baselines(doc,base,fit,val):
    task,dataset,seed=doc['task'],doc['dataset'],doc['seed']
    keys,y=truth(task,dataset,val)
    raw=base.get('scores') if task=='role' else base['rows']
    select=[r for r in raw if r['seed']==seed and r.get('system','all')=='all']
    value=lambda r: r['l1'] if task=='role' else r['primary']
    s1={(r['model'],r['mode'],r['condition']):value(r) for r in select}
    values={'P0_cũ':s1['GATv2','base','real'],
            'RF+PPR':s1['RF','ppr','real'],'RF+PPR_bỏ_cạnh':s1['RF','ppr','edge_free']}
    if task=='role':
        classes=np.concatenate([run.ROLE['labels'][c] for c in fit])
        common=np.bincount(classes,minlength=len(run.ROLE['classes'])).argmax()
        pri=[np.eye(len(run.ROLE['classes']))[np.full(len(t),common)] for t in y]
        values.update(RF_STRICT=base['rf_strict'],prior=run.metrics(task,dataset,keys,pri,y)['primary'])
    elif task=='fault':
        values['prior']=.5
        if dataset=='corpus':
            values['probe']=base['probe_auc']
    else:
        v_max=[np.asarray(x) for x in doc['max_z']]
        v_ppr=[np.asarray(x) for x in doc['ppr']]
        if task=='impact':
            h=3 if dataset=='rcaeval' else 1
            v_max=[np.repeat(x[:,None],h,axis=1) for x in v_max]
            v_ppr=[np.repeat(x[:,None],h,axis=1) for x in v_ppr]
            pri=[np.zeros_like(x) for x in v_max]
            values['prior']=run.metrics(task,dataset,keys,pri,y)['primary']
        elif dataset=='rcaeval':
            values['RF_full']=run.metrics(task,dataset,keys,[np.asarray(s) for s in doc['auxiliary']['RF_full']],y)['primary']
            values['prior']=float(np.mean([1/len(v) for v in v_max]))
        else:
            _,yy=truth(task,dataset,fit)
            pr=np.bincount(yy,minlength=3)
            pri=[np.r_[pr,np.zeros(len(v)-3)] for v in v_max]
            values['prior_có_điều_kiện']=run.metrics(task,dataset,keys,pri,y)['primary']
        values.update(max_z=run.metrics(task,dataset,keys,v_max,y)['primary'],
                      PPR=run.metrics(task,dataset,keys,v_ppr,y)['primary'])
    return values


def benchmark():
    for dataset in ('rcaeval','corpus'):
        data=run.rw.temporal_data() if dataset=='rcaeval' else {'targets':{}}
        rr=run.role_inputs() if dataset=='rcaeval' else {}
        cr=list(run.corpus.inputs()) if dataset=='corpus' else []
        run.datasets_init(data,cr,rr)
        for task in ('root','impact','fault','role'):
            if task=='role' and dataset=='corpus':
                continue
            expected=[]
            if task=='role':
                expected=[('system',s,[x for x in sorted(rr['rows']) if x!=s],[s],
                           f'GNN0-{s}-RESULTS.json') for s in sorted(rr['rows'])]
            elif dataset=='rcaeval':
                for f in run.rw.blind.read(run.rw.blind.PHASE/'SPLITS.json')['folds']:
                    a,o=f['axis'],f['outer']
                    expected.append((a,o,f['fit'],f['val'],f'{task}-{a}-{o}-RESULTS.json'))
            else:
                for f in sorted({r['family'] for r in cr}):
                    expected.append(('family',f,[r['incident_id'] for r in cr if r['family']!=f],
                                     [r['incident_id'] for r in cr if r['family']==f],
                                     f'corpus-b-{f}-{task}-RESULTS.json'))
            for axis,outer,fit,val,b in expected:
                prefix=f'STEP2-{dataset}-{task}-{axis}-{outer}'
                paths=[run.OUT/f'{prefix}-{s}.json' for s in run.rw.app.SEEDS]
                if not all(p.is_file() for p in paths):
                    yield dict(dataset=dataset,task=task,axis=axis,outer=outer,status='INCOMPLETE')
                    continue
                base=run.rw.blind.read(run.OUT/b)
                for path in paths:
                    doc=payload(path)
                    same_scope(doc,fit,val)
                    alternatives={**doc['scores'],'P0-FULL':doc['scores'][f"full:{doc['depth']}"]}
                    baseline=fixed_baselines(doc,base,fit,val)
                    scored={k:{'primary':v} for k,v in baseline.items()}
                    unique=[f'{c}/{n}' for c in val for n in doc['node_ids'][c]] if task=='role' else val
                    yield dict(dataset=dataset,task=task,axis=axis,outer=outer,seed=doc['seed'],
                               depth=doc['depth'],samples=unique,values={**scored,**alternatives},
                               baseline=list(baseline), status='OK')


def summarize(table):
    scopes=defaultdict(list)
    for r in table:
        scopes[r['dataset'],r['task'],r['axis']].append(r)
    answer={}
    for scope,rows in sorted(scopes.items()):
        scope_id='/'.join(scope)
        missing=[r['outer'] for r in rows if r['status']!='OK']
        if missing:
            answer[scope_id]=dict(status='INCOMPLETE',missing=missing)
            continue
        foldset={r['outer'] for r in rows}
        bins=defaultdict(dict)
        for r in rows:
            for name,v in r['values'].items():
                if v['primary'] is not None:
                    bins[name,r['seed']][r['outer']]=v['primary']
        complete=[m for m in rows[0]['baseline'] if all(set(bins[m,s])==foldset for s in run.rw.app.SEEDS)]
        if not complete:
            answer[scope_id]=dict(status='BLOCKED',reason='No aligned primary references')
            continue
        scalar=lambda name:float(np.mean([v for s in run.rw.app.SEEDS for v in bins[name,s].values()]))
        ref=max(complete,key=lambda n:(scalar(n),n))
        reference={f:float(np.mean([bins[ref,s][f] for s in run.rw.app.SEEDS])) for f in foldset}
        result=gates.comparison({s:bins['P0-FULL',s] for s in run.rw.app.SEEDS},
                {(c,s):bins[n,s] for c,n in [('shuffled','shuffled'),('edge_free','isolated')]
                 for s in run.rw.app.SEEDS},reference,foldset)
        if scope[:2]==('rcaeval','fault'):
            result.update(status='BLOCKED',reason='Registered comparable probe rule unavailable for RCAEval')
        answer[scope_id]=dict(**result,strongest=ref,n=len({c for r in rows for c in r['samples']}),
                             means={n:scalar(n) for n,_ in sorted(bins) if all(bins[n,s] for s in run.rw.app.SEEDS)})
    return answer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    run.lock()
    table=list(benchmark())
    result=summarize(table)
    if args.partial:
        print(json.dumps(result, indent=2))
        return
    if any(r['status']!='OK' for r in table):
        raise SystemExit('Incomplete development folds. Use --partial to inspect.')
    run.emit('STEP2','RESULTS',dict(folds=table,gates=result))


if __name__=='__main__':
    main()
