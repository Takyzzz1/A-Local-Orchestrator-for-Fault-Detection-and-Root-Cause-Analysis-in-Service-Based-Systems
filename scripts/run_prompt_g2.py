"""Preregistered fold-local T4a classifiers."""
import csv
import hashlib
import re
from collections import Counter, defaultdict
from functools import lru_cache
from time import process_time

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MaxAbsScaler

from audit_prompt_g2 import OUT, group, inputs, metric_data, replay
from run_prompt_g import CHANNELS, FAMILIES, TRUTH, read

SEVERITY = re.compile(r'\b(error|exception|fatal|panic|critical)\b', re.I)
CONTROL = re.compile(r'chaos.?mesh|fault.inject|stress-ng|tc qdisc|pumba', re.I)
TOKEN = re.compile(r'\b[0-9a-f]{8,}\b|\d+', re.I)


def check():
    p=OUT/'PREREG_PROMPT_G2.md'
    assert hashlib.sha256(p.read_bytes()).hexdigest() == p.with_suffix('.sha256').read_text().strip()
    for digest,name in re.findall(r'`([0-9a-f]{64})`  `([^`]+)`',p.read_text(encoding='utf8')):
        with open(name,'rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==digest, name


def log_features(obs, case, nodes, key):
    path=obs.metrics.with_name('logs.parquet')
    if not path.exists():
        return {}
    start=int(obs.injection*1e9)
    end=int((obs.injection+60)*1e9)
    f=pq.read_table(path,columns=['timestamp','container_name','message'],
                    filters=[('timestamp','>=',start),('timestamp','<',end)],partitioning=None,use_threads=False).to_pydict()
    by_service={}
    result=defaultdict(Counter)
    counts=Counter()
    for service,message in zip(f['container_name'],f['message']):
        if not service:
            continue
        if service not in by_service:
            name=replay.canonical(obs.system,service)
            by_service[service]=replay.opaque(key,f'{case}:{name}')
        node=by_service[service]
        if node not in nodes:
            continue
        counts[node]+=1
        if isinstance(message,bytes):
            message=message.decode("utf8",errors="replace")
        if message and SEVERITY.search(message) and not CONTROL.search(message):
            result[node][TOKEN.sub('#',message).strip()[:200]]+=1
    return {node:{'log_error_count':sum(result[node].values()),'log_distinct_templates':len(result[node]),
                  'log_present':1} for node in counts}


def configs():
    from run_prompt_g import OUT as OLD
    locked={(d['axis'],d['outer']):d for d in read(OLD.parents[1]/'runs/rcaeval-v2/gnn12-phaseA/SPLITS.json')['folds']}
    for p in sorted((OLD.parent/'logrca-product-freeze-20261209').glob('CAL-rcaeval-root-*.json')):
        stem=p.name.removeprefix('CAL-')
        cal=read(p)
        base=read(OLD.parent/'logrca-base-dense-20261209'/f'BASE-{stem}')
        fusion=read(OLD.parent/'logrca-fusion-dense-20261209'/f'FUSION-{stem}')
        fit,val=base['fit'],base['keys']
        split=locked[cal['axis'],cal['outer']]
        assert set(fit)==set(split['fit']) and set(val)==set(split['val'])
        assert cal['fit_keys']==fit and fusion['keys']==val
        roots={}
        for case,logits in zip(fit+val,cal['fit_logits']+fusion['logits']['P1/real'],strict=True):
            score=np.asarray(logits)
            root=int(np.argmax(score))
            prob=float(softmax(score/cal['T'])[root])
            roots[case]=(base['node_ids'][case][root],prob>=cal['threshold'] and np.count_nonzero(score==score[root])==1)
        yield cal,fit,val,roots


def predict(X,y,other,method,seed):
    vec=DictVectorizer()
    x=vec.fit_transform(X)
    z=vec.transform(other)
    scaler=MaxAbsScaler()
    x=scaler.fit_transform(x)
    z=scaler.transform(z)
    model=(LogisticRegression(C=1,max_iter=600,random_state=seed) if method=='LR' else
           RandomForestClassifier(n_estimators=100,max_depth=8,min_samples_leaf=3,n_jobs=1,random_state=seed))
    if len(np.unique(y))<2:
        classes=np.unique(y)
        prob=np.ones((len(other),1))
    else:
        model.fit(x,y)
        classes=model.classes_
        prob=model.predict_proba(z)
    padded=np.full((len(other),len(FAMILIES)),1e-8)
    padded[:,classes]=np.maximum(prob,1e-8)
    return np.log(padded)


def main(audit=False):
    check()
    start=process_time()
    records, labels, obs,key=inputs()
    jobs=list(configs())
    used=defaultdict(set)
    for _,fit,val,roots in jobs:
        for case in fit+val:
            used[case].update((roots[case][0],labels[case]['oracle']))
    features={}
    evidence={}
    for i,(case,nodes) in enumerate(sorted(used.items()),1):
        data=records[case]
        metrics,_=metric_data(obs[case],case,nodes,key)
        logs=log_features(obs[case],case,nodes,key)
        for node in nodes:
            perf=metrics.get(node,{})
            f=dict(logs.get(node,{}))
            f['bias']=1.
            for name,(values,_) in perf.items():
                for tag,value in zip(('max','mean','slope','onset'),values[:4]):
                    if value is not None:
                        f[f'{name}/{tag}']=float(np.sign(value)*np.log1p(abs(value)))
                f[f'{name}/onset_seen']=float(values[3] is not None)
            ix=data['ids'].index(node)
            for direct,pairs in [('up',[(v,u) for u,v in data['edges']]),('down',data['edges'])]:
                neighbors=[b for a,b in pairs if a==ix]
                for j,channel in enumerate(CHANNELS):
                    if neighbors:
                        vals=data['frames'][neighbors,:,j]
                        m=np.max(np.where(np.isfinite(vals),vals,-np.inf),axis=1)
                        m=m[np.isfinite(m)]
                        if len(m):
                            f[f'{direct}/{channel}']=float(np.log1p(m.mean()))
            features[case,node]=f
            evidence[case,node]=[dict(metric=name,z=values[0],onset=values[3],service=service,group=group(name))
                                 for name,(values,service) in sorted(perf.items(),key=lambda p:-p[1][0][0])[:3]]
        if i%100==0:
            print(f'features {i}/{len(used)}',flush=True)
    rows=[]
    audit_rows=[]
    for cal,fit,val,root_map in jobs:
        seed=cal['seed']
        y=np.array([FAMILIES.index(TRUTH[labels[k]['family']]) for k in fit])
        groups=[f'{labels[k]["system"]}/{labels[k]["family"]}' for k in fit]
        inner=list(GroupKFold(n_splits=min(3,len(set(groups)))).split(fit,y,groups))
        for mode in ('oracle','P1'):
            xs=[features[k,labels[k]['oracle'] if mode=='oracle' else root_map[k][0]] for k in fit+val]
            root_ok=np.array([mode=='oracle' or root_map[k][1] for k in fit+val])
            for method in ('LR','RF'):
                oof=np.zeros((len(fit),len(FAMILIES)))
                for a,b in inner:
                    oof[b]=predict([xs[i] for i in a],y[a],[xs[i] for i in b],method,seed)
                def nll(t):
                    z=oof/t
                    return np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y])
                temperature=float(minimize_scalar(nll,bounds=(.5,3.),method='bounded').x)
                prob=softmax(oof/temperature,axis=1)
                conf=prob.max(axis=1)
                hit=np.argmax(prob,axis=1)==y
                threshold=np.inf
                for t in np.unique(conf[root_ok[:len(fit)]]):
                    selected=root_ok[:len(fit)] & (conf>=t)
                    if selected.any() and hit[selected].mean()>=.70:
                        threshold=t
                        break
                if audit and mode=="P1":
                    audit_rows.append(dict(axis=cal["axis"],fold=cal["outer"],seed=seed,method=method,
                                           n_fit=len(fit),inner_accuracy=float(hit.mean()),gamma=threshold,
                                           fit_t2_coverage=float(root_ok[:len(fit)].mean())))
                out=softmax(predict(xs[:len(fit)],y,xs[len(fit):],method,seed)/temperature,axis=1)
                for k,p,ok in zip(val,out,root_ok[len(fit):],strict=True):
                    conf=float(p.max())
                    guess=FAMILIES[int(p.argmax())]
                    rows.append(dict(axis=cal['axis'],fold=cal['outer'],seed=seed,mode=mode,method=method,
                                     case=k,family=TRUTH[labels[k]['family']],guess=guess,
                                     predicted=guess if conf>=threshold and ok else 'unknown',
                                     confidence=conf,temperature=temperature,threshold=threshold))
        print(f"{cal['axis']}/{cal['outer']}/{seed}",flush=True)
    if audit:
        with (OUT/'T4A_ML.csv').open(newline='',encoding='utf8') as f:
            reference=list(csv.DictReader(f))
        assert len(reference)==len(rows)
        for old,new in zip(reference,rows,strict=True):
            for field,value in new.items():
                if isinstance(value,float):
                    assert np.isclose(float(old[field]),value,rtol=1e-9,atol=1e-10), (field,old[field],value)
                else:
                    assert old[field]==str(value), (field,old[field],value)
        with (OUT/'G3_INNER_THRESHOLDS.csv').open('x',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=list(audit_rows[0]))
            writer.writeheader()
            writer.writerows(audit_rows)
        return
    with (OUT/'T4A_ML.csv').open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (OUT/'CASE_EVIDENCE.json').open('x',encoding='utf8') as f:
        import json
        json.dump({f'{c}:{n}':e for (c,n),e in evidence.items()},f,ensure_ascii=False)
    print(f'{len(rows)} rows; {process_time()-start:.2f} CPU seconds')


if __name__=='__main__':
    import sys
    main(audit="--audit" in sys.argv)



