"""Development-only P1 and aligned P3 fusion from checksum-verified OOF logits."""
import argparse
from collections import defaultdict
import json
import subprocess

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
import torch
from torch import nn

import report_rw_shared_encoder as report
import run_rw_shared_encoder as run
from gatv2_shared_encoder import EncoderConfig, SharedEncoder


def verify_oof(doc):
    fit,val = list(doc['fit']),list(doc['val'])
    groups = lambda ids: set(run.groups(doc['task'],doc['dataset'],ids))
    if len(set(fit))!=len(fit) or len(set(val))!=len(val) or set(fit)&set(val):
        raise ValueError('Invalid fit and val case membership')
    if groups(fit)&groups(val):
        raise ValueError('Repeated group shared across fit and val')
    expected=set(fit)
    received=set()
    for block in doc['oof']:
        a,b=set(block['train']),set(block['predict'])
        if a&b or a|b!=expected or received&b or groups(a)&groups(b):
            raise ValueError('Logits are not group-held OOF')
        observed=list(dict.fromkeys(k[0] for k in block['keys'])) if doc['task']=='fault' else block['keys']
        if observed!=block['predict'] or any(len(v)!=len(block['keys']) for v in block['logits'].values()):
            raise ValueError('OOF key or value length mismatch')
        if not set(run.CONTROLS) <= set(block['logits']):
            raise ValueError('OOF variants missing')
        received.update(b)
    if received!=expected:
        raise ValueError('Incomplete OOF coverage')
    report.same_scope(doc,fit,val)


def scaled(a):
    a=np.asarray(a,dtype=float)
    if a.ndim==1:
        a=a[:,None]
    sd=a.std(axis=0)
    return np.divide(a-a.mean(axis=0),sd,out=np.zeros_like(a),where=sd>1e-12)


def prob_logit(p):
    a=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6)
    return np.log(a)-np.log1p(-a)


def collect(doc, variant, use_fit):
    if not use_fit:
        k=doc['depth']
        variant=f'full:{k}' if variant=='full' else variant
        return {c:dict(net=np.asarray(n),z=np.asarray(z),ppr=np.asarray(p),
                       rf=doc['auxiliary'].get('RF_full',[None]*len(doc['val']))[i])
                for i,(c,n,z,p) in enumerate(zip(doc['keys'],doc['logits'][variant],
                    doc['max_z'],doc['ppr'],strict=True))}
    out={}
    for b in doc['oof']:
        for i,(c,n,z,p) in enumerate(zip(b['keys'],b['logits'][variant],b['max_z'],b['ppr'],strict=True)):
            if c in out:
                raise ValueError(f'Duplicate OOF row: {c}')
            out[c]=dict(net=np.asarray(n),z=np.asarray(z),ppr=np.asarray(p),
                        rf=b['logits'].get('RF_full',[None]*len(b['keys']))[i])
    return out


def p1_matrix(task,dataset,row):
    net,z,ppr=(row[k] for k in ('net','z','ppr'))
    if task=='root':
        # Corpus B's three registered candidates are the complete listwise denominator.
        length=3 if dataset=='corpus' else len(net)
        columns=[net]
        if row['rf'] is not None:
            columns.append(prob_logit(row['rf']))
        return scaled(np.column_stack([*columns,z,ppr])[:length])
    net=scaled(net)
    z,ppr=scaled(z),scaled(ppr)
    return np.stack((net,np.broadcast_to(z,net.shape),np.broadcast_to(ppr,net.shape)),axis=-1)


def p1_objective(x,y,task):
    if task=='root':
        n,m,d=len(x),max(map(len,x)),x[0].shape[-1]
        design=np.zeros((n,m,d))
        known=np.zeros((n,m),dtype=bool)
        for i,row in enumerate(x):
            design[i,:len(row)]=row
            known[i,:len(row)]=True
        target=np.asarray(y,dtype=int)
        actual=design[np.arange(n),target]

        def objective(w):
            z=np.where(known,design@w,-np.inf)
            denom=logsumexp(z,axis=1)
            change=np.einsum('ij,ijk->ik',np.exp(z-denom[:,None]),design)-actual
            return float(np.mean(denom-z[np.arange(n),target])+.005*(w@w)),change.mean(axis=0)+.01*w
    else:
        parts=[(matrix[label>=0],label[label>=0]) for matrix,label in zip(x,y,strict=True) if (label>=0).any()]
        if not parts:
            raise ValueError('P1 no eligible labeled cases')
        design=np.concatenate([a for a,_ in parts])
        target=np.concatenate([b for _,b in parts])
        weight=np.concatenate([np.full(len(b),1/(len(parts)*len(b))) for _,b in parts])

        def objective(w):
            z=design@w
            loss=weight@(np.logaddexp(0,z)-target*z)
            grad=((expit(z)-target)*weight)@design
            return float(loss+.005*(w@w)),grad+.01*w
    return objective


def fit_weights(x,y,task):
    width=x[0].shape[-1]
    opt=minimize(p1_objective(x,y,task),np.ones(width)/width,method='L-BFGS-B',jac=True,
                 bounds=[(0,None)]*width,options={'maxiter':100,'ftol':1e-9})
    if not opt.success or not np.all(np.isfinite(opt.x)):
        raise ValueError(f'P1 optimizer did not converge: {opt.message}')
    return opt.x


def fit_ci(x,y,task,dataset,cases,seed,replicates=200):
    rng=np.random.default_rng(seed)
    by=defaultdict(list)
    for i,c in enumerate(cases):
        by[run.scope_key(task,dataset,c)].append(i)
    groups=list(by.values())
    weights=[]
    for _ in range(replicates):
        sampled=[i for g in rng.integers(len(groups),size=len(groups)) for i in groups[g]]
        if task=='impact' and not any((y[i]>=0).any() for i in sampled):
            continue
        weights.append(fit_weights([x[i] for i in sampled],[y[i] for i in sampled],task)[0])
    return np.quantile(weights,[.025,.975]).tolist() if weights else None


def risk_cut(confidence, hit, target=.70):
    c=np.asarray(confidence,dtype=float)
    y=np.asarray(hit,dtype=float)
    if not len(c):
        return None
    order=np.argsort(-c, kind='stable')
    c,y=c[order],y[order]
    ends=np.flatnonzero(np.r_[c[1:]!=c[:-1],True])
    eligible=ends[np.cumsum(y)[ends]/(ends+1)>=target]
    return float(c[eligible[-1]]) if len(eligible) else None


def risk_report(confidence, hit, threshold):
    c=np.asarray(confidence)
    h=np.asarray(hit)
    accept=np.zeros(len(c),dtype=bool) if threshold is None else c>=threshold
    return dict(threshold=threshold,coverage=float(accept.mean()) if len(c) else None,
                accuracy=float(h[accept].mean()) if accept.any() else None,accepted=int(accept.sum()),n=len(c))


def risk_values(task,dataset,truth,logits):
    confidence,hit=[],[]
    if task=='fault':
        p=expit(logits)
        return np.maximum(p,1-p),(p>=.5)==np.asarray(truth)
    for y,s in zip(truth,logits,strict=True):
        s=np.asarray(s)
        if task=='root':
            if dataset=='corpus':
                s=s[:3]
            j=np.argmax(s)
            confidence.append(float(np.exp(s[j]-logsumexp(s))))
            hit.append(j==y)
        elif task=='role':
            p=np.exp(s-logsumexp(s,axis=1,keepdims=True))
            parent=run.ROLE['parent']
            names=np.unique(parent)
            marginal=np.column_stack([p[:,parent==n].sum(axis=1) for n in names])
            confidence.extend(marginal.max(axis=1))
            hit.extend(names[marginal.argmax(axis=1)]==parent[y])
        else:
            mask=y>=0
            p=expit(s[mask])
            confidence.extend(np.maximum(p,1-p))
            hit.extend((p>=.5)==y[mask])
    return confidence,hit


def risk(task,dataset,y,fit_logits,val_y,val_logits):
    fit_values=risk_values(task,dataset,y,fit_logits)
    val_values=risk_values(task,dataset,val_y,val_logits)
    threshold=risk_cut(*fit_values)
    return dict(fit=risk_report(*fit_values,threshold),val=risk_report(*val_values,threshold))


def solve_p1(doc,variant):
    task,dataset=doc['task'],doc['dataset']
    fit,val=doc['fit'],doc['val']
    x,v=(collect(doc,variant,s) for s in (True,False))
    a,b=([p1_matrix(task,dataset,source[c]) for c in ids] for source,ids in ((x,fit),(v,val)))
    y,z=(report.truth(task,dataset,ids)[1] for ids in (fit,val))
    w=fit_weights(a,y,task)
    fy,vy=([mat@w for mat in part] for part in (a,b))
    return dict(w=w.tolist(),w_gat_ci=fit_ci(a,y,task,dataset,fit,doc['seed']),
                scores=run.metrics(task,dataset,val,vy,z),fit_score=run.metrics(task,dataset,fit,fy,y)['primary'],
                risk=risk(task,dataset,y,fy,z,vy),
                logits=run.freeze_value(vy))


def aligned(root,impact):
    for k in ('dataset','axis','outer','seed','fit','val','node_ids','snapshot'):
        if root[k]!=impact[k]:
            raise ValueError(f'P3 row/time/catalog mismatch: {k}')
    if root['snapshot']!='early' or [r['train'] for r in root['oof']]!=[r['train'] for r in impact['oof']]:
        raise ValueError('P3 cutoff or OOF train membership mismatch')
    for a,b in zip(root['oof'],impact['oof'],strict=True):
        if a['keys']!=b['keys'] or a['predict']!=b['predict']:
            raise ValueError('P3 inner prediction scope mismatch')


class Meta(nn.Module):
    def __init__(self,width,horizons,kind):
        super().__init__()
        self.kind=kind
        self.encoder=(nn.Sequential(nn.Linear(width,16),nn.ELU()) if kind=='dense' else
                      SharedEncoder(width,EncoderConfig(depth=1,jk=False,virtual=False)))
        self.root=nn.Linear(16,1)
        self.impact=nn.Linear(16,horizons)

    def forward(self,d):
        h=self.encoder(d.x) if self.kind=='dense' else self.encoder(d)
        return self.root(h).squeeze(-1),self.impact(h)


def meta_data(doc,impact,variant,use_fit):
    dataset=doc['dataset']
    fetch=lambda c: (run.rw.TEMP['data'][c]['edges'] if dataset=='rcaeval'
                     else list(run.corpus.windows(run.CORPUS[c]))[1][2])
    rr,ii=collect(doc,variant,use_fit),collect(impact,variant,use_fit)
    ids=doc['fit' if use_fit else 'val']
    condition={'full':'real','edge_free':'edge_free','isolated':'edge_free','shuffled':'shuffled'}[variant]
    rows=[]
    for c in ids:
        r,i=rr[c],ii[c]
        columns=[r['net'],i['net']]
        if r['rf'] is not None:
            columns.append(prob_logit(r['rf']))
        edges=run.rw.app.make_data(run.rw.app.Features(c,np.zeros((len(r['net']),1)),fetch(c)),
                                  condition,doc['seed']).edge_index.T.tolist()
        encoding=run.rw.walk.rwpe(len(r['net']),tuple(map(tuple,edges)))
        graph=run.rw.app.Features(c,np.column_stack((*columns,encoding)),edges)
        rows.append(run.rw.app.make_data(graph,'real',doc['seed']))
    return rows


def fit_p3(root,impact,kind,variant):
    aligned(root,impact)
    a,b=(meta_data(root,impact,variant,s) for s in (True,False))
    dataset=root['dataset']
    yr,yi=(report.truth(task,dataset,root['fit'])[1] for task in ('root','impact'))
    seed=root['seed']
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    model=Meta(a[0].x.shape[1],yi[0].shape[1],kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    for _ in range(15):
        run.rw.app.check_resources(run.OUT)
        for ix,d in run.rw.app.batches(a,rng.permutation(len(a)).tolist()):
            opt.zero_grad(set_to_none=True)
            root_score,impact_score=model(d)
            targets=[yr[j] for j in ix]
            if dataset=='corpus':
                root_score=torch.stack([s[:3] for s in root_score.split(d.ptr.diff().tolist())])
                loss=nn.functional.cross_entropy(root_score,torch.tensor(targets))
            else:
                loss=run.rw.app.loss('root',root_score,targets,d.ptr)
            aux=run.rw.app.loss('impact',impact_score,[yi[j] for j in ix],d.ptr)
            (loss if aux is None else loss+aux).backward()
            opt.step()

    def predict(graphs):
        values=([],[])
        with torch.no_grad():
            model.eval()
            for _,d in run.rw.app.batches(graphs,list(range(len(graphs)))):
                for dest,src in zip(values,model(d),strict=True):
                    dest.extend([v.numpy() for v in src.split(d.ptr.diff().tolist())])
        return values

    result={}
    for task,fy,vy,y in zip(('root','impact'),predict(a),predict(b),(yr,yi),strict=True):
        ids,z=report.truth(task,dataset,root['val'])
        result[task]=dict(scores=run.metrics(task,dataset,ids,vy,z),
                          fit_score=run.metrics(task,dataset,root['fit'],fy,y)['primary'],
                          risk=risk(task,dataset,y,fy,z,vy),
                          logits=run.freeze_value(vy))
    return result


def baseline_risk(doc):
    task,dataset=doc['task'],doc['dataset']
    fit,val=doc['fit'],doc['val']
    x,v=(collect(doc,'full',s) for s in (True,False))
    y,z=(report.truth(task,dataset,ids)[1] for ids in (fit,val))
    available={'P0-FULL':'net','max_z':'z','PPR':'ppr'}
    if task=='root' and all(x[c]['rf'] is not None for c in fit):
        available['RF_full']='rf'
    result={}
    for name,source in available.items():
        a,b=([np.asarray(lookup[c][source]) for c in ids] for lookup,ids in ((x,fit),(v,val)))
        if task=='root' and name=='RF_full':
            a,b=([prob_logit(score) for score in part] for part in (a,b))
        if task=='impact' and name!='P0-FULL':
            h=3 if dataset=='rcaeval' else 1
            # These scores rank candidates. Standardize them before treating
            # signed values as binary decision scores for selective accuracy.
            a,b=([np.repeat(scaled(score),h,axis=1) for score in part] for part in (a,b))
        result[name]=dict(fit_score=run.metrics(task,dataset,fit,a,y)['primary'],
                          scores=run.metrics(task,dataset,val,b,z),risk=risk(task,dataset,y,a,z,b))
    return result


def lock():
    run.lock()
    for name in ('PREREG_STEP3.md','STEP3_INPUTS.sha256'):
        p=run.OUT/name
        if subprocess.check_output(['git','show',f'HEAD:{p.as_posix()}'])!=p.read_bytes():
            raise ValueError(f'P3 uncommitted preregistration: {name}')
    for row in (run.OUT/'STEP3_INPUTS.sha256').read_text().splitlines():
        sha,path=row.split(maxsplit=1)
        if run.digest(path)!=sha:
            raise ValueError(f'Fusion input hash mismatch: {path}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus',choices=('rcaeval','corpus'),required=True)
    args=parser.parse_args()
    lock()
    dataset=args.corpus
    data=run.rw.temporal_data() if dataset=='rcaeval' else {'targets':{}}
    cr=list(run.corpus.inputs()) if dataset=='corpus' else []
    role=run.role_inputs() if dataset=='rcaeval' else {}
    run.datasets_init(data,cr,role)
    paths=sorted(run.OUT.glob(f'STEP2-{dataset}-root-*-1305.json'))
    expected=14 if dataset=='rcaeval' else 5
    if len(paths)!=expected:
        raise ValueError('Incomplete Step 2 root scope')
    for main_path in paths:
        main_doc=report.payload(main_path)
        axis,outer=main_doc['axis'],main_doc['outer']
        run.rw.app.check_resources(run.OUT)
        for seed in run.rw.app.SEEDS:
            prefix=f'STEP3-{dataset}-{axis}-{outer}'
            target=run.OUT/f'{prefix}-{seed}.json'
            if target.is_file():
                report.payload(target)
                continue
            docs={}
            for task in ('root','impact','fault'):
                doc=report.payload(run.OUT/f'STEP2-{dataset}-{task}-{axis}-{outer}-{seed}.json')
                verify_oof(doc)
                docs[task]=doc
            results={'P2_4_head':dict(status='BLOCKED',reason='No verified four-head row/group/time join'),
                     'P3_4_head':dict(status='BLOCKED',reason='No verified four-head OOF and cutoff join')}
            for task in ('root','impact'):
                results[task]={v:solve_p1(docs[task],v) for v in run.CONTROLS}
            results['P3_aligned_root_impact']={f'{kind}/{variant}':fit_p3(docs['root'],docs['impact'],kind,variant)
                                               for kind in ('dense','gatv2') for variant in run.CONTROLS}
            results['risk_by_task']={}
            for task in ('root','impact'):
                candidates={**baseline_risk(docs[task]),'P1':results[task]['full'],
                            **{f'P3-{kind}':results['P3_aligned_root_impact'][f'{kind}/full'][task]
                               for kind in ('dense','gatv2')}}
                active={k:v for k,v in candidates.items() if v['fit_score'] is not None}
                winner=max(active,key=lambda k:(active[k]['fit_score'],k))
                kept={k:{field:v[field] for field in ('fit_score','scores','risk')} for k,v in candidates.items()}
                results['risk_by_task'][task]=dict(selected_on_fit=winner,by_method=kept)
            fault=docs['fault']
            fy={}
            for row in fault['oof']:
                fy.update({tuple(k):v for k,v in zip(row['keys'],row['logits']['full'],strict=True)})
            a,ta=report.truth('fault',dataset,fault['fit'])
            _,tb=report.truth('fault',dataset,fault['val'])
            results['GNN1_P0_risk']=risk('fault',dataset,ta,[fy[tuple(k)] for k in a],tb,
                                       fault['logits'][f"full:{fault['depth']}"])
            run.emit(prefix,str(seed),dict(dataset=dataset,axis=axis,outer=outer,seed=seed,
                                           fit=main_doc['fit'],val=main_doc['val'],results=results))
            print(prefix,seed,flush=True)
    if dataset=='rcaeval':
        for system in sorted(role['rows']):
            for seed in run.rw.app.SEEDS:
                doc=report.payload(run.OUT/f'STEP2-rcaeval-role-system-{system}-{seed}.json')
                verify_oof(doc)
                pred={c:np.asarray(v) for b in doc['oof'] for c,v in zip(b['keys'],b['logits']['full'],strict=True)}
                _,a=report.truth('role',dataset,doc['fit'])
                _,b=report.truth('role',dataset,doc['val'])
                values=risk('role',dataset,a,[pred[c] for c in doc['fit']],b,
                            doc['logits'][f"full:{doc['depth']}"])
                prefix=f'STEP3-rcaeval-role-system-{system}'
                if not (run.OUT/f'{prefix}-{seed}.json').exists():
                    run.emit(prefix,str(seed),values)


if __name__=='__main__':
    main()
