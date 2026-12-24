"""P0 whole-network development benchmark with nested, group-held logits."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import torch

import evaluate_rcaeval_rw_features as rw
import evaluate_corpus_b_rw_features as corpus
from gatv2_shared_encoder import EncoderConfig, WholeNetwork


OUT = rw.OUT
DEPTHS = (2, 3, 4, 6)
ABLATIONS = ('no_jk', 'no_virtual', 'no_rwpe', 'no_ppr', 'undirected',
             'edge_free', 'shuffled', 'no_walk', 'no_all_rw', 'isolated')
CONTROLS = ('full', 'edge_free', 'shuffled', 'isolated')
EPOCHS = 15
CORPUS = {}
ROLE = {}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def lock():
    rw.lock()
    manifest = OUT / 'STEP2_INPUTS.sha256'
    for path in (manifest, OUT/'PREREG_STEP2.md'):
        if subprocess.check_output(['git', 'show', f'HEAD:{path.as_posix()}']) != path.read_bytes():
            raise ValueError(f'Uncommitted registration: {path}')
    for line in manifest.read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        if digest(path) != sha:
            raise ValueError(f'SHA-256 mismatch: {path}')


def scope_key(task, dataset, case):
    if task == 'role':
        return case
    if dataset == 'corpus':
        return CORPUS[case]['family']
    return rw.TEMP['scope'][case]


def groups(task, dataset, ids):
    return [str(scope_key(task, dataset, c)) for c in ids]


def cuts(task, dataset, ids, selection=False):
    if task == 'role':
        if len(ids) < 2:
            return []
        return [([ids[0]], [ids[1]]), ([ids[1]], [ids[0]])]
    group_ids = groups(task, dataset, ids)
    if len(set(group_ids)) < 2:
        return []
    splitter = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=1305) if selection else GroupKFold(2)
    return [([ids[i] for i in left], [ids[i] for i in right])
            for left, right in splitter.split(ids, groups=group_ids)]


def old_rf(train, test, seed):
    rows = rw.TEMP['data']
    feats = lambda ids: [rw.app.Features(c, rows[c]['old_root'], rows[c]['edges']) for c in ids]
    return rw.rf_scores('root', feats(train), feats(test), rw.targets('root', train), seed)


def hints(dataset, fit, val, seed):
    if set(fit) & set(val):
        raise ValueError('In-sample upstream root hints')
    def predictions(a, b):
        if dataset == 'rcaeval':
            return old_rf(a, b, seed)
        x, y, _ = corpus.task_rows([CORPUS[c] for c in a], 'root')
        v, _, _ = corpus.task_rows([CORPUS[c] for c in b], 'root')
        to_features = lambda rows: [rw.app.Features(c, feat, e) for c, feat, e, _, _ in rows]
        return [z[:3] for z in corpus.rf('root', to_features(x), to_features(v), y, seed)]

    out = {}
    for a, b in cuts('root', dataset, fit):
        out.update(zip(b, (int(np.argmax(s)) for s in predictions(a, b)), strict=True))
    # With one remaining Corpus B family, choose a deterministic telemetry-only
    # anchor rather than letting that family's label enter its own training input.
    if not out:
        for c in fit:
            z = rw.TEMP['data'][c]['max_z'] if dataset == 'rcaeval' else list(corpus.windows(CORPUS[c]))[1][3][:3]
            out[c] = int(np.argmax(z))
    if val:
        out.update(zip(val, (int(np.argmax(s)) for s in predictions(fit, val)), strict=True))
    return out


def rows(task, dataset, fit, val, seed):
    anchor = hints(dataset, fit, val, seed) if task == 'impact' else {}
    out = []
    for ids in (fit, val):
        if task == 'role':
            out.append(([ROLE['rows'][c] for c in ids], ids, [ROLE['labels'][c] for c in ids]))
        elif dataset == 'rcaeval':
            x, keys = rw.slots_for(task, ids, anchor)
            out.append((x, keys, rw.targets(task, keys)))
        else:
            x, y, _ = corpus.task_rows([CORPUS[c] for c in ids], task)
            keys = [(c, s) for c in ids for s in (0, 1)] if task == 'fault' else ids
            if task == 'impact':
                x = [(key, feat, e, z, anchor[c]) for (key, feat, e, z, _), c in zip(x, ids, strict=True)]
            out.append((x, keys, y))
    return out


def metrics(task, dataset, keys, logits, truth):
    if task == 'role':
        from sklearn.metrics import f1_score
        y = np.concatenate(truth)
        pred = np.concatenate([x.argmax(axis=1) for x in logits])
        l1 = ROLE['parent']
        return dict(primary=float(f1_score(l1[y], l1[pred], labels=np.unique(l1[y]), average='macro')),
                    l2=float(f1_score(y, pred, labels=np.unique(y), average='macro')))
    if dataset == 'rcaeval':
        return rw.scores(task, keys, logits)
    result = dict(primary=corpus.evaluate(task, truth, logits))
    if task == 'root':
        r = [rw.blind.phase.ranks(s[:3], y) for s, y in zip(logits, truth, strict=True)]
        _, hit3, mrr = np.mean(r, axis=0)
        result.update(hit3=float(hit3), mrr=float(mrr))
    return result


def condition_rows(rows, variant, seed):
    condition = {'isolated': 'edge_free', 'edge_free': 'edge_free', 'shuffled': 'shuffled'}.get(variant, 'real')
    for c, x, e, z, anchor in rows:
        e = rw.app.make_data(rw.app.Features(c, x, e), condition, seed).edge_index.T.tolist()
        if variant == 'undirected':
            e = sorted({p for u,v in e for p in ((u,v),(v,u))})
        yield c,x,e,z,anchor


def features(x, v, variant, k, alpha, seed):
    x, v = (list(condition_rows(part, variant, seed)) for part in (x, v))
    blocks = []
    if variant not in ('no_rwpe', 'no_all_rw'):
        blocks.append('rwpe')
    if variant not in ('no_ppr', 'no_all_rw'):
        blocks.append('ppr')
    if variant not in ('no_walk', 'no_all_rw'):
        blocks.append('token')
    left, right = [], []
    for mode in blocks:
        a, p = rw.build(x, mode, k, alpha, seed, 'real', fit=True)
        b, _ = rw.build(v, mode, k, alpha, seed, 'real', projection=p)
        left.append(a)
        right.append(b)

    def pack(raw, extra):
        result = []
        for i, (c,x,e,*_) in enumerate(raw):
            values = np.column_stack([x]+[block[i].x[:,x.shape[1]:] for block in extra])
            result.append(rw.app.make_data(rw.app.Features(c,values,e), 'real', seed))
        return result

    return pack(x,left), pack(v,right)


def training(task, dataset, task_rows, depth, variant, k, alpha, seed, prepared=None):
    (train, _, truth), (val, _, _) = task_rows
    x, v = prepared if prepared is not None else features(train, val, variant, k, alpha, seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    conf = EncoderConfig(depth=depth, jk=variant!='no_jk', virtual=variant not in ('no_virtual','isolated'),
                         directed=variant!='undirected')
    output = len(ROLE['classes']) if task=='role' else 3 if task=='impact' and dataset=='rcaeval' else 1
    model = WholeNetwork(x[0].x.shape[1], conf, {task:output})
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    for _ in range(EPOCHS):
        rw.app.check_resources(OUT)
        for ix, graph in rw.app.batches(x, rng.permutation(len(x)).tolist()):
            opt.zero_grad(set_to_none=True)
            logits = model(graph, task)
            by = [truth[i] for i in ix]
            if dataset=='corpus' and task=='root':
                positive = torch.stack([a[:3] for a in logits.split(graph.ptr.diff().tolist())])
                loss = torch.nn.functional.cross_entropy(positive, torch.tensor(by))
            else:
                loss = rw.app.loss(task, logits, by, graph.ptr)
            if loss is not None:
                loss.backward()
                opt.step()
    out = []
    with torch.inference_mode():
        model.eval()
        for _, graph in rw.app.batches(v, list(range(len(v)))):
            logits = model(graph, task)
            out.extend(logits.tolist() if task=='fault' else
                       [a.numpy() for a in logits.split(graph.ptr.diff().tolist())])
    return out


def fold_hyper(task, dataset, fit, artifact=None):
    if artifact is not None:
        return artifact['k'], artifact['alpha']
    if task=='role':
        # A single P2 training system offers no leave-system-out selection.
        return 2, .15
    if dataset=='rcaeval':
        train, _ = rows(task, dataset, fit, [], 1305)
        return rw.tune_temporal(task, {'fit':fit}, train[0], train[1])
    inner = cuts(task,dataset,fit,True)
    if not inner:
        return 2, .15
    a,b = inner[0]
    train,val = rows(task,dataset,a,b,1305)

    def evaluate(mode,k,alpha):
        x,v = corpus.features(train[0],val[0],mode,k,alpha,1305,'real')
        score = corpus.evaluate(task,val[2],corpus.rf(task,x,v,train[2],1305))
        return -1 if score is None else score

    return (max(rw.RADIUS,key=lambda k:(evaluate('radius',k,.55),-k)),
            max(rw.walk.ALPHAS,key=lambda alpha:(evaluate('ppr',3,alpha),-alpha)))


def choose_depth(task, dataset, fit):
    splits = cuts(task,dataset,fit,True)
    if not splits:
        return min(DEPTHS)
    tally = defaultdict(list)
    for a,b in splits:
        k,alpha = fold_hyper(task,dataset,a)
        data = rows(task,dataset,a,b,1305)
        valid = data[1]
        prep = features(data[0][0],valid[0],'full',k,alpha,1305)
        for l in DEPTHS:
            output = training(task,dataset,data,l,'full',k,alpha,1305,prep)
            value = metrics(task,dataset,valid[1],output,valid[2])['primary']
            tally[l].append(-1. if value is None else value)
    return max(DEPTHS,key=lambda l:(np.mean(tally[l]),-l))


def freeze_value(value):
    return [a.tolist() if isinstance(a,np.ndarray) else a for a in value]


def emit(prefix, name, doc):
    target = OUT / f'{prefix}-{name}.json'
    rw.write(target.name, doc)
    with target.with_suffix('.sha256').open('x',encoding='ascii') as f:
        f.write(digest(target)+'\n')


def node_ids(task,dataset,ids):
    if task=='role':
        return {c:ROLE['ids'][c] for c in ids}
    if dataset=='rcaeval':
        return {c:rw.TEMP['data'][c]['ids'] for c in ids}
    result={}
    for c in ids:
        r=CORPUS[c]
        targets=r['candidates']+r['downstream']
        endpoints={e[k] for e in r['dependency_edges'] for k in ('source','target')}
        result[c]=targets+sorted(endpoints-set(targets))
    return result


def datasets_init(temporal, corpus_rows, role):
    global CORPUS, ROLE
    rw.init(temporal)
    CORPUS = {x['incident_id']:x for x in corpus_rows}
    ROLE = role


def run_fold(task, dataset, axis, outer, fit, val, stage1):
    rw.app.check_resources(OUT)
    prefix=f'STEP2-{dataset}-{task}-{axis}-{outer}'
    if (OUT/f'{prefix}-DONE.json').is_file():
        return prefix
    hyper=fold_hyper(task,dataset,fit,stage1)
    l=choose_depth(task,dataset,fit)
    inner=[]
    for a,b in cuts(task,dataset,fit):
        inner.append((a,b,fold_hyper(task,dataset,a),choose_depth(task,dataset,a)))
    for seed in rw.app.SEEDS:
        name=f'{seed}'
        target=OUT/f'{prefix}-{name}.json'
        if target.is_file():
            if digest(target)!=target.with_suffix('.sha256').read_text().strip():
                raise ValueError(f'Invalid checkpoint for {target}')
            continue
        dataset_rows=rows(task,dataset,fit,val,seed)
        vx,keys,y=dataset_rows[1]
        predictions, scores = {}, {}
        full_features=features(dataset_rows[0][0],vx,'full',*hyper,seed)
        no_edge_features=features(dataset_rows[0][0],vx,'edge_free',*hyper,seed)
        for variant, depth in [('full',i) for i in DEPTHS]+[(a,l) for a in ABLATIONS]:
            if variant in ('full','no_jk','no_virtual'):
                prepared=full_features
            elif variant in ('edge_free','isolated'):
                prepared=no_edge_features
            else:
                prepared=None
            logits=training(task,dataset,dataset_rows,depth,variant,*hyper,seed,prepared)
            key=f'{variant}:{depth}' if variant=='full' else variant
            predictions[key]=freeze_value(logits)
            scores[key]=metrics(task,dataset,keys,logits,y)
        oof=[]
        for a,b,h,d in inner:
            sub=rows(task,dataset,a,b,seed)
            x,k,_=sub[1]
            no_edges=features(sub[0][0],x,'edge_free',*h,seed)
            logits={v:freeze_value(training(task,dataset,sub,d,v,*h,seed,
                                no_edges if v in ('edge_free','isolated') else None)) for v in CONTROLS}
            if task=='root' and dataset=='rcaeval':
                logits['RF_full']=freeze_value(old_rf(a,b,seed))
            oof.append(dict(train=a,predict=b,keys=k,depth=d,k=h[0],alpha=h[1],logits=logits,
                            max_z=[z.tolist() for _,_,_,z,_ in x],ppr=pure_ppr(x,h[1])))
        assert len({c for block in oof for c in block['predict']})==len(fit)
        auxiliary={}
        if task=='root' and dataset=='rcaeval':
            auxiliary['RF_full']=freeze_value(old_rf(fit,val,seed))
        emit(prefix,name,dict(task=task,dataset=dataset,axis=axis,outer=outer,seed=seed,fit=fit,val=val,
                              keys=keys,depth=l,k=hyper[0],alpha=hyper[1],scores=scores,logits=predictions,
                              oof=oof,max_z=[z.tolist() for _,_,_,z,_ in vx],ppr=pure_ppr(vx,hyper[1]),
                              train_fold_input=stage1 or {}, node_ids=node_ids(task,dataset,fit+val),
                              auxiliary=auxiliary,
                              target_mapping=ROLE['classes'] if task=='role' else task,
                              snapshot='early' if task in ('root','impact') else task))
        print(prefix,seed,flush=True)
    emit(prefix,'DONE',dict(fit=fit,val=val,depth=l,k=hyper[0],alpha=hyper[1]))
    return prefix


def pure_ppr(rows,alpha):
    result=[]
    for _,x,e,z,root in rows:
        a=rw.candidate_ppr(len(x),tuple(map(tuple,e)),alpha)
        result.append((a[root] if root>=0 else a@np.log1p(np.maximum(z,0))).tolist())
    return result


def role_inputs():
    graphs=rw.blind.read(rw.blind.BASE/'depth-audit/P2_GRAPHS.json')
    src=rw.blind.SOURCE
    seal=rw.ladder.old.manifest(src)
    key=rw.ladder.old.verified(src,seal,'scorer-key').read_bytes()
    cases=list(rw.blind.rows(src/'TIMING_METADATA.csv'))
    base=rw.blind.BASE
    labels={(r['system'],r['canonical']):(r['L1'],r['L2']) for r in rw.blind.rows(base/'gnn0-clean-dev/CLEAN_IDENTITIES.csv')}
    coarse={r['L2']:r['L2_COARSE'] for r in rw.blind.rows(base/'gnn0-teacher-dev/L2_COARSE_MAP.csv')}
    classes=sorted(set(coarse.values()))
    parent={coarse[b]:a for a,b in labels.values()}
    decisions={(r['system'],r['raw']):r['canonical'] for r in rw.blind.rows(base/'gnn0-clean-dev/IDENTITY_AUDIT.csv')}
    data, truth = {}, {}
    for s in graphs:
        ids,x,e,_=rw.ladder.features.build_features(src,seal,base,s,list(graphs),cases,
                         defaultdict(lambda:('unknown','unknown')),decisions,key)
        if ids!=graphs[s]['ids'] or sorted(map(tuple,e))!=sorted(map(tuple,graphs[s]['edges'])):
            raise ValueError('GNN0 clean catalog mismatch')
        x=np.nan_to_num(x[:,rw.ladder.STRICT],nan=0.)
        a=x[:,:7]
        d=np.abs(a-np.median(a,axis=0))
        z=np.max(d/np.maximum(np.median(d,axis=0)*1.4826,.01),axis=1)
        data[s]=(s,x,e,z,-1)
        truth[s]=np.asarray([classes.index(coarse[labels[s,n][1]]) for n in ids])
    return dict(rows=data,labels=truth,parent=np.asarray([parent[c] for c in classes]),classes=classes,
                ids={s:g['ids'] for s,g in graphs.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=('root','impact','fault','role'))
    parser.add_argument('--corpus',choices=('rcaeval','corpus'),required=True)
    parser.add_argument('--fold',action='append')
    args=parser.parse_args()
    lock()
    disk,ram=rw.app.check_resources(OUT)
    d=args.corpus
    t=args.task
    corpus_rows = list(corpus.inputs()) if d=='corpus' else []
    role = role_inputs() if t=='role' and d=='rcaeval' else {}
    temporal = rw.temporal_data() if t!='role' and d=='rcaeval' else {'targets':{}}
    work = []
    if d=='rcaeval' and t!='role':
        for f in rw.blind.read(rw.blind.PHASE/'SPLITS.json')['folds']:
            a,o=f['axis'],f['outer']
            meta=rw.blind.read(OUT/f'{t}-{a}-{o}-RESULTS.json')
            work.append((t,d,a,o,f['fit'],f['val'],{k:meta[k] for k in ('k','alpha')}))
    elif role:
        for s in sorted(role['rows']):
            meta=rw.blind.read(OUT/f'GNN0-{s}-RESULTS.json')
            work.append((t,d,'system',s,[x for x in sorted(role['rows']) if x!=s],[s],{k:meta[k] for k in ('k','alpha')}))
    elif t!='role':
        for f in sorted({r['family'] for r in corpus_rows}):
            a=[r['incident_id'] for r in corpus_rows if r['family']!=f]
            b=[r['incident_id'] for r in corpus_rows if r['family']==f]
            meta=rw.blind.read(OUT/f'corpus-b-{f}-{t}-RESULTS.json')
            work.append((t,d,'family',f,a,b,{k:meta[k] for k in ('k','alpha')}))
    if args.fold:
        known={f'{a}:{o}' for _,_,a,o,*_ in work}
        if not set(args.fold)<=known:
            parser.error('Unknown development fold')
        work=[r for r in work if f'{r[2]}:{r[3]}' in args.fold]
    if not work:
        raise SystemExit('BLOCKED: no registered label mapping for this task and corpus')
    workers=min(5,len(work),max(1,int((ram/2**30-3.5)/.65)))
    print(t,d,len(work),workers,flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=datasets_init,
                             initargs=(temporal,corpus_rows,role)) as pool:
        futures=[pool.submit(run_fold,*todo) for todo in work]
        for f in futures:
            print(f.result(),flush=True)


if __name__=='__main__':
    main()
