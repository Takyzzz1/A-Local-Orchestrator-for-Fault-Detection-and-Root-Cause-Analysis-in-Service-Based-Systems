"""P2 role normalization and controlled GNN3 simulation, with fixed dev folds."""
import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier

import gnn_app_models as app
import gnn0_rcaeval_ladder as ladder
import replay_rcaeval_blind_dev as blind
from train_rcaeval_gnn_app_roles import cat, SYSTEMS


OUT = blind.BASE/'gnn-app'/'improve3'
CONDITIONS = ('real','edge_free','shuffled')
EPOCHS = (20,35)


def verify():
    path = OUT/'PREREG.md'
    assert subprocess.check_output(['git','show',f'HEAD:{path.as_posix()}']) == path.read_bytes()
    torch.set_num_threads(1)


def write(name,data):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(data,f,indent=2,allow_nan=False)


def table(name,rows):
    with (OUT/name).open('x',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def catalog():
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    key = blind.phase.pilot.common.verified(blind.SOURCE,seal,'scorer-key').read_bytes()
    timing = list(blind.rows(blind.SOURCE/'TIMING_METADATA.csv'))
    aliases = {(r['system'],r['raw']):r['canonical']
               for r in blind.rows(blind.BASE/'gnn0-clean-dev'/'IDENTITY_AUDIT.csv')}
    result = {}
    for s in SYSTEMS:
        ids,x,edges,_ = ladder.features.build_features(blind.SOURCE,seal,blind.BASE,s,SYSTEMS,timing,
                                                     defaultdict(lambda:('unknown','unknown')),aliases,key)
        x = np.nan_to_num(x[:,ladder.STRICT],nan=0.)
        sig = x.std(axis=0)
        x = (x-x.mean(axis=0))/np.where(sig>1e-9,sig,1.)
        result[s] = ids,app.Features(f'role-{s}',x,edges)
    return result


def role():
    graphs = catalog()
    labels = cat(blind.BASE/'gnn0-clean-dev'/'CLEAN_IDENTITIES.csv')
    coarse = {r['L2']:r['L2_COARSE'] for r in blind.rows(blind.BASE/'gnn0-teacher-dev'/'L2_COARSE_MAP.csv')}
    classes = sorted(set(coarse.values()))
    parents = {coarse[b]:a for a,b in labels.values()}
    parent = np.asarray([parents[k] for k in classes])
    y = {s:np.asarray([classes.index(coarse[labels[s,n][1]]) for n in ids]) for s,(ids,_) in graphs.items()}

    def metrics(s,p):
        return [float(f1_score(t,q,labels=np.unique(t),average='macro',zero_division=0))
                for t,q in ((parent[y[s]],parent[p]),(y[s],p))]

    def infer(train,test,epoch,seed,cond):
        model = app.fit('role',[graphs[s][1] for s in train],[y[s] for s in train],cond,seed,epoch,classes=len(classes))
        return app.predict(model,[graphs[test][1]],cond,seed)[0].argmax(axis=1).tolist()

    rows = []
    for held in SYSTEMS:
        fit = [s for s in SYSTEMS if s!=held]
        choices = {e:float(np.mean([metrics(s,infer([t],s,e,seed,'real'))[0]
                                  for s,t in (fit,fit[::-1]) for seed in app.SEEDS])) for e in EPOCHS}
        epoch = max(EPOCHS,key=lambda e:(choices[e],-e))
        for seed in app.SEEDS:
            for condition in CONDITIONS:
                rows.append(dict(system=held,kind=condition,seed=seed,epochs=epoch,
                                 prediction=infer(fit,held,epoch,seed,condition)))
            for kind,clf in [('RF',blind.phase.model().set_params(random_state=seed)),
                             ('MLP',MLPClassifier(hidden_layer_sizes=(12,),max_iter=200,random_state=seed))]:
                clf.fit(np.concatenate([graphs[s][1].x for s in fit]),np.concatenate([y[s] for s in fit]))
                rows.append(dict(system=held,kind=kind,seed=seed,epochs=0,prediction=clf.predict(graphs[held][1].x).tolist()))
    write('A1_PREDICTIONS.json',rows)
    out = [dict(system=r['system'],kind=r['kind'],seed=r['seed'],epochs=r['epochs'],
                **dict(zip(('l1','l2'),metrics(r['system'],r['prediction']),strict=True))) for r in rows]
    table('A1_METRICS.csv',out)
    old = list(blind.rows(blind.BASE/'rw-baselines'/'GNN0.csv'))
    gates = []
    for s in SYSTEMS:
        random = [r for r in old if r['system']==s and r['L1_high']]
        if not random:
            raise ValueError(f'No locked random baseline for {s}')
        bound = max(float(r['L1_high']) for r in random)
        mean = {k:float(np.mean([r['l1'] for r in out if r['system']==s and r['kind']==k])) for k in (*CONDITIONS,'RF','MLP')}
        gates.append(dict(system=s,random_upper=bound,**mean,passed=mean['real']>bound and mean['real']>mean['shuffled']))
    write('A1_GATE.json',gates)
    print(gates,flush=True)


def simulation(redesign=False):
    graphs = catalog()
    role = {(r['system'],r['service']):r['label'] for r in blind.rows(blind.BASE/'name-rule-v2-dev'/'PREDICTIONS.csv')
            if r['cohort']=='RCAEval dev' and r['model']=='v2-rule'}
    plans = ((0,1),(1,2),(2,3),(0,3))
    cases = defaultdict(list)
    for s,(ids,g) in graphs.items():
        n = len(ids)
        incoming = np.bincount([v for u,v in g.edges],minlength=n)
        outgoing = np.bincount([u for u,v in g.edges],minlength=n)
        db = np.array([role.get((s,name))=='data' for name in ids])
        critical = np.zeros(n,dtype=bool)
        for u,v in g.edges:
            critical[v] |= role.get((s,ids[u])) in ('edge-api','security')
        static = np.column_stack((np.log1p(incoming),np.log1p(outgoing),db,critical))
        for i,name in enumerate(ids):
            for f,(easy,hard) in enumerate(plans):
                for replica in (1,2,3,4):
                    root = np.arange(n)==i
                    q = incoming[i]-outgoing[i]+2*int(db[i])+int(critical[i])
                    hard_case = bool(q>=0) != (replica<=2) if redesign else q+replica-2>=0
                    y = hard if hard_case else easy
                    x = np.column_stack((static,root,root*replica/4,np.tile(np.eye(4)[f],(n,1))))
                    feat = app.Features(f'sim-{s}-{i}-{f}-{replica}',x,g.edges)
                    cases[s].append(dict(sample=feat,y=y,family=f,role=role.get((s,name),'unknown'),
                                         root_index=i,replica=replica))

    def prior(fit, item, by_role=False):
        source = [r['y'] for r in fit if r['family']==item['family'] and (not by_role or r['role']==item['role'])]
        if not source and by_role:
            return prior(fit,item)
        count = Counter(source)
        return sorted(range(4),key=lambda k:(-count[k],k))

    fit_sets = {s:[r for t in SYSTEMS if t!=s for r in cases[t]] for s in SYSTEMS}
    n = sum(map(len,cases.values()))
    errors = sum(prior(fit_sets[s],r)[0]!=r['y'] for s in SYSTEMS for r in cases[s])
    suffix = '_V2' if redesign else ''
    write(f'E_SIMULATION_GATE{suffix}.json',dict(cases=n,errors=errors,error_rate=errors/n,passed=errors/n>=.30))
    table(f'E_SIMULATION_CASES{suffix}.csv',[dict(data_origin='dữ liệu mô phỏng',system=s,case=r['sample'].case,root_index=r['root_index'],family=r['family'],
                                      role=r['role'],replica=r['replica'],best_action=r['y']) for s in SYSTEMS for r in cases[s]])
    if errors/n<.30:
        print('Simulation prior gate failed',errors,n,flush=True)
        return

    def graph_predict(fit,test,epoch,seed,cond):
        torch.manual_seed(seed)
        model = app.AppModel('fault',fit[0]['sample'].x.shape[1],4)
        opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        rng = np.random.default_rng(seed)
        graphs = [app.make_data(x['sample'],cond,seed) for x in fit]
        for _ in range(epoch):
            blind.phase.pilot.check_resources(blind.BASE)
            model.train()
            for ix,d in app.batches(graphs,rng.permutation(len(fit)).tolist()):
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(d),torch.tensor([fit[i]['y'] for i in ix]))
                loss.backward()
                opt.step()
        model.eval()
        test_graphs = [app.make_data(x['sample'],cond,seed) for x in test]
        with torch.inference_mode():
            logits = torch.cat([model(d) for _,d in app.batches(test_graphs,list(range(len(test))))])
        return np.argsort(-logits.numpy(),axis=1,kind='stable')

    def matrix(rows):
        return np.asarray([np.r_[r['sample'].x[r['root_index']],r['sample'].x.mean(axis=0),r['sample'].x.max(axis=0)] for r in rows])

    def scores(order,test):
        position = [list(p).index(r['y'])+1 for p,r in zip(order,test,strict=True)]
        return float(np.mean(np.asarray(position)==1)),float(np.mean(1/np.asarray(position)))

    out, journal = [], []
    for held in SYSTEMS:
        a,b = [s for s in SYSTEMS if s!=held]
        fit,test = fit_sets[held],cases[held]
        epochs = {e:np.mean([scores(graph_predict(cases[x],cases[y],e,seed,'real'),cases[y])[0]
                             for x,y in ((a,b),(b,a)) for seed in app.SEEDS]) for e in EPOCHS}
        epoch = max(EPOCHS,key=lambda e:(epochs[e],-e))
        fits = {
            'family_prior':[(0,[prior(fit,r) for r in test])],
            'family_role_prior':[(0,[prior(fit,r,True) for r in test])],
        }
        for seed in app.SEEDS:
            for k in CONDITIONS:
                fits.setdefault(k,[]).append((seed,graph_predict(fit,test,epoch,seed,k)))
            for k,clf in [('RF',blind.phase.model().set_params(random_state=seed)),
                          ('MLP',MLPClassifier(hidden_layer_sizes=(12,),max_iter=200,random_state=seed))]:
                clf.fit(matrix(fit),[r['y'] for r in fit])
                scores_ = np.zeros((len(test),4))
                scores_[:,clf.classes_] = clf.predict_proba(matrix(test))
                fits.setdefault(k,[]).append((seed,np.argsort(-scores_,axis=1,kind='stable')))
        for k,rs in fits.items():
            for seed,p in rs:
                journal.append(dict(system=held,method=k,seed=seed,predictions=np.asarray(p).tolist()))
                hit,mrr = scores(p,test)
                out.append(dict(data_origin='dữ liệu mô phỏng',system=held,method=k,seed=seed,epochs=epoch,cases=len(test),hit1=hit,mrr=mrr))
        print('simulation',held,epoch,flush=True)
    write('E_SIMULATION_PREDICTIONS.json',journal)
    table('E_SIMULATION_METRICS.csv',out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('A','E','E2'))
    args = parser.parse_args()
    verify()
    if args.stage=='E2':
        path=OUT/'PREREG_E_REDESIGN.md'
        assert subprocess.check_output(['git','show',f'HEAD:{path.as_posix()}']) == path.read_bytes()
    if args.stage=='A':
        role()
    else:
        simulation(redesign=args.stage=='E2')
