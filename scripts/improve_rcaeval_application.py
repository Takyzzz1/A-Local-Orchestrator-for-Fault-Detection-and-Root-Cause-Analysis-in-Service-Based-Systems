"""Calibrate fixed GNN1 and evaluate rank-only fusion on the registered splits."""
import csv
import hashlib
import hmac
import json
import subprocess
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
import torch
from scipy.stats import rankdata

import gnn_app_models as app
import gnn_app_telemetry as telemetry
import logrca_gnn as runtime
import replay_rcaeval_blind_dev as blind
from evaluate_rcaeval_outer_v2 import fold_members
from name_v2_candidates import rule
from prepare_rcaeval_phase1 import canonical, opaque
from reproduce_rcaeval_rf_errors import relationship
from train_rcaeval_gnn_app_fault import view


OUT = telemetry.OUT / 'improve'
WEIGHTS = (.25, .50, .75)


def write(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def table(name, rows):
    with (OUT / name).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def locked(path):
    if blind.digest(path) != path.with_suffix('.sha256').read_text().split()[0]:
        raise ValueError(f'Checksum mismatch: {path}')
    with path.open(encoding='utf-8') as f:
        return [json.loads(x) for x in f]


def threshold(negatives, allowed):
    return runtime.negative_threshold(negatives, allowed)


def fusion(row, key, weight):
    scores = row['scores']
    rf = rankdata(-np.asarray(scores['RF_full']))
    gat = rankdata(-np.asarray(scores[key]))
    return -((1-weight)*rf + weight*gat)


def main():
    spec = OUT / 'PREREG.md'
    assert subprocess.check_output(['git', 'show', f'HEAD:{spec.as_posix()}']) == spec.read_bytes()
    torch.set_num_threads(1)
    fold_path = blind.PHASE / 'SPLITS.json'
    assert blind.digest(fold_path) == '1159047f167a695c9fe77b2a5bc4e97c2050f56dfe278ba1ae057070e610abe9'
    folds = blind.read(fold_path)['folds']
    data = telemetry.cache()
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    members, _ = fold_members(seal)
    key = blind.phase.pilot.common.verified(blind.SOURCE, seal, 'scorer-key').read_bytes()
    saved = blind.BASE / 'holdout-final'
    dev = defaultdict(list)
    cv = defaultdict(list)
    for filename, index in [('BLIND_DEV_PREDICTIONS.jsonl', dev), ('CV_PREDICTIONS_v2.jsonl', cv)]:
        for row in locked(saved / filename):
            index[row['axis'], row['outer']].append(row)
    v2 = saved / 'FROZEN_PIPELINE_v2.json'
    assert blind.digest(v2) == v2.with_suffix('.sha256').read_text().strip()
    frozen = blind.read(v2)['files']
    app.verify_manifest(telemetry.OUT / 'gnn1', 'CHECKPOINTS.sha256')
    detection = []
    calibrated = {}
    for f in folds:
        a, o = f['axis'], f['outer']
        label = f'{a}-{o}'
        for filename in ('gnn2-gatv2-real.pt', 'gnn2-gatv2-shuffled.pt', 'gnn2-rf-full.joblib'):
            ck = blind.PHASE / 'frozen-pipeline' / 'models' / label / filename
            assert blind.digest(ck) == frozen[ck.as_posix()]
        held = members[a, o]
        assert len(cv[a,o]) == len(held) and {r['case'] for r in cv[a,o]} == held
        assert len(dev[a,o]) == len(f['val']) and {r['case'] for r in dev[a,o]} == set(f['val'])
        path = telemetry.OUT / 'gnn1' / f'{label}.pt'
        model, meta = runtime.load(path, 'fault')
        val = path.with_suffix('.pred.json')
        hashes = blind.read(path.parent / 'PREDICTIONS_SHA256.json')
        assert blind.digest(val) == hashes[val.name]
        record, = [r for r in blind.read(val) if (r['kind'], r['seed'], r['condition']) == (meta['mode'], meta['seed'], 'real')]
        pairs = record['real']
        assert len(pairs) == 2*len(f['val']) and {(c,i) for (c,i),_ in pairs} == {(c,i) for c in f['val'] for i in (0,1)}
        negatives = [p for (c,i),p in pairs if i == hmac.digest(key,c.encode(),hashlib.sha256)[0]%2]
        thresholds = {str(v):threshold(negatives,v) for v in (5,1)}
        calibrated[label] = dict(checkpoint_sha256=blind.digest(path), thresholds=thresholds,
                                 calibration_n=len(negatives),
                                 calibration_far={k:mean(p>=t for p in negatives) for k,t in thresholds.items()})
        features, ids = view(data, sorted(held), 'fault')
        assert len(ids) == 2*len(held)
        for (c,i),p in zip(ids,app.predict(model,features),strict=True):
            detection.append(dict(axis=a,outer=o,case=c,slot=i,system=data[c]['system'],score=p))
    write(OUT/'GNN1_THRESHOLDS.json',calibrated)
    write(OUT/'GNN1_OUTER_PREDICTIONS.json',detection)
    (OUT/'GNN1_OUTER_PREDICTIONS.sha256').write_text(blind.digest(OUT/'GNN1_OUTER_PREDICTIONS.json')+'\n',encoding='ascii')
    report_detection(detection, calibrated, key)
    targets = {}
    for file in sorted(blind.BASE.glob('parquet-*/validation.json')):
        for row in blind.read(file)['cases']:
            c = opaque(key,row['case_id'])
            name = canonical(row['system'],row['root_service'])
            targets[c] = opaque(key,f'{c}:{name}')
    selection = {}
    for (a,o),rows in dev.items():
        settings = {}
        for method in ('GATv2_real','GATv2_shuffled'):
            values = [mean(blind.phase.ranks(fusion(r,method,w),r['ids'].index(targets[r['case']]))[0] for r in rows) for w in WEIGHTS]
            settings[method] = dict(weight=float(WEIGHTS[int(np.argmax(values))]),candidate_hit1=dict(zip(map(str,WEIGHTS),values,strict=True)))
        selection[f'{a}-{o}'] = settings
    write(OUT/'GNN2_WEIGHTS.json',selection)
    report_rank(cv, selection, targets, data, key, seal)


def report_detection(rows, calibration, key):
    groups = defaultdict(list)
    for r in rows:
        for system in ('all',r['system']):
            groups[r['axis'],r['outer'],system].append(r)
    out = []
    for (a,o,s),rs in sorted(groups.items()):
        y = np.asarray([r['slot'] != hmac.digest(key,r['case'].encode(),hashlib.sha256)[0]%2 for r in rs])
        for level,t in calibration[f'{a}-{o}']['thresholds'].items():
            p = np.asarray([r['score']>=t for r in rs])
            tp,fp = int(sum(p & y)),int(sum(p & ~y))
            out.append(dict(axis=a,outer=o,system=s,far_target=int(level)/100,threshold=t,positives=int(y.sum()),
                            negatives=int((~y).sum()),tp=tp,fp=fp,far=fp/(~y).sum(),recall=tp/y.sum(),
                            precision=tp/(tp+fp) if tp+fp else None))
    table('GNN1_METRICS.csv',out)


def report_rank(cv, selection, targets, data, key, seal):
    aliases = defaultdict(set)
    for filename,column in (('ALIASES.csv','canonical'),('ROLES.csv','service')):
        for r in blind.rows(blind.phase.pilot.common.verified(blind.SOURCE,seal,filename)):
            aliases[r['system']].add(r[column])
    for r in blind.rows(blind.BASE/'documented-edges.csv'):
        aliases[r['system']].update((r['src'],r['dst']))
    roles = {(r['system'],r['service']):(r['label'],r['tier'],r['metadata_available'])
             for r in blind.rows(blind.BASE/'name-rule-v2-dev'/'PREDICTIONS.csv')
             if r['model']=='v2-rule' and r['cohort']=='RCAEval dev'}
    grouped = defaultdict(list)
    gaps = []
    for (a,o),rows in sorted(cv.items()):
        w = selection[f'{a}-{o}']
        for r in rows:
            c = r['case']
            obs = data[c]
            s = obs['system']
            assert r['ids'] == obs['ids']
            target = r['ids'].index(targets[c])
            scores = dict(RF=np.asarray(r['scores']['RF_full']), GATv2=np.asarray(r['scores']['GATv2_real']),
                          hybrid=fusion(r,'GATv2_real',w['GATv2_real']['weight']),
                          hybrid_shuffled=fusion(r,'GATv2_shuffled',w['GATv2_shuffled']['weight']))
            for method,p in scores.items():
                value = blind.phase.ranks(p,target)
                for system in ('all',s):
                    grouped[a,o,system,method].append(value)
            order = np.argsort(-scores['GATv2'],kind='stable')
            pos = int(np.flatnonzero(order==target)[0])+1
            if pos not in (2,3):
                continue
            top = int(order[0])
            names = {opaque(key,f'{c}:{n}'):n for n in aliases[s]}

            def describe(i):
                name = names.get(r['ids'][i])
                if name and (s,name) not in roles:
                    v = rule(dict(name=name,image=[],port=[],env=[],depends_on=[],links=[]))
                    role = v['label'],v['tier'],False
                else:
                    role = roles.get((s,name),('unknown','unknown',False))
                onset = int(round(60*float(obs['root'][i,-3]))) if obs['root'][i,-2] else None
                z = float(obs['max_z'][i])
                return dict(name=name,z=z if z>=0 else None,onset_s=onset,role=role[0],tier=role[1],manifest=role[2])

            rel = relationship(obs['edges'],top,target)
            distance = runtime.neighborhood(obs['edges'],top,len(r['ids']))['nodes']
            hops = next((x['distance'] for x in distance if x['node']==target),None)
            gaps.append(dict(axis=a,outer=o,case=c,system=s,root_rank=pos,relation=rel,distance=hops,
                             top_tied=int(sum(scores['GATv2']==scores['GATv2'][top])>1),
                             root_tied=int(sum(scores['GATv2']==scores['GATv2'][target])>1),
                             **{f'{prefix}_{k}':v for prefix,i in [('top',top),('root',target)] for k,v in describe(i).items()}))
    rows = []
    for (a,o,s,m),v in sorted(grouped.items()):
        one,three,mrr = np.asarray(v).mean(axis=0)
        rows.append(dict(axis=a,outer=o,system=s,method=m,cases=len(v),hit1=one,hit3=three,mrr=mrr))
    table('GNN2_METRICS.csv',rows)
    table('GNN2_RANK_2_3.csv',gaps)
    write(OUT/'GNN2_GATE.json', rank_gate(rows))


def rank_gate(rows):
    lookup = {(r['axis'],r['outer'],r['method']):float(r['hit1']) for r in rows if r['system']=='all'}
    gate = {}
    for method in ('RF','hybrid_shuffled'):
        diff = [v-lookup[a,o,method] for (a,o,m),v in lookup.items() if m=='hybrid']
        wins = sum(d>1e-12 for d in diff)
        gate[method] = dict(wins=wins,folds=len(diff),mean=mean(diff),sd=stdev(diff),passed=bool(wins>7 and mean(diff)>stdev(diff)))
    return gate


if __name__ == '__main__':
    main()
