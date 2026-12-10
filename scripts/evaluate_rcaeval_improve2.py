"""Evaluate target-system negative-only calibration and fixed top-three reranking."""
import csv
import hashlib
import hmac
import json
import subprocess
from collections import defaultdict

import numpy as np

import improve_rcaeval_application as previous
import replay_rcaeval_blind_dev as blind
from evaluate_rcaeval_outer_v2 import fold_members
from prepare_rcaeval_phase1 import canonical, opaque


OUT = previous.telemetry.OUT / 'improve2'


def save(name, rows):
    with (OUT/name).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def top3_order(scores, maximum):
    order = np.argsort(-np.asarray(scores), kind='stable')
    top = order[:3]
    return order, top[np.argsort(-np.asarray(maximum)[top], kind='stable')]


def main():
    spec = OUT/'PREREG.md'
    assert subprocess.check_output(['git','show',f'HEAD:{spec.as_posix()}']) == spec.read_bytes()
    split = blind.PHASE/'SPLITS.json'
    assert blind.digest(split) == '1159047f167a695c9fe77b2a5bc4e97c2050f56dfe278ba1ae057070e610abe9'
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    members,_ = fold_members(seal)
    key = blind.phase.pilot.common.verified(blind.SOURCE,seal,'scorer-key').read_bytes()
    cv = previous.locked(blind.BASE/'holdout-final'/'CV_PREDICTIONS_v2.jsonl')
    assert {(r['axis'],r['outer'],r['case']) for r in cv} == {(a,o,c) for (a,o),ids in members.items() for c in ids}
    assert len(cv)==sum(map(len,members.values()))
    v2 = blind.BASE/'holdout-final'/'FROZEN_PIPELINE_v2.json'
    assert blind.digest(v2)==v2.with_suffix('.sha256').read_text().strip()
    frozen = blind.read(v2)['files']
    for a,o in members:
        path = blind.PHASE/'frozen-pipeline'/'models'/f'{a}-{o}'/'gnn2-gatv2-real.pt'
        assert blind.digest(path)==frozen[path.as_posix()]
    path = previous.OUT/'GNN1_OUTER_PREDICTIONS.json'
    raw = path.read_bytes()
    digest = path.with_suffix('.sha256').read_text().strip()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raw = raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError('GNN1 outer prediction checksum mismatch')
    rows = json.loads(raw)
    assert len(rows)==2*len(cv)
    assert {(r['axis'],r['outer'],r['case'],r['slot']) for r in rows}=={(a,o,c,i) for (a,o),ids in members.items() for c in ids for i in (0,1)}
    old = blind.read(previous.OUT/'GNN1_THRESHOLDS.json')
    for name,r in old.items():
        assert blind.digest(previous.telemetry.OUT/'gnn1'/f'{name}.pt')==r['checkpoint_sha256']
    systems = calibrate(rows,old,key)
    rank(cv,systems,key)


def calibrate(rows, old, key):
    grouped = defaultdict(lambda:defaultdict(dict))
    systems = {}
    for r in rows:
        c,s = r['case'],r['system']
        systems[c] = s
        grouped[r['axis'],r['outer'],s][c][r['slot']] = r['score']
    rng = np.random.default_rng(1305)
    assignment, thresholds, metrics = [],[],[]

    def negative(case):
        return hmac.digest(key,case.encode(),hashlib.sha256)[0]%2

    for (a,o,s),values in sorted(grouped.items()):
        ids = np.asarray(sorted(values))
        ids = ids[rng.permutation(len(ids))]
        n = int(np.ceil(.30*len(ids)))
        fit,test = ids[:n],ids[n:]
        assert fit.size and test.size
        assignment.extend(dict(axis=a,outer=o,system=s,case=c,partition=part)
                          for part,selected in [('calibration',fit),('score',test)] for c in selected)
        normal = [values[c][negative(c)] for c in fit]
        for level in (5,1):
            t = previous.threshold(normal,level)
            thresholds.append(dict(axis=a,outer=o,system=s,target=level,threshold=t,
                                   calibration_n=n,calibration_fp=int(sum(p>=t for p in normal))))
    save('GNN1_PARTITIONS.csv',assignment)
    save('GNN1_TARGET_THRESHOLDS.csv',thresholds)
    scoring = defaultdict(list)
    for r in assignment:
        if r['partition']=='score':
            scoring[r['axis'],r['outer'],r['system']].append(r['case'])
    for r in thresholds:
        a,o,s,level = (r[k] for k in ('axis','outer','system','target'))
        values = grouped[a,o,s]
        test = scoring[a,o,s]
        for method,t in [('target_system',r['threshold']),('old_internal',old[f'{a}-{o}']['thresholds'][str(level)])]:
            tp = sum(values[c][1-negative(c)]>=t for c in test)
            fp = sum(values[c][negative(c)]>=t for c in test)
            n = len(test)
            metrics.append(dict(axis=a,outer=o,system=s,target=level,method=method,threshold=t,
                                negatives=n,positives=n,fp=fp,tp=tp,far=fp/n,recall=tp/n,
                                precision=tp/(tp+fp) if tp+fp else None))
    save('GNN1_METRICS.csv',metrics)
    return systems


def rank(cv,systems,key):
    predictions = []
    for r in cv:
        v = r['scores']
        order,top = top3_order(v['GATv2_real'],v['max_robust_z_uncapped'])
        c = r['case']
        predictions.append(dict(axis=r['axis'],outer=r['outer'],system=systems[c],case=c,
                                original=r['ids'][int(order[0])],reranked=r['ids'][int(top[0])]))
    save('GNN2_TOP3_PREDICTIONS.csv',predictions)
    targets = {}
    for path in sorted(blind.BASE.glob('parquet-*/validation.json')):
        for r in blind.read(path)['cases']:
            cid = opaque(key,r['case_id'])
            targets[cid] = opaque(key,f"{cid}:{canonical(r['system'],r['root_service'])}")
    counts = defaultdict(lambda:np.zeros(5,dtype=int))
    for r in predictions:
        a,o,s,c = (r[k] for k in ('axis','outer','system','case'))
        b,z = (r[k]==targets[c] for k in ('original','reranked'))
        for axis,outer,system in ((a,o,s),(a,o,'all'),(a,'all',s),(a,'all','all')):
            counts[axis,outer,system] += (1,b,z,not b and z,b and not z)
    rows = []
    for (a,o,s),v in sorted(counts.items()):
        n,b,z,fix,broken = map(int,v)
        rows.append(dict(axis=a,outer=o,system=s,cases=n,hit1_old=b/n,hit1_new=z/n,fixed=fix,broken=broken))
    save('GNN2_TOP3_METRICS.csv',rows)
    wins = sum(r['fixed']>r['broken'] for r in rows if r['outer']!='all' and r['system']=='all')
    previous.write(OUT/'GNN2_TOP3_GATE.json',dict(wins=wins,folds=14,passed=wins>7))


if __name__=='__main__':
    main()
