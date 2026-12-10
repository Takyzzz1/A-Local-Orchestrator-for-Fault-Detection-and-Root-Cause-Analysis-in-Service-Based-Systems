"""Score application checkpoints on the same outer slices as Round 3."""
import csv
import hashlib
import hmac
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import gnn_app_models as app
import gnn_app_telemetry as telemetry
import improve_rcaeval_application as previous
import logrca_gnn as runtime
import replay_rcaeval_blind_dev as blind
import train_rcaeval_gnnp_v2 as protocol
from run_rcaeval_round3_roles_sim import OUT, table, verify
from train_rcaeval_gnn_app_fault import view


def main():
    verify()
    for stage in ('gnn1','gnnp'):
        app.verify_manifest(telemetry.OUT/stage,'CHECKPOINTS.sha256')
    data=telemetry.cache()
    cv=defaultdict(list)
    for r in previous.locked(blind.BASE/'holdout-final'/'CV_PREDICTIONS_v2.jsonl'):
        cv[r['axis'],r['outer']].append(r)
    partition=defaultdict(list)
    for r in blind.rows(blind.BASE/'gnn-app'/'improve2'/'GNN1_PARTITIONS.csv'):
        if r['partition']=='score':
            partition[r['axis'],r['outer']].append(r['case'])
    paths=previous.OUT/'GNN1_OUTER_PREDICTIONS.json'
    raw=paths.read_bytes()
    digest=paths.with_suffix('.sha256').read_text().strip()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raw=raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
    assert hashlib.sha256(raw).hexdigest()==digest
    import json
    detection={(r['axis'],r['outer'],r['case'],r['slot']):r['score'] for r in json.loads(raw)}
    seal=blind.phase.pilot.common.manifest(blind.SOURCE)
    key=blind.phase.pilot.common.verified(blind.SOURCE,seal,'scorer-key').read_bytes()
    target_path=protocol.OUT/'A1_TARGETS.jsonl'
    assert blind.digest(target_path)=='976b54998b373e8a6e4307dbc58696205bf71a7189e3d9fca3b92c4a22f4f0ba'
    targets={}
    for r in protocol.read_records(target_path):
        case=r['case']
        d=data[case]
        ids={v:i for i,v in enumerate(d['ids'])}
        y=np.full((len(ids),3),-1,dtype=np.int8)
        n=(d['max_z']>=0)&(d['max_z']<3)
        for entry in r['targets']:
            i=ids[entry['node']]
            assert n[i]==entry['early_normal']
            y[i]=[-1 if z is None else z for z in entry['labels']]
        targets[case]=dict(target=y,normal=n)
    protocol.CASES=targets
    impact,detection_rows=[],[]
    for (a,o),records in sorted(cv.items()):
        model,_=runtime.load(telemetry.OUT/'gnnp'/f'{a}-{o}.pt','impact')
        cases=[r['case'] for r in records]
        features=[]
        for r in records:
            d=data[r['case']]
            assert d['ids']==r['ids']
            i=int(np.argmax(r['scores']['GATv2_real']))
            x=protocol.features(dict(ids=d['ids'],edges=d['edges'],x=d['root']),i)
            features.append(app.Features(r['case'],x,d['edges']))
        scores=app.predict(model,features)
        for system in ('all',*sorted({data[c]['system'] for c in cases})):
            keep=[i for i,c in enumerate(cases) if system=='all' or data[c]['system']==system]
            for h in range(3):
                for fresh in (False,True):
                    impact.append(dict(axis=a,outer=o,system=system,horizon=h+1,subset='new' if fresh else 'all',
                         **protocol.score([cases[i] for i in keep],[scores[i] for i in keep],h,fresh)))
        model,_=runtime.load(telemetry.OUT/'gnn1'/f'{a}-{o}.pt','fault')
        test=partition[a,o]
        xp,ids=view(data,test,'placebo')
        ps=app.predict(model,xp)
        for system in sorted({data[c]['system'] for c in test}):
            subset=[c for c in test if data[c]['system']==system]
            placebo=[(i,q) for (c,i),q in zip(ids,ps,strict=True) if data[c]['system']==system]
            y,p=zip(*[(i!=hmac.digest(key,c.encode(),hashlib.sha256)[0]%2,detection[a,o,c,i])
                      for c in subset for i in (0,1)])
            detection_rows.append(dict(axis=a,outer=o,system=system,cases=len(subset),auc=roc_auc_score(y,p),
                                       placebo_auc=roc_auc_score(*zip(*placebo)) if placebo else None))
    table('B_REFERENCE_AUC.csv',detection_rows)
    table('C_REFERENCE_OUTER.csv',impact)


if __name__=='__main__':
    main()
