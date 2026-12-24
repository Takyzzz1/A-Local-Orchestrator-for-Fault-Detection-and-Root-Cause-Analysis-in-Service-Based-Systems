"""Inference and dev-only scoring for the deployed GNN2 → GNN-P combination."""
import csv
import json
from collections import defaultdict
from statistics import mean

import numpy as np
import torch

import gnn_app_models as app
import gnn_app_telemetry as telemetry
import logrca_gnn as runtime
import replay_rcaeval_blind_dev as blind
import train_rcaeval_gnnp_v2 as protocol


def predict(path, folds, data):
    with path.open('x', encoding='utf-8') as stream:
        for fold in folds:
            axis, outer = fold['axis'], fold['outer']
            name = f'{axis}-{outer}'
            model, _ = runtime.load(telemetry.OUT / 'gnnp' / f'{name}.pt', 'impact')
            graphs, records = [], []
            for case in fold['val']:
                row = data[case]
                scores = runtime.historical_scores(telemetry.OUT, name, case, row['edges'], row['anchor'], row['frames'])
                root = int(np.argmax(scores))
                x = protocol.features(dict(ids=row['ids'], edges=row['edges'], x=row['root']), root)
                graphs.append(app.Features(case, x, row['edges']))
                records.append(dict(case=case, ids=row['ids'], system=row['system'], root=root, max_z=row['max_z'].tolist()))
            for record, scores in zip(records, app.predict(model, graphs), strict=True):
                stream.write(json.dumps(dict(axis=axis, outer=outer, **record, application=scores.tolist()), allow_nan=False)+'\n')


def score(path):
    target_path = protocol.OUT / 'A1_TARGETS.jsonl'
    if blind.digest(target_path) != '976b54998b373e8a6e4307dbc58696205bf71a7189e3d9fca3b92c4a22f4f0ba':
        raise ValueError('Historical target checksum mismatch')
    targets = {row['case']: row for row in protocol.read_records(target_path)}
    grouped = defaultdict(list)
    for row in protocol.read_records(path):
        grouped[row['axis'], row['outer'], 'all'].append(row)
        grouped[row['axis'], row['outer'], row['system']].append(row)
        lookup = {node: i for i, node in enumerate(row['ids'])}
        target = np.full((len(lookup), 3), -1, dtype=np.int8)
        maximum = np.asarray(row['max_z'])
        normal = (maximum >= 0) & (maximum < 3)
        for entry in targets[row['case']]['targets']:
            i = lookup[entry['node']]
            assert normal[i] == entry['early_normal']
            target[i] = [-1 if y is None else y for y in entry['labels']]
        protocol.CASES[row['case']] = dict(target=target, normal=normal)
    for (axis, outer, system), rows in grouped.items():
        ids = [r['case'] for r in rows]
        scores = dict(application=[np.array(r['application']) for r in rows],
                      max_z=[np.repeat(np.asarray(r['max_z'])[:, None], 3, axis=1) for r in rows])
        for method, p in scores.items():
            for h in range(3):
                for fresh in (False, True):
                    yield dict(axis=axis, outer=outer, system=system, method=method, horizon=h+1,
                               subset='new' if fresh else 'all', **protocol.score(ids, p, h, fresh))


def main():
    torch.set_num_threads(1)
    splits = blind.PHASE / 'SPLITS.json'
    assert blind.digest(splits) == '1159047f167a695c9fe77b2a5bc4e97c2050f56dfe278ba1ae057070e610abe9'
    folds = blind.read(splits)['folds']
    assert len(folds) == 14 and all(f['val'] for f in folds)
    app.verify_manifest(telemetry.OUT / 'gnnp', 'CHECKPOINTS.sha256')
    v2 = blind.BASE / 'holdout-final' / 'FROZEN_PIPELINE_v2.json'
    assert blind.digest(v2) == v2.with_suffix('.sha256').read_text().strip()
    frozen = blind.read(v2)['files']
    for f in folds:
        checkpoint = blind.PHASE / 'frozen-pipeline' / 'models' / f"{f['axis']}-{f['outer']}" / 'gnn2-gatv2-real.pt'
        assert blind.digest(checkpoint) == frozen[checkpoint.as_posix()]
    out = telemetry.OUT / 'gnnp'
    path = out / 'APPLICATION_PREDICTIONS.jsonl'
    predict(path, folds, telemetry.cache())
    path.with_suffix('.sha256').write_text(blind.digest(path)+'\n', encoding='ascii')
    rows = list(score(path))
    with (out / 'APPLICATION_AP.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for r in rows:
        if r['ap_case'] is not None:
            grouped[r['axis'], r['system'], r['subset'], r['horizon'], r['method']].append(r)
    for key, group in sorted(grouped.items()):
        if key[1] == 'all':
            print(*key, *(f'{mean(r[m] for r in group):.4f}' for m in ('ap_case', 'ap_pooled')))


if __name__ == '__main__':
    main()
