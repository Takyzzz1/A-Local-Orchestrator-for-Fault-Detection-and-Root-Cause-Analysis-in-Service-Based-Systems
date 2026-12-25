"""Predict RCA candidates with the shared GATv2, using only scoped dev supervision."""
import csv
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import gnn_app_models as app
import gnn_app_telemetry as telemetry
import pretrain_rcaeval_gnn_app as pretrain
import replay_rcaeval_blind_dev as blind
import train_rcaeval_gnn_app_fault as inner
from gnn_app_root_reproduction import reproduce_fold
from prepare_rcaeval_phase1 import canonical, opaque
from reproduce_rcaeval_rf_errors import relationship


OUT = pretrain.OUT / 'gnn2'
DATA, LABELS, GROUPS = {}, {}, {}
MODES = ('scratch', 'transfer', 'GNN-hybrid')
CONDITIONS = ('real', 'edge_free', 'shuffled')


def init(data, labels, groups):
    global DATA, LABELS, GROUPS
    DATA, LABELS, GROUPS = data, labels, groups
    inner.initialize(data, groups, {})


def arrays(ids, field):
    return np.concatenate([DATA[c][field] for c in ids])


def classical(ids, field, kind, seed):
    if kind == 'RF':
        model = blind.phase.model().set_params(random_state=seed)
    else:
        model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(12,), max_iter=200, random_state=seed))
    return model.fit(arrays(ids, field), np.concatenate([np.arange(len(DATA[c]['ids'])) == LABELS[c] for c in ids]))


def probabilities(model, ids, field):
    bounds = np.cumsum([len(DATA[c]['ids']) for c in ids])[:-1]
    return dict(zip(ids, np.split(model.predict_proba(arrays(ids, field))[:, 1], bounds), strict=True))


def crossfit(ids, seed):
    scores = {}
    for train, test in inner.grouped(ids):
        scores.update(probabilities(classical(train, 'old_root', 'RF', seed), test, 'old_root'))
    return scores


def features(ids, scores=None):
    return [app.Features(c, DATA[c]['root'] if scores is None else np.column_stack((DATA[c]['root'], scores[c])),
                         DATA[c]['edges']) for c in ids]


def predict(model, ids, scores=None, condition='real', seed=1305):
    return dict(zip(ids, app.predict(model, features(ids, scores), condition, seed), strict=True))


def rank_metrics(predictions):
    return np.array([blind.phase.ranks(np.asarray(score), LABELS[c]) for c, score in predictions.items()]).mean(axis=0)


def one_fold(split):
    name = f"{split['axis']}-{split['outer']}"
    fit, val = split['fit'], split['val']
    enc = torch.load(pretrain.OUT / 'pretrain' / f'{name}.pt', map_location='cpu', weights_only=True)['state']
    candidates = {}
    oof = {}
    for seed in app.SEEDS:
        for mode in MODES:
            estimates = {}
            for train, test in inner.grouped(fit):
                initial = inner.inner_encoder(train, seed) if mode == 'transfer' else None
                train_rf = crossfit(train, seed) if mode == 'GNN-hybrid' else None
                test_rf = (probabilities(classical(train, 'old_root', 'RF', seed), test, 'old_root')
                           if train_rf is not None else None)
                model = app.fit('root', features(train, train_rf), [LABELS[c] for c in train],
                                'real', seed, 20, encoder=initial)
                estimates.update(predict(model, test, test_rf))
            if set(estimates) != set(fit):
                raise ValueError(f'Out-of-fold coverage mismatch in {name}')
            candidates[mode, seed] = tuple(rank_metrics(estimates))
            if mode != 'GNN-hybrid':
                oof[mode, seed] = {c: int(np.argmax(p)) for c, p in estimates.items()}
    best = max(oof, key=lambda k: (candidates[k], k[0] == 'scratch', -k[1]))
    predictions = []

    def emit(kind, condition, seed, scores):
        predictions.append(dict(kind=kind, condition=condition, seed=seed,
                                scores={c: p.tolist() for c, p in scores.items()}))

    emit('max_z', 'none', 1305, {c: DATA[c]['max_z'] for c in val})
    for seed in app.SEEDS:
        for kind in ('RF', 'MLP'):
            emit(kind, 'none', seed, probabilities(classical(fit, 'root', kind, seed), val, 'root'))
        for mode in MODES:
            train_rf = crossfit(fit, seed) if mode == 'GNN-hybrid' else None
            test_rf = (probabilities(classical(fit, 'old_root', 'RF', seed), val, 'old_root')
                       if train_rf is not None else None)
            for condition in CONDITIONS:
                models = app.fit('root', features(fit, train_rf), [LABELS[c] for c in fit], condition, seed, 20,
                                 encoder=enc if mode == 'transfer' else None)
                p = predict(models, val, test_rf, condition, seed)
                emit(mode, condition, seed, p)
                if best == (mode, seed) and condition == 'real':
                    torch.save(dict(state=models.state_dict(), mode=mode, seed=seed, width=DATA[fit[0]]['root'].shape[1]), OUT / f'{name}.pt')
                    chosen = dict(mode=mode, seed=seed, oof=oof[best], validation={c: int(np.argmax(v)) for c, v in p.items()})
    path = OUT / f'{name}.pred.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(dict(predictions=predictions, selection=chosen), stream, allow_nan=False)
    return name


def historical(split):
    return reproduce_fold(DATA, LABELS, GROUPS, split, OUT)


def table(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    global DATA, LABELS, GROUPS
    spec = pretrain.OUT / 'PREREG_GNN2.md'
    assert subprocess.check_output(['git', 'show', f'HEAD:{spec.as_posix()}']) == spec.read_bytes()
    app.verify_manifest(pretrain.OUT, 'PRETRAIN_MODELS.sha256')
    splits = blind.PHASE / 'SPLITS.json'
    assert blind.digest(splits) == splits.with_suffix('.sha256').read_text().strip()
    folds = blind.read(splits)['folds']
    OUT.mkdir(exist_ok=True)
    DATA = telemetry.cache()
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    key = blind.phase.pilot.common.verified(blind.SOURCE, seal, 'scorer-key').read_bytes()
    for file in sorted(blind.BASE.glob('parquet-*/validation.json')):
        for row in blind.read(file)['cases']:
            case = opaque(key, row['case_id'])
            if case in DATA:
                group = row['system'], row['fault_type'], canonical(row['system'], row['root_service'])
                GROUPS[case] = group
                LABELS[case] = DATA[case]['ids'].index(opaque(key, f'{case}:{group[2]}'))
    with ProcessPoolExecutor(max_workers=3, initializer=init, initargs=(DATA, LABELS, GROUPS)) as pool:
        history = [row for job in as_completed([pool.submit(historical, f) for f in folds]) for row in job.result()]
        history.sort(key=lambda row: (row['axis'], row['outer'], row['seed']))
        table(OUT / 'REPRODUCTION.csv', history)
        score = np.mean([row['hit_at_1'] for row in history])
        if abs(score - .804265) > .001:
            raise ValueError(f'Historical GATv2 Hit@1 mismatch: {score}')
        print(f'Legacy GNN2 Hit@1 {score:.8f}', flush=True)
        for job in as_completed([pool.submit(one_fold, f) for f in folds]):
            print(job.result(), flush=True)
    results, errors, hashes = [], [], {}
    for fold in folds:
        axis, outer = fold['axis'], fold['outer']
        path = OUT / f'{axis}-{outer}.pred.json'
        hashes[path.name] = blind.digest(path)
    (OUT / 'PREDICTIONS_SHA256.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    for fold in folds:
        axis, outer = fold['axis'], fold['outer']
        saved = blind.read(OUT / f'{axis}-{outer}.pred.json')
        best = saved['selection']
        for row in saved['predictions']:
            method = dict(axis=axis, outer=outer, kind=row['kind'], condition=row['condition'], seed=row['seed'])
            for system in ('all', *sorted({DATA[c]['system'] for c in row['scores']})):
                sub = {c: p for c, p in row['scores'].items() if system == 'all' or DATA[c]['system'] == system}
                one, three, mrr = rank_metrics(sub)
                results.append(dict(**method, system=system, cases=len(sub), hit_at_1=one, hit_at_3=three, mrr=mrr))
            if row['kind'] == best['mode'] and row['seed'] == best['seed'] and row['condition'] == 'real':
                for c, p in row['scores'].items():
                    top, root = int(np.argmax(p)), LABELS[c]
                    if top != root:
                        errors.append(dict(axis=axis, outer=outer, case=c, system=DATA[c]['system'], fault=GROUPS[c][1],
                                           relationship=relationship(DATA[c]['edges'], top, root), root_rank=1 + int(np.sum(np.array(p) > p[root]))))
    table(OUT / 'RESULTS.csv', results)
    if errors:
        table(OUT / 'ERRORS.csv', errors)


if __name__ == '__main__':
    main()
