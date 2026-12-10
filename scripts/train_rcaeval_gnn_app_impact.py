"""Evaluate GATv2 impact forecasting with unseen-group predicted root features."""
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

import gnn_app_models as app
import gnn_app_telemetry as telemetry
import replay_rcaeval_blind_dev as blind
import train_rcaeval_gnn_app_fault as inner
import train_rcaeval_gnn_app_root as root
import train_rcaeval_gnnp_v2 as old


OUT = root.pretrain.OUT / 'gnnp'
TARGETS = {}


def init(data, labels, groups, targets):
    global TARGETS
    root.init(data, labels, groups)
    TARGETS = targets
    old.CASES = {}
    for case, obs in data.items():
        target = np.full((len(obs['ids']), 3), -1, dtype=np.int8)
        lookup = {node: i for i, node in enumerate(obs['ids'])}
        normal = (obs['max_z'] >= 0) & (obs['max_z'] < 3)
        for entry in targets[case]['targets']:
            i = lookup[entry['node']]
            assert normal[i] == entry['early_normal']
            target[i] = [-1 if y is None else y for y in entry['labels']]
        old.CASES[case] = dict(obs, x=obs['root'], normal=normal, target=target)


def make_features(ids, roots):
    graphs = []
    for case in ids:
        row = root.DATA[case]
        # The root is an input signal (predicted by default); archived outcome labels are absent.
        x = old.features(dict(ids=row['ids'], edges=row['edges'], x=row['root']), roots[case])
        graphs.append(app.Features(case, x, row['edges']))
    return graphs


def target(ids):
    return [np.where(old.CASES[c]['normal'][:, None], old.CASES[c]['target'], -1) for c in ids]


def root_predict(train, test, seed):
    model = app.fit('root', root.features(train), [root.LABELS[c] for c in train], 'real', seed, 20)
    return {c: int(np.argmax(p)) for c, p in root.predict(model, test).items()}


def fold(split):
    name = f"{split['axis']}-{split['outer']}"
    train, val = split['fit'], split['val']
    selected_root = blind.read(root.OUT / f'{name}.pred.json')['selection']
    assert set(selected_root['oof']) == set(train) and set(selected_root['validation']) == set(val)
    roots = {'oracle': {c: root.LABELS[c] for c in val}, 'gatv2_top1': selected_root['validation']}
    encoder = torch.load(root.pretrain.OUT / 'pretrain' / f'{name}.pt', map_location='cpu', weights_only=True)['state']
    nested = defaultdict(list)
    for fit, check in inner.grouped(train):
        nested_train = {}
        for a, b in inner.grouped(fit):
            nested_train.update(root_predict(a, b, app.SEEDS[0]))
        nested_check = root_predict(fit, check, app.SEEDS[0])
        for seed in app.SEEDS:
            init_encoder = inner.inner_encoder(fit, seed)
            for mode, state in (('scratch', None), ('transfer', init_encoder)):
                model = app.fit('impact', make_features(fit, nested_train), target(fit), 'real', seed, 20, classes=3, encoder=state)
                prob = app.predict(model, make_features(check, nested_check))
                for h in range(3):
                    ap = old.score(check, prob, h, True)['ap_case']
                    if ap is not None:
                        nested[mode, seed].append(ap)
    if not nested:
        raise ValueError(f'No evaluable positive horizon in the inner folds of {name}')
    best = max(nested, key=lambda k: (np.mean(nested[k]), k[0] == 'scratch', -k[1]))
    journal = []

    def emit(kind, seed, condition, scores):
        for root_mode, p in zip(roots, scores, strict=True):
            journal.append(dict(method=kind, root=root_mode, seed=seed, condition=condition, scores=[v.tolist() for v in p]))

    early = [np.repeat(root.DATA[c]['max_z'][:, None], 3, axis=1) for c in val]
    emit('max_z', 1305, 'none', [early, early])
    bfs = []
    for r in roots.values():
        arrays = []
        for c in val:
            edges, n, i = root.DATA[c]['edges'], len(root.DATA[c]['ids']), r[c]
            score = -np.minimum(blind.phase.pilot.bfs(edges, n, i), blind.phase.pilot.bfs([(v,u) for u,v in edges], n, i))
            arrays.append(np.repeat(score[:, None], 3, axis=1))
        bfs.append(arrays)
    emit('BFS', 1305, 'real', bfs)
    inputs = make_features(train, selected_root['oof'])
    cases = {k: make_features(val, r) for k, r in roots.items()}
    for seed in app.SEEDS:
        for kind in ('RF', 'MLP'):
            scores = old.predict_baseline(train, val, selected_root['oof'], list(roots.values()), kind, seed)
            emit(kind, seed, 'none', scores)
        for mode, state in (('scratch', None), ('transfer', encoder)):
            for condition in root.CONDITIONS:
                m = app.fit('impact', inputs, target(train), condition, seed, 20, classes=3, encoder=state)
                emit(mode, seed, condition, [app.predict(m, v, condition, seed) for v in cases.values()])
                if (mode, seed) == best and condition == 'real':
                    torch.save(dict(state=m.state_dict(), mode=mode, seed=seed, width=inputs[0].x.shape[1]), OUT / f'{name}.pt')
    path = OUT / f'{name}.pred.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(dict(cases=val, predictions=journal, choice=list(best)), stream, allow_nan=False)
    return name


def main():
    spec = root.pretrain.OUT / 'PREREG_GNNP.md'
    assert subprocess.check_output(['git', 'show', f'HEAD:{spec.as_posix()}']) == spec.read_bytes()
    app.verify_manifest(root.pretrain.OUT, 'PRETRAIN_MODELS.sha256')
    splits = blind.PHASE / 'SPLITS.json'
    assert blind.digest(splits) == splits.with_suffix('.sha256').read_text().strip()
    assert blind.read(old.OUT / 'A1_GATE.json')['gate_pass']
    locked = blind.read(root.OUT / 'PREDICTIONS_SHA256.json')
    for path, digest in locked.items():
        assert blind.digest(root.OUT / path) == digest
    folds = blind.read(splits)['folds']
    data = telemetry.cache()
    target_path = old.OUT / 'A1_TARGETS.jsonl'
    if blind.digest(target_path) != '976b54998b373e8a6e4307dbc58696205bf71a7189e3d9fca3b92c4a22f4f0ba':
        raise ValueError('Historical GNN-P target checksum mismatch')
    targets = {row['case']: row for row in old.read_records(target_path)}
    labels = {case: row['ids'].index(targets[case]['oracle']) for case, row in data.items()}
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    key = blind.phase.pilot.common.verified(blind.SOURCE, seal, 'scorer-key').read_bytes()
    groups = {}
    for file in sorted(blind.BASE.glob('parquet-*/validation.json')):
        for row in blind.read(file)['cases']:
            case = old.opaque(key, row['case_id'])
            if case in data:
                groups[case] = row['system'], row['fault_type'], old.canonical(row['system'], row['root_service'])
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3, initializer=init, initargs=(data, labels, groups, targets)) as pool:
        for job in as_completed([pool.submit(fold, f) for f in folds]):
            print(job.result(), flush=True)
    hashes = {p.name: blind.digest(p) for p in sorted(OUT.glob('*.pred.json'))}
    (OUT / 'PREDICTIONS_SHA256.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    init(data, labels, groups, targets)
    rows = []
    for partition in folds:
        axis, outer = partition['axis'], partition['outer']
        saved = blind.read(OUT / f'{axis}-{outer}.pred.json')
        for r in saved['predictions']:
            for system in ('all', *sorted({data[c]['system'] for c in saved['cases']})):
                keep = [i for i, c in enumerate(saved['cases']) if system == 'all' or data[c]['system'] == system]
                ids = [saved['cases'][i] for i in keep]
                predictions = [np.array(r['scores'][i]) for i in keep]
                for h in range(3):
                    for fresh in (False, True):
                        rows.append(dict(axis=axis, outer=outer, system=system, method=r['method'], condition=r['condition'],
                                         seed=r['seed'], root=r['root'], horizon=h+1, subset='new' if fresh else 'all',
                                         **old.score(ids, predictions, h, fresh)))
    root.table(OUT / 'RESULTS.csv', rows)


if __name__ == '__main__':
    main()
