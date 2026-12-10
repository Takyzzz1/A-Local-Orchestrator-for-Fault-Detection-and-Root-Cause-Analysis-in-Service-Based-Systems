"""Fit the two Prompt D comparison heads from saved development input views."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import process_time

import joblib
import numpy as np
import torch

import calibrate_prompt_c_dense_dev as dev
import run_prompt_c as c
from gnn_app_models import Features, batches, check_resources, loss, make_data


def features(data, case_ids, task, hints):
    rows = []
    for case in case_ids:
        r = data[case]
        x = r['root'][:, :-3]
        hint = hints[case] if task == 'impact' else -1
        if task == 'impact':
            x = c.gat.rw.impact.features(dict(ids=r['ids'], edges=r['edges'], x=x), hint)
        rows.append((case, x, r['edges'], r['max_z'], hint))
    return rows


def rf_fit(rows, labels, task):
    from sklearn.dummy import DummyClassifier
    x = np.concatenate([r[1] for r in rows])
    targets = np.concatenate(labels)
    models = []
    for j in range(targets.shape[1]):
        known = targets[:, j] >= 0
        y = targets[known, j]
        if not len(y):
            models.append(None)
        else:
            model = (c.gat.rw.blind.phase.model().set_params(random_state=c.SEED)
                     if len(np.unique(y)) > 1 else DummyClassifier(strategy='prior'))
            models.append(model.fit(x[known], y))
    return models


def predict_sources(task, bundle, rows, old_root):
    if task == 'root':
        return c.frozen_sources(task, bundle, rows, [r[0] for r in rows], old_root)
    graphs, _ = c.features(rows, bundle['K'], bundle['alpha'], bundle['seed'], bundle['projection'])
    result = {}
    for name, state in bundle['models'].items():
        width = bundle['feature_width']
        model = (c.gat.WholeNetwork(width, c.EncoderConfig(depth=bundle['L']), {task: 3})
                 if name == 'GATv2_FULL' else c.base.NodeMLP(width, task, 3))
        model.load_state_dict(state)
        model.eval()
        values = []
        with torch.inference_mode():
            for _, graph in batches(graphs, list(range(len(rows)))):
                z = model(graph, task) if name == 'GATv2_FULL' else model(graph)
                values.extend(x.numpy() for x in z.split(graph.ptr.diff().tolist()))
        result[name] = values
    result['RF_diagnostic'] = [c.base.rf_log_score(np.column_stack([
        model.predict_proba(x)[:, list(model.classes_).index(1)] if model is not None and 1 in model.classes_
        else np.zeros(len(x)) for model in bundle['rf']])) for _, x, *_ in rows]
    result['max_z'] = [r[3] for r in rows]
    return c.fusion.as_rows(result, [r[0] for r in rows])


def fit_impact(rows, labels, hyper):
    k, alpha, depth = hyper
    graphs, projection = c.features(rows, k, alpha, c.SEED)
    width = graphs[0].x.shape[1]
    models = {}
    for name in ('GATv2_FULL', 'MLP'):
        torch.manual_seed(c.SEED)
        rng = np.random.default_rng(c.SEED)
        model = (c.gat.WholeNetwork(width, c.EncoderConfig(depth=depth), {'impact': 3})
                 if name == 'GATv2_FULL' else c.base.NodeMLP(width, 'impact', 3))
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
        for _ in range(15):
            check_resources(c.OUT)
            for indexes, graph in batches(graphs, rng.permutation(len(rows)).tolist()):
                opt.zero_grad(set_to_none=True)
                z = model(graph, 'impact') if name == 'GATv2_FULL' else model(graph)
                value = loss('impact', z, [labels[i] for i in indexes], graph.ptr)
                if value is not None:
                    value.backward()
                    opt.step()
        models[name] = model.state_dict()
    return dict(models=models, rf=rf_fit(rows, labels, 'impact'), projection=projection,
                K=k, alpha=alpha, L=depth, seed=c.SEED, feature_width=width)


def fit_head(task, x, y):
    concat = np.concatenate(x)
    center, scale = concat.mean(0), concat.std(0)
    scale[scale <= 1e-8] = 1.
    graphs = [make_data(Features(str(i), np.clip((v-center)/scale, -20, 20), []), 'real', c.SEED)
              for i, v in enumerate(x)]
    torch.manual_seed(c.SEED)
    rng = np.random.default_rng(c.SEED)
    model = c.fusion.Dense(concat.shape[1], 1 if task == 'root' else 3, task, 'dense')
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    for _ in range(15):
        for ix, graph in batches(graphs, rng.permutation(len(x)).tolist()):
            opt.zero_grad(set_to_none=True)
            z = loss(task, model(graph), [y[i] for i in ix], graph.ptr)
            if z is not None:
                z.backward()
                opt.step()
    return dict(state=model.state_dict(), center=center, scale=scale)


def logits(task, head, x):
    norm = np.clip((x-head['center'])/head['scale'], -20, 20)
    graph = next(batches([make_data(Features('snapshot', norm, []), 'real', c.SEED)], [0]))[1]
    model = c.fusion.Dense(norm.shape[1], 1 if task == 'root' else 3, task, 'dense')
    model.load_state_dict(head['state'])
    with torch.inference_mode():
        return model.eval()(graph).numpy()


def inputs(rows, peer, ids):
    return c.fusion.design_rows(rows, ids, 'real', peer)


def dev_data():
    # Use only the pre-existing, hashed development cache and A1 annotation export.
    stage = Path('runs/rcaeval-v2/gnn-app/TEMPORAL_FEATURES.pkl')
    if not stage.is_file():
        raise FileNotFoundError('Missing prepared development feature cache')
    data = c.gat.rw.telemetry.cache()
    annotations = {r['case']: r for r in map(json.loads, Path(
        'runs/rcaeval-v2/gnnp-v2/A1_TARGETS.jsonl').read_text().splitlines())}
    ids = sorted(data)
    if len(ids) != 735 or set(ids) != set(annotations):
        raise ValueError('Development cache and A1 scope differ')
    root, affected, scope = {}, {}, {}
    for case in ids:
        a = annotations[case]
        nodes = {n: i for i, n in enumerate(data[case]['ids'])}
        root[case] = nodes[a['oracle']]
        y = np.full((len(nodes), 3), -1)
        for row in a['targets']:
            if row['early_normal']:
                y[nodes[row['node']]] = [v if v is not None else -1 for v in row['labels']]
        affected[case] = dict(target=y, normal=(data[case]['max_z'] >= 0) & (data[case]['max_z'] < 3))
        # Conservative groups preserve repeated cases even without the root name.
        scope[case] = a['system'], a['family']
    c.init(dict(data=data, scope=scope, roots=root, targets=affected, slots={}))
    return data, ids, root, affected


def main():
    start = process_time()
    c.lock()
    torch.set_num_threads(2)
    data, ids, roots, affected = dev_data()
    refs = {t: c.base.report.payload(c.OUT / f'REFIT-{t}.json') for t in ('root',)}
    hyper_root = tuple(refs['root'][k] for k in ('K', 'alpha', 'L'))
    docs = [c.base.report.payload(p) for p in sorted(c.base.OUT.glob('BASE-rcaeval-impact-*-1305.json'))]
    hyper = tuple(Counter(d[k] for d in docs).most_common(1)[0][0] for k in ('k', 'alpha', 'depth'))
    root_oof, impact_oof = {}, {}
    for index, (fit, val) in enumerate(c.gat.cuts('root', 'rcaeval', ids)):
        z, _ = c.fit_underlying('root', fit, val, hyper_root, c.SEED)
        hints = c.gat.hints('rcaeval', fit, val, c.SEED)
        model = fit_impact(features(data, fit, 'impact', hints), [affected[k]['target'] for k in fit], hyper)
        root_oof.update(z)
        impact_oof.update(predict_sources('impact', model, features(data, val, 'impact', hints), None))
        print('Development source OOF', index + 1, flush=True)
        if process_time() - start > 3600:
            raise TimeoutError('One CPU hour exhausted')
    assert root_oof.keys() == impact_oof.keys() == set(ids)
    full_hints = c.gat.hints('rcaeval', ids, [], c.SEED)
    impact = fit_impact(features(data, ids, 'impact', full_hints), [affected[k]['target'] for k in ids], hyper)
    root_path = c.OUT / 'GNN-root.joblib'
    freeze = c.base.report.payload(c.OUT / 'FREEZE.json')
    assert c.gat.digest(root_path) == freeze['checkpoints'][root_path.as_posix()]
    root = joblib.load(root_path)['checkpoint']
    heads = {}
    for task, a, b, y in [('root', root_oof, impact_oof, [roots[k] for k in ids]),
                          ('impact', impact_oof, root_oof, [affected[k]['target'] for k in ids])]:
        x = inputs(a, b, ids)
        head = fit_head(task, x, y)
        # Release calibration uses development cross-fit of the Dense head.
        predictions = {}
        ix = {k: i for i, k in enumerate(ids)}
        for _, held in c.gat.cuts(task, 'rcaeval', ids):
            for train, val in c.gat.cuts(task, 'rcaeval', held):
                model = fit_head(task, [x[ix[k]] for k in train], [y[ix[k]] for k in train])
                predictions.update({k: logits(task, model, x[ix[k]]) for k in val})
        scores = [predictions[k] for k in ids]
        t = c.temperature(task, scores, y)
        if task == 'root':
            decisions, *_ = c.units(task, ids, scores, y, t)
        else:
            from calibrate_prompt_c_impact_pairs import decisions as pair_decisions
            a0, b0 = dev.base_values(scores, y)
            decisions = pair_decisions(a0, b0, t)
        head.update(temperature=t, threshold=c.threshold(decisions.values()))
        heads[task] = head
    rf_hint = c.fit_rf('root', features(data, ids, 'root', {}), [roots[k] for k in ids], c.SEED)
    bundle = dict(root=root, impact=impact, heads=heads, hint=rf_hint, dev_cases=len(ids))
    path = c.OUT / 'P3-DENSE.joblib'
    sample = ids[:3]
    before = snapshot(bundle, data, sample)
    if process_time() - start > 3600:
        raise TimeoutError('One CPU hour exhausted')
    joblib.dump(bundle, path, compress=3)
    after = snapshot(joblib.load(path), data, sample)
    assert all(np.array_equal(before[t][k], after[t][k]) for t in heads for k in sample)
    c.base.write(c.OUT / 'P3-DENSE-RELOAD.json', dict(cases=sample, reload_verified=True,
                 checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), cpu_seconds=process_time()-start,
                 heads={k: {j: h[j] for j in ('temperature','threshold')} for k,h in heads.items()}))


def snapshot(bundle, data, ids):
    static = [data[k]['old_root'] for k in ids]
    hints = {k: int(np.argmax(bundle['hint'].predict_proba(x)[:, 1])) for k, x in zip(ids, static, strict=True)}
    a = predict_sources('root', bundle['root'], features(data, ids, 'root', {}), static)
    b = predict_sources('impact', bundle['impact'], features(data, ids, 'impact', hints), None)
    return {t: dict(zip(ids, [logits(t, bundle['heads'][t], x) for x in inputs(first, second, ids)], strict=True))
            for t, first, second in [('root', a, b), ('impact', b, a)]}


if __name__ == '__main__':
    main()
