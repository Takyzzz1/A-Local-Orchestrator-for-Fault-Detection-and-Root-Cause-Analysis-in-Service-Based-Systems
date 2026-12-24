"""Walk ablations on the two explicitly locked Corpus B development directories."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import evaluate_rcaeval_rw_features as exp
from train_a4 import phases


def inputs():
    for line in (exp.OUT / 'STEP1_CORPUS_B_INPUTS.sha256').read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        if exp.blind.digest(Path(path)) != sha:
            raise ValueError(f'Corpus B experiment input differs: {path}')
    allowed = (Path('results/logrca-t2-v2/dev'), Path('results/logrca-phase4x-v5/dev'))
    lock = Path('runs/rcaeval-v2/depth-audit/INPUTS.sha256')
    from subprocess import check_output
    if check_output(['git', 'show', f'HEAD:{lock.as_posix()}']) != lock.read_bytes():
        raise ValueError('Uncommitted Corpus B input manifest')
    checks = {Path(p): sha for sha, p in (line.split(maxsplit=1) for line in lock.read_text().splitlines())}
    for directory, count in zip(allowed, (108, 60), strict=True):
        paths = sorted(directory.glob('*.json'))
        if len(paths) != count:
            raise ValueError(f'Unexpected development count in {directory}')
        for path in paths:
            if exp.blind.digest(path) != checks[path]:
                raise ValueError(f'Corpus B checksum mismatch: {path}')
            row = json.loads(path.read_bytes())
            if row['split'] != 'dev' or row['edges_available_at'] > row['prediction_cutoff']:
                raise ValueError('Invalid scope or graph cutoff')
            row['cohort'] = 'v4' if count == 108 else 'v5'
            yield row


def windows(row):
    candidates, downstream = row['candidates'], row['downstream']
    edges = [(e['source'], e['target']) for e in row['dependency_edges']]
    nodes = candidates + downstream + sorted({v for e in edges for v in e} - set(candidates + downstream))
    positions = {n: i for i, n in enumerate(nodes)}
    adjacency = [(positions[a], positions[b]) for a, b in edges]
    for i, view in enumerate(phases(row)):
        x = np.float32([[n in candidates, n in downstream, n not in candidates + downstream,
                         view.get(n, 0), n in view] for n in nodes])
        yield (f"{row['incident_id']}-{i}", x, adjacency, x[:, 3], -1)


def task_rows(rows, task):
    features, targets, probe = [], [], []
    for row in rows:
        views = list(windows(row))
        if task == 'fault':
            features.extend(views)
            targets.extend((0, 1))
            probe.extend(float((x[:, 1] * x[:, 3]).any()) for _, x, *_ in views)
        elif task == 'root':
            features.append(views[1])
            targets.append(row['candidates'].index(row['root_uid']))
        else:
            features.append(views[1])
            y = np.full((len(views[1][1]), 1), -1, dtype=np.int8)
            y[3:7, 0] = [row['impact_by_uid'][n] for n in row['downstream']]
            targets.append(y)
    return features, targets, probe


def evaluate(task, y, scores):
    if task == 'fault':
        return float(roc_auc_score(y, scores))
    if task == 'root':
        return float(np.mean([exp.blind.phase.ranks(np.asarray(s)[:3], label)[0]
                              for label, s in zip(y, scores, strict=True)]))
    values = [average_precision_score(label[3:7, 0], np.ravel(s[3:7, 0]))
              for label, s in zip(y, scores, strict=True) if label.max() == 1]
    return float(np.mean(values)) if values else None


def features(train, val, mode, k, alpha, seed, condition):
    train_vec, projection = exp.build(train, mode, k, alpha, seed, condition, fit=True)
    val_vec, _ = exp.build(val, mode, k, alpha, seed, condition, projection=projection)
    return train_vec, val_vec


def rf(task, x, v, y, seed):
    if task != 'impact':
        return exp.rf_scores(task, x, v, y, seed)
    repeat = [np.repeat(label, 3, axis=1) for label in y]
    return [s[:, :1] for s in exp.rf_scores(task, x, v, repeat, seed)]


def main():
    exp.lock()
    data = list(inputs())
    families = sorted({r['family'] for r in data})
    for held in families:
        fit = [r for r in data if r['family'] != held]
        val = [r for r in data if r['family'] == held]
        for task in ('fault', 'root', 'impact'):
            name = f'corpus-b-{held}-{task}-RESULTS.json'
            if (exp.OUT / name).is_file():
                existing = exp.blind.read(exp.OUT / name)
                if len(existing['rows']) != 126 or existing['val'] != [r['incident_id'] for r in val]:
                    raise ValueError(f'Incomplete or misaligned existing fold: {name}')
                continue
            train, y, _ = task_rows(fit, task)
            valid, truth, probe = task_rows(val, task)
            inner_family = next(f for f in families if f != held)
            left, a, _ = task_rows([r for r in fit if r['family'] != inner_family], task)
            right, b, _ = task_rows([r for r in fit if r['family'] == inner_family], task)

            def tuning(mode, k, alpha):
                x, v = features(left, right, mode, k, alpha, 1305, 'real')
                score = evaluate(task, b, rf(task, x, v, a, 1305))
                return -1. if score is None else score

            k = max(exp.RADIUS, key=lambda z: (tuning('radius', z, .55), -z))
            alpha = max(exp.walk.ALPHAS, key=lambda p: (tuning('ppr', k, p), -p))
            results = []
            for mode in exp.FAMILIES:
                for condition in exp.CONDITIONS:
                    for seed in exp.app.SEEDS:
                        x, v = features(train, valid, mode, k if mode in ('radius', 'token') else 3,
                                        alpha, seed, condition)
                        # Corpus B root loss operates only over its registered candidates.
                        if task == 'root':
                            logit = fit_root(x, v, y, seed)
                        else:
                            train_labels = [np.repeat(a, 3, axis=1) for a in y] if task == 'impact' else y
                            model = exp.app.fit(task, x, train_labels, 'real', seed, 15,
                                                classes=3 if task == 'impact' else 1)
                            logit = exp.raw_predict(task, model, v)
                            if task == 'impact':
                                logit = [s.mean(axis=1, keepdims=True) for s in logit]
                        for source, scores in (('RF', rf(task, x, v, y, seed)), ('GATv2', logit)):
                            results.append(dict(mode=mode, condition=condition, seed=seed, model=source,
                                                primary=evaluate(task, truth, scores),
                                                scores=[np.asarray(s).tolist() for s in scores]))
            exp.write(name,
                      dict(task=task, family=held, fit=[r['incident_id'] for r in fit],
                           val=[r['incident_id'] for r in val], k=k, alpha=alpha,
                           expected_walk=alpha/(1-alpha), probe_auc=evaluate(task, truth, probe)
                           if task == 'fault' else None, rows=results))


def fit_root(x, v, y, seed):
    import torch
    exp.torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    items = [exp.app.make_data(f, 'real', seed) for f in x]
    model = exp.app.AppModel('root', items[0].x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    for _ in range(15):
        exp.app.check_resources(exp.app.BASE)
        for ix, graph in exp.app.batches(items, rng.permutation(len(items)).tolist()):
            opt.zero_grad(set_to_none=True)
            candidates = torch.stack([row[:3] for row in model(graph).split(graph.ptr.diff().tolist())])
            torch.nn.functional.cross_entropy(candidates, torch.tensor([y[i] for i in ix])).backward()
            opt.step()
    return exp.raw_predict('root', model.eval(), v)


if __name__ == '__main__':
    main()
