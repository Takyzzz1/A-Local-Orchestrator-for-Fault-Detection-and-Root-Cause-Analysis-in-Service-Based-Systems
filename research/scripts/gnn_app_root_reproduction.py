"""Reproduce the original GNN2 on scoped input and write predictions before scoring."""
import json

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

import gnn_app_models as app
import replay_rcaeval_blind_dev as blind


def reproduce_fold(data, labels, group, split, directory):
    original = blind.phase.full
    fit = split['fit']
    path = directory / f"{split['axis']}-{split['outer']}.legacy.pred.json"
    groups = {key: i for i, key in enumerate(sorted({group[c] for c in fit}))}
    predictions = []

    def view(ids, *, training):
        records = []
        for case in ids:
            row = data[case]
            label = int(labels[case]) if training else 0
            records.append((case, label, row['edges'], row['anchor'], row['frames'], label))
        return original.assemble(records, 'graph', seed, 'GNN2')

    if not fit or not split['val']:
        raise ValueError(f"Empty historical GNN2 fold: {split['outer']}")
    test_ids = split['val']
    for seed in app.SEEDS:
        train, stop = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=seed)
                           .split(fit, groups=[groups[group[c]] for c in fit]))
        train = view([fit[i] for i in train], training=True)
        stop = view([fit[i] for i in stop], training=True)
        test = view(test_ids, training=False)
        scores, _, epochs = original.fit_predict(train, stop, test, 'GNN2', 'flat', 2, seed, original.GRID[0], 30)
        predictions.append(dict(seed=seed, epochs=epochs, scores=[p.tolist() for p in scores]))
    with path.open('x', encoding='utf-8') as stream:
        json.dump(dict(cases=test_ids, predictions=predictions), stream, allow_nan=False)
    saved = blind.read(path)
    return [dict(axis=split['axis'], outer=split['outer'], seed=p['seed'], epochs=p['epochs'],
                 hit_at_1=float(np.mean([blind.phase.ranks(np.asarray(scores), labels[case])[0]
                                         for case, scores in zip(saved['cases'], p['scores'], strict=True)])))
            for p in saved['predictions']]
