"""Evaluate the preregistered T4 diagnostic rule on prepared development data."""
import csv
import hashlib
import json
import pickle
import re
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression

OUT = Path('experiments/logrca-prompt-g-20261210')
CHANNELS = ('rate', 'application', 'delay', 'cpu', 'memory', 'disk', 'connection')
FAMILIES = ('cpu', 'memory', 'disk', 'delay', 'connection', 'application')
TRUTH = dict(cpu='cpu', mem='memory', disk='disk', delay='delay', loss='connection', socket='connection',
             **{f'f{i}': 'application' for i in range(1, 6)})


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify():
    prereg = OUT / 'PREREG_PROMPT_G.md'
    assert hashlib.sha256(prereg.read_bytes()).hexdigest() == prereg.with_suffix('.sha256').read_text().strip()
    for digest, name in re.findall(r'`([a-f0-9]{64})`  `([^`]+)`', prereg.read_text(encoding='utf-8-sig')):
        with Path(name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'Locked input changed: {name}')


def guess(frames):
    z = np.max(np.where(np.isfinite(frames), frames, -np.inf), axis=0)
    scores = sorted(((float(z[CHANNELS.index(f)]), f) for f in FAMILIES),
                    key=lambda x: -x[0])
    if scores[0][0] <= 0:
        return 'unknown', 0.
    return scores[0][1], scores[0][0]-scores[1][0] if np.isfinite(scores[1][0]) else 0.


def calibrate(items, labels):
    pred, margin, root_ok = map(np.asarray, zip(*items, strict=True))
    correct = pred == labels
    have = pred != 'unknown'
    if not have.any():
        return lambda x: np.zeros(len(x)), np.inf, set()
    model = IsotonicRegression(out_of_bounds='clip').fit(margin[have], correct[have])
    confidence = model.predict(margin)
    best = (0, float("inf"), set())
    for threshold in np.unique(confidence[have]):
        accepted = have & root_ok.astype(bool) & (confidence >= threshold)
        supported = set()
        for family in FAMILIES:
            rows = accepted & (pred == family)
            if rows.sum() >= 5 and correct[rows].mean() >= .70:
                supported.add(family)
        usable = accepted & np.isin(pred, list(supported))
        if usable.sum() > best[0] and correct[usable].mean() >= .70:
            best = (usable.sum(), float(threshold), supported)
    return model.predict, best[1], best[2]


def main():
    start = process_time()
    verify()
    with Path('runs/rcaeval-v2/gnn-app/TEMPORAL_FEATURES.pkl').open('rb') as stream:
        features = pickle.load(stream)
    annotations = {a['case']: a for a in map(json.loads, Path(
        'runs/rcaeval-v2/gnnp-v2/A1_TARGETS.jsonl').read_text(encoding='utf-8').splitlines())}
    assert len(features) == 735 and set(features) == set(annotations)
    folds = {(d['axis'], d['outer']): d for d in read(
        Path('runs/rcaeval-v2/gnn12-phaseA/SPLITS.json'))['folds']}
    rows = []
    for cal_path in sorted(Path('experiments/logrca-product-freeze-20261209').glob('CAL-rcaeval-root-*.json')):
        stem = cal_path.name.removeprefix('CAL-')
        cal = read(cal_path)
        base = read(Path('experiments/logrca-base-dense-20261209') / f'BASE-{stem}')
        fusion = read(Path('experiments/logrca-fusion-dense-20261209') / f'FUSION-{stem}')
        axis, outer, seed = (cal[k] for k in ('axis','outer','seed'))
        fit, val = base['fit'], base['keys']
        locked = folds[axis, outer]
        if set(fit) != set(locked['fit']) or set(val) != set(locked['val']):
            raise ValueError(f'Fold membership differs for {stem}')
        assert cal['fit_keys'] == fit and fusion['keys'] == val and not set(fit) & set(val)
        for mode in ('oracle','P1'):
            def inputs(keys, scores):
                for key, logits in zip(keys, scores, strict=True):
                    case = features[key]
                    assert base['node_ids'][key] == case['ids']
                    if mode == 'oracle':
                        root = case['ids'].index(annotations[key]['oracle'])
                        root_ok = True
                    else:
                        root = int(np.argmax(logits))
                        root_ok = float(softmax(np.asarray(logits)/cal['T'])[root]) >= cal['threshold'] and np.count_nonzero(np.asarray(logits)==logits[root])==1
                    yield (*guess(case['frames'][root]), root_ok)
            fit_predictions = list(inputs(fit, cal['fit_logits']))
            val_predictions = list(inputs(val, fusion['logits']['P1/real']))
            confidence, threshold, allowed = calibrate(
                fit_predictions, np.asarray([TRUTH[annotations[k]['family']] for k in fit]))
            margins = [p[1] for p in val_predictions]
            for case, (pred, _, root_ok), conf in zip(val, val_predictions, confidence(margins), strict=True):
                accepted = pred in allowed and conf >= threshold and root_ok
                rows.append(dict(axis=axis, fold=outer, seed=seed, mode=mode, case=case,
                                 system=features[case]['system'], family=TRUTH[annotations[case]['family']],
                                 guess=pred, predicted=pred if accepted else 'unknown', confidence=float(conf),
                                 root_ok=int(root_ok), allowed=' '.join(sorted(allowed))))
    assert len(rows) == sum(len(fold["val"]) for fold in folds.values()) * 3 * 2
    with (OUT/'T4_PREDICTIONS.csv').open('x',encoding='utf8',newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(f'{len(rows)} rows, CPU {process_time()-start:.2f} s')


if __name__ == '__main__':
    main()
