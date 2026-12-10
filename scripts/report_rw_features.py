"""Summarize completed development folds without treating partial runs as complete."""
import csv
import json
from collections import Counter, defaultdict

import numpy as np

import evaluate_rcaeval_rw_features as exp


SEEDS = exp.app.SEEDS
BASE = exp.blind.BASE


def records(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


def source_baselines():
    rows = records(BASE / 'holdout-final/REFIT_DEV_PREDICTIONS.jsonl')
    return {(r['axis'], r['outer'], r['case']): r for r in rows}


def comparison(candidate, control, reference, expected):
    """Require exact scope for the paired test and both registered edge controls."""
    if not all(set(scores) == expected for scores in (*candidate.values(), *control.values())):
        return dict(status='INCOMPLETE')
    if not expected or not expected <= set(reference):
        return dict(status='BLOCKED', reason='missing registered reference on aligned folds')
    folds = sorted(expected)
    true = np.asarray([[candidate[seed][fold] for fold in folds] for seed in SEEDS])
    shuffled = np.asarray([[control['shuffled', seed][fold] for fold in folds] for seed in SEEDS])
    no_edges = np.asarray([[control['edge_free', seed][fold] for fold in folds] for seed in SEEDS])
    ref = np.asarray([reference[fold] for fold in folds])
    gains = true.mean(axis=0) - ref
    gain = float(gains.mean())
    ci = exp.bootstrap(gains)
    worst = ref == ref.min()
    passes = dict(positive_ci=ci[0] > 0,
                  shuffled_loses_half=gain > 0 and float((true-shuffled).mean()) >= gain/2,
                  edge_free_loses_half=gain > 0 and float((true-no_edges).mean()) >= gain/2,
                  weakest_does_not_decline=bool((gains[worst] >= 0).all()))
    return dict(status='PASS' if all(passes.values()) else 'FAIL', n_folds=len(folds), mean=float(true.mean()),
                ci=ci, delta=gain, sd_seed=float(true.mean(axis=1).std(ddof=1)),
                reference=float(ref.mean()), shuffled=float(shuffled.mean()),
                edge_free=float(no_edges.mean()), paired_wins=int((gains > 0).sum()),
                weakest_delta=float(gains[worst].min()), checks=passes)


def main():
    exp.lock()
    folds = exp.blind.read(exp.blind.PHASE / 'SPLITS.json')['folds']
    expected = {(f['axis'], f['outer']): set(f['val']) for f in folds}
    overlap = {}
    for axis in sorted({axis for axis, _ in expected}):
        count = Counter(c for (a, _), cases in expected.items() if a == axis for c in cases)
        overlap[axis] = dict(val_appearances=sum(count.values()), unique_cases=len(count),
                             cases_in_multiple_validation_folds=sum(n > 1 for n in count.values()),
                             max_repetitions=max(count.values()))
    paths = [exp.OUT / f'{task}-{axis}-{outer}-RESULTS.json'
             for task in ('root', 'impact', 'fault') for axis, outer in expected]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f'Incomplete development folds ({len(missing)}): {", ".join(missing)}')
    reference = source_baselines()
    e = exp.temporal_data()
    exp.init(e)
    references = defaultdict(dict)
    details, selected = [], []
    for path in paths:
        doc = exp.blind.read(path)
        task = path.name.split('-', 1)[0]
        axis, outer = doc['axis'], doc['outer']
        selected.append(dict(task=task, axis=axis, outer=outer, k=doc['k'], alpha=doc['alpha'],
                             expected_walk=doc['expected_walk']))
        if task == 'root':
            scores = []
            for c in sorted(expected[axis, outer]):
                row = reference[axis, outer, c]
                assert row['ids'] == e['data'][c]['ids'], (axis, outer, c)
                scores.append(exp.blind.phase.ranks(np.asarray(row['RF_full']), e['roots'][c])[0])
            references[task][axis, outer] = np.mean(scores)
        if task == 'impact':
            cases = sorted(expected[axis, outer])
            maximum = [np.repeat(e['data'][c]['max_z'][:, None], 3, axis=1) for c in cases]
            score = exp.scores('impact', cases, maximum)['primary']
            if score is not None:
                references[task][axis, outer] = score
        for row in doc['rows']:
            horizons = row.pop('by_horizon', None)
            common = dict(task=task, axis=axis, outer=outer, **row)
            details.append(common)
            for i, h in enumerate(horizons or []):
                details.append({**common, 'horizon': i//2+1, 'subset': ('all', 'new')[i%2], **h})
    gates = {}
    for task in ('root', 'impact', 'fault'):
        for axis in sorted({a for a, _ in expected}):
            scope = {(a, o) for a, o in expected if a == axis}
            for mode in exp.FAMILIES:
                by = defaultdict(dict)
                for r in details:
                    if (r['task'],r['model'],r['system'],r['mode'],r['axis']) != (task, 'GATv2', 'all', mode, axis):
                        continue
                    if 'horizon' not in r and r['primary'] is not None:
                        by[r['condition'],r['seed']][axis,r['outer']] = r['primary']
                comparable = scope & set(references[task]) if task == 'impact' else scope
                candidate = {seed: {k: v for k, v in by['real', seed].items() if k in comparable}
                             for seed in SEEDS}
                controls = {(condition, seed): {k: v for k, v in by[condition, seed].items() if k in comparable}
                            for condition in ('shuffled', 'edge_free') for seed in SEEDS}
                gates[f'{task}/{axis}/{mode}'] = comparison(candidate, controls, references[task], comparable)
    for system in ('OB', 'SS', 'TT'):
        doc = exp.blind.read(exp.OUT / f'GNN0-{system}-RESULTS.json')
        selected.append(dict(task='GNN0', axis='system', outer=system, k=doc['k'],
                             alpha=doc['alpha'], expected_walk=doc['expected_walk']))
        details.extend(dict(task='GNN0', axis='system', outer=system, system=system, **row)
                       for row in doc['scores'])
        references['GNN0'][system] = doc['rf_strict']
    for mode in exp.FAMILIES:
        by = defaultdict(dict)
        for r in details:
            if (r['task'], r['model'], r['mode']) == ('GNN0', 'GATv2', mode):
                by[r['condition'], r['seed']][r['system']] = r['l1']
        gates[f'GNN0/system/{mode}'] = comparison(
            {seed: by['real', seed] for seed in SEEDS},
            {(condition, seed): by[condition, seed] for condition in ('shuffled', 'edge_free') for seed in SEEDS},
            references['GNN0'], set(references['GNN0']))
    corpus_expected = {r['family'] for r in exp.blind.rows(BASE/'depth-audit/CASES.csv')
                       if r['corpus'] == 'Corpus B'}
    by = defaultdict(dict)
    for family in sorted(corpus_expected):
        for task in ('fault', 'root', 'impact'):
            doc = exp.blind.read(exp.OUT / f'corpus-b-{family}-{task}-RESULTS.json')
            selected.append(dict(task=f'Corpus B {task}', axis='family', outer=family, k=doc['k'],
                                 alpha=doc['alpha'], expected_walk=doc['expected_walk']))
            for row in doc['rows']:
                key = row['condition'], row['mode'], row['seed']
                if task == 'fault' and row['model'] == 'GATv2':
                    by[key][family] = row['primary']
                details.append(dict(task=f'Corpus B {task}', axis='family', outer=family, system='sandbox',
                                    cases=len(doc['val']), **{k: v for k, v in row.items() if k != 'scores'}))
            if task == 'fault':
                references['Corpus B fault'][family] = doc['probe_auc']
    for mode in exp.FAMILIES:
        gates[f'Corpus B fault/family/{mode}'] = comparison(
            {seed: by['real', mode, seed] for seed in SEEDS},
            {(condition, seed): by[condition, mode, seed]
             for condition in ('shuffled', 'edge_free') for seed in SEEDS},
            references['Corpus B fault'], corpus_expected)
    for name, table in (('STEP1_FOLDS.csv', details), ('STEP1_SELECTED.csv', selected)):
        headers = list(dict.fromkeys(k for row in table for k in row))
        with (exp.OUT / name).open('x', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, headers)
            writer.writeheader()
            writer.writerows(table)
    exp.write('STEP1_GATES.json', gates)
    exp.write('STEP1_SCOPE.json', overlap)


if __name__ == '__main__':
    main()
