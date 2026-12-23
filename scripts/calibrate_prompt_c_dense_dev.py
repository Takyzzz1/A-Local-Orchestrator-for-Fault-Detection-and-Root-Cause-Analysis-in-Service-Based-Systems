"""Evaluate P3-Dense calibration on saved development artifacts."""
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
import torch

from calibrate_prompt_c_impact_pairs import decisions
from run_prompt_c import OUT, base, fusion, gat, lock, units, temperature, threshold, coverage, ece


def load_saved(path):
    doc = base.report.payload(path)
    source = Path(doc['source']['path'])
    if gat.digest(source) != doc['source']['sha256']:
        raise ValueError('Prompt A encoder checksum differs')
    aux = base.report.payload(source)
    base.report.same_scope(doc, *base.expected_scope(doc))
    rows = {}
    for a, b in zip(doc['oof'], aux['oof'], strict=True):
        if any(a[k] != b[k] for k in ('keys', 'train', 'predict')) or set(a['train']) & set(a['predict']):
            raise ValueError('Source logit scope differs')
        block = fusion.as_rows(a['logits'], a['keys'])
        if doc['task'] == 'impact':
            for k, z in zip(a['keys'], b['max_z'], strict=True):
                block[k]['max_z'] = np.asarray(z)
        if rows.keys() & block.keys():
            raise ValueError('Repeated development OOF keys')
        rows.update(block)
    if rows.keys() != set(doc['fit']):
        raise ValueError('Incomplete development OOF keys')
    return doc, rows


def run(path, annotation):
    doc, fit = load_saved(path)
    task = doc['task']
    marker = base.report.payload(fusion.OUT / path.name.replace('BASE-', 'FUSION-', 1))
    if marker['source_sha256'] != gat.digest(path) or marker['keys'] != doc['keys']:
        raise ValueError('Prompt B lineage differs')
    partner = None
    if marker['partner'] is not None:
        peer, partner = load_saved(path.with_name(path.name.replace(f'-{task}-', f"-{marker['partner']}-", 1)))
        assert fusion.alignment(doc, peer)

    def labels(case):
        ids = doc['node_ids'][case]
        row = annotation[case]
        if task == 'root':
            return ids.index(row['oracle'])
        y = np.full((len(ids), 3), -1)
        index = {name: i for i, name in enumerate(ids)}
        for target in row['targets']:
            if target['early_normal']:
                y[index[target['node']]] = [v if v is not None else -1 for v in target['labels']]
        return y

    def measure(keys, logits, t):
        y = [labels(k) for k in keys]
        if task == 'root':
            return units(task, keys, logits, y, t)
        a, b = base_values(logits, y)
        pairs = decisions(a, b, t)
        confidence, hits = zip(*pairs.values(), strict=True)
        return pairs, confidence, hits

    output = {}
    for block in doc['oof']:
        ids = block['predict']
        groups = [(annotation[c]['system'], annotation[c]['family']) for c in ids]
        for a, b in GroupKFold(2).split(ids, groups=[':'.join(g) for g in groups]):
            fit_keys, val_keys = [ids[i] for i in a], [ids[i] for i in b]
            assert not ((set(fit_keys) | set(val_keys)) & set(block['train']) or set(val_keys) & output.keys())
            x, v = (fusion.design_rows(fit, k, 'real', partner) for k in (fit_keys, val_keys))
            pred = fusion.fit_p3(doc, x, v, fit_keys, val_keys, [labels(k) for k in fit_keys], 'real', 'dense')
            output.update(zip(val_keys, pred, strict=True))
    keys = doc['fit']
    x = [output[k] for k in keys]
    t = temperature(task, x, [labels(k) for k in keys])
    rows, *_ = measure(keys, x, t)
    limit = threshold(rows.values())
    val = doc['keys']
    z = marker['logits']['P3-dense/real']
    v, p, h = measure(val, z, t)
    _, p0, h0 = measure(val, z, 1.)
    return dict(task=task, axis=doc['axis'], outer=doc['outer'], seed=doc['seed'], temperature=t,
                threshold=limit, fit=coverage(rows, limit), val=coverage(v, limit),
                ECE_before=ece(p0, h0), ECE_after=ece(p, h), n_ece=len(h))


def base_values(logits, y):
    raw, truth = np.concatenate(logits), np.concatenate(y)
    return raw[truth >= 0], truth[truth >= 0]


def main():
    lock()
    torch.set_num_threads(2)
    source = Path('runs/rcaeval-v2/gnnp-v2/A1_TARGETS.jsonl')
    annotation = {r['case']: r for r in map(json.loads, source.read_text().splitlines())}
    for task in ('root', 'impact'):
        out = OUT / f'P3-DENSE-DEV-{task}.json'
        paths = sorted(base.OUT.glob(f'BASE-rcaeval-{task}-*.json'))
        assert len(paths) == 42
        records = []
        for p in paths:
            records.append(run(p, annotation))
            print(p.name, flush=True)
        base.write(out, dict(method='P3-dense/real', role='comparison', release='not frozen', records=records))


if __name__ == '__main__':
    main()
