"""Calibrate early max-z using saved development scores and A1 targets only."""
import hashlib
import json
from pathlib import Path

import numpy as np

from run_prompt_c import OUT, base, gat, lock, temperature, threshold, coverage, ece, expit


def decisions(scores, labels, temp):
    probability = expit(np.asarray(scores) / temp)
    return {i: (float(max(p, 1-p)), bool((p >= .5) == y))
            for i, (p, y) in enumerate(zip(probability, labels, strict=True))}


def main():
    lock()
    target_file = Path('runs/rcaeval-v2/gnnp-v2/A1_TARGETS.jsonl')
    targets = {r['case']: r['targets'] for r in map(json.loads, target_file.read_text().splitlines())}
    records, release = [], {}
    for path in sorted(base.OUT.glob('BASE-rcaeval-impact-*.json')):
        doc = base.report.payload(path)
        previous = base.report.payload(OUT / path.name.replace('BASE-', 'CAL-', 1))
        if previous['base_sha256'] != gat.digest(path) or previous['fit_keys'] != doc['fit']:
            raise ValueError('Development score lineage differs')

        def collect(keys, logits):
            rows = {}
            for c, z in zip(keys, logits, strict=True):
                nodes = {node: i for i, node in enumerate(doc['node_ids'][c])}
                z = np.asarray(z)
                for target in targets[c]:
                    if target['early_normal']:
                        for h, y in enumerate(target['labels']):
                            if y is not None:
                                rows[c, target['node'], h] = (float(z[nodes[target['node']], h]), y)
            return rows

        fit = collect(doc['fit'], previous['fit_logits'])
        raw_val = [np.repeat(np.asarray(z)[:, None], 3, axis=1) - previous['offset']
                   for z in doc['max_z']]
        val = collect(doc['val'], raw_val)
        x, y = zip(*fit.values(), strict=True)
        vx, vy = zip(*val.values(), strict=True)
        t = temperature('impact', [x], [y])
        f, v, v0 = decisions(x, y, t), decisions(vx, vy, t), decisions(vx, vy, 1.)
        limit = threshold(f.values())
        records.append(dict(axis=doc['axis'], outer=doc['outer'], seed=doc['seed'], temperature=t,
                            threshold=limit, fit=coverage(f, limit), val=coverage(v, limit),
                            unique_val_cases=len({k[0] for k in val}),
                            ECE_before=ece(*zip(*v0.values())), ECE_after=ece(*zip(*v.values()))))
        if doc['seed'] == 1305:
            for k, row in fit.items():
                release.setdefault(k, (row[0] + previous['offset'], row[1]))

    freeze = base.report.payload(OUT / 'FREEZE.json')
    offset = freeze['pipeline']['impact']['offset']
    x, y = zip(*[(z - offset, y) for z, y in release.values()], strict=True)
    t = temperature('impact', [x], [y])
    rows = decisions(x, y, t)
    limit = threshold(rows.values())
    assert len(records) == 42
    base.write(OUT / 'IMPACT_PAIR_CALIBRATION.json', dict(
        records=records, target_sha256=hashlib.sha256(target_file.read_bytes()).hexdigest(),
        release=dict(unit='labeled early-normal service–horizon pair', temperature=t, threshold=limit,
                     offset=offset, calibration=coverage(rows, limit),
                     calibration_cases=len({k[0] for k in release}))))


if __name__ == '__main__':
    main()
