"""Inspect early, per-metric development telemetry for T4a."""
import csv
import json
import pickle
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import replay_rcaeval_blind_dev as replay
from run_prompt_g import CHANNELS, FAMILIES, TRUTH, guess, verify

OUT = Path('experiments/logrca-prompt-g2-20261210')
CACHE = Path('runs/rcaeval-v2/gnn-app/TEMPORAL_FEATURES.pkl')
TARGETS = Path('runs/rcaeval-v2/gnnp-v2/A1_TARGETS.jsonl')


def inputs():
    verify()
    with CACHE.open('rb') as stream:
        cases = pickle.load(stream)
    truth = {r['case']:r for r in map(json.loads,TARGETS.read_text(encoding='utf8').splitlines())}
    seal = replay.phase.pilot.common.manifest(replay.SOURCE)
    key = replay.phase.pilot.common.verified(replay.SOURCE, seal, 'scorer-key').read_bytes()
    return cases, truth, replay.observation_index(key, set(cases)), key


def group(metric):
    original = replay.kind(metric)
    if any(x in metric for x in ('network','packet','socket','tcp','retransmit','connection')):
        return 'connection'
    return {'error':'application','duration':'delay','network':'connection'}.get(original, original)


def metric_data(obs, case, nodes, key):
    path = pq.ParquetFile(obs.metrics)
    selected = {}
    index = dict.fromkeys(nodes)
    for col in path.schema_arrow.names:
        if col.startswith('time__'):
            break
        service, sep, metric = col.partition('_')
        if not sep:
            continue
        token = replay.opaque(key, f'{case}:{replay.canonical(obs.system, service)}')
        if token in index:
            selected[col] = (token, metric, service)
    table = path.read(columns=['time', *selected], use_threads=False)
    t = table['time'].to_numpy() - obs.injection
    early = (t >= 0) & (t < 60)
    # Restrict even the counter calculation to timestamps before the cutoff.
    before = t < 60
    t = t[before]
    early = early[before]
    anchor = (t >= -180) & (t < -60)
    result = defaultdict(dict)
    for col, (node, metric, display) in selected.items():
        try:
            v = table[col].to_numpy().astype(float)[before]
        except (ValueError,TypeError):
            continue
        if metric.endswith(('-total','_total')):
            dt = np.diff(t, prepend=np.nan)
            dv = np.diff(v, prepend=np.nan)
            v = np.divide(dv,dt,out=np.full_like(dv,np.nan),where=(dt>0)&(dv>=0))
        baseline = v[anchor]
        sample = v[early]
        clock = t[early]
        valid = np.isfinite(sample)
        if np.isfinite(baseline).sum() < 3 or not valid.any():
            continue
        med = float(np.nanmedian(baseline))
        scale = max(1.4826*np.nanmedian(np.abs(baseline-med)), .01*abs(med), 1e-9)
        signed = (sample[valid]-med)/scale
        abs_z = np.abs(signed)
        time = clock[valid]
        centered = time-time.mean()
        onset = time[abs_z>=3]
        stats = (float(abs_z.max()),float(abs_z.mean()),
                 float(np.dot(centered,signed)/np.dot(centered,centered)) if np.ptp(time)>0 else 0.,
                 float(onset[0]) if len(onset) else None, float(np.median(signed)))
        previous = result[node].get(metric)
        if previous is None or previous[0][0] < stats[0]:
            result[node][metric] = stats, display
    return dict(result), selected


def audit():
    cases, annotations, observed, key = inputs()
    counts = Counter()
    schema = defaultdict(Counter)
    availability = defaultdict(Counter)
    coverage = defaultdict(Counter)
    wins = Counter()
    caps = Counter()
    for case, row in cases.items():
        obs = observed[case]
        dataset = obs.metrics.parent.parent.parent.name.split('=',1)[1]
        k = dataset, obs.system
        root = annotations[case]['oracle']
        metrics, columns = metric_data(obs, case, [root], key)
        counts[k] += 1
        schema[k].update({metric for _,metric,_ in columns.values()})
        availability[k].update(metrics.get(root,{}).keys())
        raw = row['frames'][row['ids'].index(root)]
        for i,name in enumerate(CHANNELS):
            values = raw[:,i]
            if np.isfinite(values).any():
                coverage[k][name] += 1
            if (values == 30).any():
                caps[k,name] += 1
        wins[k,TRUTH[annotations[case]['family']],guess(raw)[0]] += 1
    OUT.mkdir(exist_ok=True)
    with (OUT/'METRIC_INVENTORY.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(('dataset','system','metric','old_channel','g2_group','cases_with_column','cases_with_usable_series','n_cases'))
        for k,c in sorted(schema.items()):
            for name,n in sorted(c.items()):
                w.writerow((*k,name,replay.kind(name),group(name),n,availability[k][name],counts[k]))
    with (OUT/'CHANNEL_AUDIT.json').open('w',encoding='utf8') as f:
        json.dump(dict(availability=[[*k,counts[k],coverage[k],{c:caps[k,c] for c in CHANNELS}] for k in sorted(counts)],
                       wins=[[*k,n] for k,n in sorted(wins.items())]), f,indent=2)


if __name__ == '__main__':
    audit()
