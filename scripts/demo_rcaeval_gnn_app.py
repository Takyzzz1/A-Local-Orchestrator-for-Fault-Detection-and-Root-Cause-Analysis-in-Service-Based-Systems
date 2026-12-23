"""Refresh the five existing dev examples using the frozen historical GNN2."""
import json
from collections import defaultdict

import numpy as np
import torch

import gnn_app_telemetry as telemetry
import logrca_gnn as runtime
import replay_rcaeval_blind_dev as blind
from prepare_rcaeval_phase1 import opaque


def dump(path, obj):
    with path.open('w', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)


def main():
    torch.set_num_threads(1)
    out = telemetry.OUT
    demo = out / 'demo'
    cache = telemetry.cache()
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    key = blind.phase.pilot.common.verified(blind.SOURCE, seal, 'scorer-key').read_bytes()
    aliases = defaultdict(set)
    for file, column in (('ALIASES.csv', 'canonical'), ('ROLES.csv', 'service')):
        for row in blind.rows(blind.phase.pilot.common.verified(blind.SOURCE, seal, file)):
            aliases[row['system']].add(row[column])
    for row in blind.rows(blind.BASE / 'documented-edges.csv'):
        aliases[row['system']].update((row['src'], row['dst']))
    cases = sorted(demo.glob('*.input.json'))
    selected = []
    for path in cases:
        case = path.name.removesuffix('.input.json')
        old = blind.read(demo / f'{case}.json')
        selected.append((old['fold'], case))
    if len(selected) != 5:
        raise ValueError('Expected the five existing demo inputs')
    observations = blind.observation_index(key, {case for _, case in selected})
    data = []
    for fold, c in selected:
        rec = cache[c]
        system = rec['system']
        known = {opaque(key, f'{c}:{n}'): n for n in aliases.get(system, [])}
        view = blind.read(blind.phase.pilot.common.verified(blind.SOURCE, seal, f'inputs/{c}.json'))
        channels = {opaque(key, f'{c}:{name}'): values
                    for name, values in blind.uncapped_channels(observations[c]).items()}
        frames = np.asarray([channels.get(n, np.full((2, 7), np.nan)) for n in rec['ids']])
        if not np.allclose(np.minimum(frames, 30), rec['frames'], equal_nan=True):
            raise ValueError(f'Uncapped demo frames disagree with source: {c}')
        bundle = dict(case=c, nodes=[dict(name=known.get(n, f'svc-{i+1:03}')) for i,n in enumerate(rec['ids'])],
                      edges=rec['edges'], anchor=rec['anchor'].tolist(), frames_30=frames.tolist(),
                      frames_15=[n['frames']['15'] for n in view['nodes']])
        bundle['anchor'] = np.where(np.isfinite(rec['anchor']), rec['anchor'], None).tolist()
        bundle['frames_30'] = np.where(np.isfinite(frames), frames, None).tolist()
        dump(demo / f'{c}.input.json', bundle)
        result = runtime.run(bundle, out, fold)
        result['demo'] = dict(system=system)
        dump(demo / f'{c}.json', result)
        data.append(result)
    with (demo / 'cases.js').open('w', encoding='utf-8') as stream:
        stream.write('window.LOGRCA_CASES = ' + json.dumps(data, ensure_ascii=False, allow_nan=False) + ';\n')
    dump(demo / 'CHECKS.json', dict(cpu_seconds=[r['cpu_seconds'] for r in data],
                                  cpu_seconds_with_load=[r['cpu_seconds_with_load'] for r in data]))



if __name__ == '__main__':
    main()
