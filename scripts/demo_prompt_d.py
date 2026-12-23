"""Export labeled-scope demo inputs and benchmark the live CPU entry point."""
from collections import deque
import json
from time import perf_counter

import numpy as np

from logrca import prompt_d as app
from refit_prompt_d_dense import dev_data


def snapshot(case, row):
    names = row['ids']
    old = app.ROOT / 'runs/rcaeval-v2/gnn-app/demo' / f'{case}.input.json'
    if old.exists():
        names = [n['name'] for n in json.loads(old.read_bytes())['nodes']]
    else:
        names = [f'svc-{i+1:03}' for i in range(len(names))]
    return dict(case=case, names=names, edges=row['edges'], fault=[x[:, :-3].tolist() for x in row['fault']],
                root=row['root'][:, :-3].tolist(), old_root=row['old_root'].tolist(), max_z=row['max_z'].tolist())


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n', encoding='utf-8')


def multi_layer(row, root, target):
    graph = {}
    for a, b in row['edges']:
        graph.setdefault(a, []).append(b)
    depth = {root: 0}
    todo = deque([root])
    while todo:
        u = todo.popleft()
        for v in graph.get(u, []):
            if v not in depth:
                depth[v] = depth[u]+1
                todo.append(v)
    return {depth[i] for i in np.flatnonzero((target == 1).any(axis=1)) if i in depth and depth[i] > 0}


def main():
    app.engine()
    data, ids, root, target = dev_data()
    candidates = [k for k in ids if len(multi_layer(data[k], root[k], target[k]['target'])) >= 2]
    if not candidates:
        raise ValueError('No development ca has newly affected services at multiple directed depths')
    demo = app.ROOT / 'runs/rcaeval-v2/gnn-app/demo'
    index, snapshots = [], []
    seen = set()

    def add(case, label):
        doc = snapshot(case, data[case])
        index.append(dict(id=case, label=label, split='development – kiểm định chéo', system=data[case]['system']))
        snapshots.append(doc)
        seen.add(case)

    existing = [p.name.split('.')[0] for p in sorted(demo.glob('*.input.json'))]
    multi = next((k for k in candidates if k in existing), candidates[0])
    for k in list(dict.fromkeys(existing + candidates + ids[:24])):
        if k == multi:
            continue
        result = app.analyze(snapshot(k, data[k]), 'dense')
        assert all(s.get('status') != 'degraded' for s in result['stages'].values()), result['stages']
        if result['stages']['root']['abstain'] or any(r['abstain'] for r in result['stages']['impact']['rows']):
            add(k, f"{data[k]['system']} · Dense từ chối theo ngưỡng")
            index[-1]['method'] = 'dense'
            break
    if not seen:
        k = next(k for k in existing if k != multi and any(
            row['abstain'] for row in app.analyze(snapshot(k, data[k]))['stages']['role']['rows']))
        add(k, f"{data[k]['system']} · Resolver từ chối vai trò")
    add(multi, f"{data[multi]['system']} · Ảnh hưởng nhiều tầng")
    for k in existing:
        if k not in seen and len(index) < 4:
            add(k, f"{data[k]['system']} · {k[:8]}")
    app.FIXTURES.mkdir(exist_ok=True)
    for doc in snapshots:
        dump(app.FIXTURES / f"{doc['case']}.json", doc)
    dump(app.FIXTURES / 'index.json', index)

    runs = []
    largest = snapshot(max(ids, key=lambda k: len(data[k]['ids'])), data[max(ids, key=lambda k: len(data[k]['ids']))])
    n = len(largest['names'])
    for size in (n, app.MAX_NODES):
        doc = dict(largest)
        if size > n:
            take = np.arange(size) % n
            doc.update(names=[f'bench-{i}' for i in range(size)], edges=largest['edges']+[[i-1,i] for i in range(n,size)],
                       root=np.asarray(largest['root'])[take].tolist(), old_root=np.asarray(largest['old_root'])[take].tolist(),
                       max_z=np.asarray(largest['max_z'])[take].tolist(), fault=np.asarray(largest['fault'])[:,take].tolist())
        snapshots.append(doc)
    for doc in snapshots:
        for method in ('p1','dense'):
            times = []
            for _ in range(3):
                start = perf_counter()
                result = app.analyze(doc, method)
                times.append(perf_counter()-start)
                assert all(s.get('status') != 'degraded' for s in result['stages'].values()), result['stages']
            runs.append(dict(case=doc['case'], method=method, nodes=len(doc['names']), edges=len(doc['edges']), seconds=times))
    dump(app.FREEZE.parent / 'PROMPT_D_PERF.json', runs)


if __name__ == '__main__':
    main()
