"""Check attention path coverage without selecting a new set of demo cases."""
from collections import Counter
import json

import torch

import gnn_app_models as app
import gnn_app_telemetry as telemetry
import logrca_gnn as runtime
import replay_rcaeval_blind_dev as blind


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    out = telemetry.OUT
    app.verify_manifest(out / 'gnn2', 'CHECKPOINTS.sha256')
    data = telemetry.cache()
    hashes = blind.read(out / 'gnn2' / 'PREDICTIONS_SHA256.json')
    counts = Counter()
    examples = {}
    for split in blind.read(blind.PHASE / 'SPLITS.json')['folds']:
        if split['axis'] != 'system':
            continue
        fold = f"{split['axis']}-{split['outer']}"
        path = out / 'gnn2' / f'{fold}.pred.json'
        assert blind.digest(path) == hashes[path.name]
        roots = blind.read(path)['selection']['validation']
        model, ctx = runtime.load(out / 'gnn2' / f'{fold}.pt', 'root')
        for case in sorted(roots):
            r = data[case]
            root = roots[case]
            g = app.Features(case, r['root'], r['edges'])
            counts['cases'] += 1
            if not g.edges:
                counts['no_edges'] += 1
                continue
            explained = {}
            for k in ('real', 'shuffled'):
                weights = runtime.summarize_attention(model, g, k, ctx['seed'])
                paths = runtime.explain(weights, r['max_z'], root)
                counts[f'{k}_with_path'] += bool(paths)
                counts[f'{k}_paths'] += len(paths)
                counts[f'{k}_abnormal_nodes'] += sum(item['abnormal_nodes'] for item in paths)
                explained[k] = paths
            if explained['real'] and 'first_real' not in examples:
                examples['first_real'] = dict(case=case, fold=fold, predicted_root=root, paths=explained)
    with (out / 'gnn2' / 'ATTENTION_COVERAGE_HISTORICAL.json').open('x', encoding='utf-8') as f:
        json.dump(dict(counts=counts, examples=examples), f, indent=2)


if __name__ == '__main__':
    main()
