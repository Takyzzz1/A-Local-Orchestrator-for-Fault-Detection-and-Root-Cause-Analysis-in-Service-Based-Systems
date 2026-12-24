"""Run the LogRCA GATv2 application on a label-free telemetry feature bundle."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import gnn_app_models as app
from gnn_app_actions import ActionRanker
from gnn_app_telemetry import encode
from name_v2_candidates import rule
from predict_frozen_rcaeval import rank
from run_rcaeval_phase_a_followup import CHANNELS
from train_rcaeval_gnnp_v2 import features as rooted


ACTIONS = ('investigate_further', 'restart', 'scale_out', 'rollback', 'limit_traffic')


def load(path, task):
    weights = torch.load(path, map_location='cpu', weights_only=True)
    model = app.AppModel(task, weights['width'], weights.get('classes', 3 if task == 'impact' else 1))
    model.load_state_dict(weights['state'])
    return model.eval(), weights


def summarize_attention(model, graph, condition, seed):
    d = app.make_data(graph, condition, seed)
    h = model.encoder.stem(model.adapter(d.x))
    weights = defaultdict(list)
    for conv, norm in zip(model.encoder.conv, model.encoder.norm, strict=True):
        z, (edge, attention) = conv(h, d.edge_index, return_attention_weights=True)
        h = h + torch.nn.functional.gelu(norm(z))
        for (src, dst), value in zip(edge.T.tolist(), attention.mean(dim=1).tolist(), strict=True):
            if src != dst:
                weights[src, dst].append(value)
    return {pair: float(np.mean(v)) for pair, v in weights.items()}


def explain(weights, z, root, cutoff=4):
    children = defaultdict(list)
    for (src, dst), score in weights.items():
        children[src].append((dst, score))
    paths = []

    def visit(path, score):
        if path[-1] == root and len(path) > 1:
            paths.append(dict(path=list(path), attention=score, abnormal_nodes=sum(bool(z[i] >= 3) for i in path)))
        elif len(path) <= cutoff:
            for node, weight in children[path[-1]]:
                if node not in path:
                    visit((*path, node), score + weight)

    for node in np.flatnonzero(z >= 3):
        if node != root:
            visit((int(node),), 0.)
    return sorted(paths, key=lambda item: (-item['attention'], item['path']))[:3]


def historical_scores(model_dir, fold, case, edges, anchor, frames):
    base = model_dir.parent / 'gnn12-phaseA'
    manifest = base / 'FROZEN_PIPELINE.json'
    expected = manifest.with_suffix('.sha256').read_text().split()[0]
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected:
        raise ValueError('Historical GNN2 manifest checksum mismatch')
    path = base / 'frozen-pipeline' / 'models' / fold
    checkpoint = path / 'gnn2-gatv2-real.pt'
    relative = checkpoint.relative_to(base.parent).as_posix()
    expected = json.loads(manifest.read_bytes())['files'][f'runs/rcaeval-v2/{relative}']
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
        raise ValueError('Historical GNN2 checkpoint checksum mismatch')
    return rank(path, 'GATv2_real', case=case, edges=edges, anchor=anchor, frames=np.minimum(frames, 30.))


def neighborhood(edges, root, hops=2):
    adjacent = defaultdict(set)
    for u, v in edges:
        adjacent[u].add(v)
        adjacent[v].add(u)
    distance = {root: 0}
    frontier = {root}
    for step in range(1, hops + 1):
        frontier = set().union(*(adjacent[n] for n in frontier)) - distance.keys()
        distance.update(dict.fromkeys(frontier, step))
    return dict(root=root, max_hops=hops,
                nodes=[dict(node=n, distance=distance[n]) for n in sorted(distance)],
                edges=[dict(source=u, target=v) for u, v in edges if u in distance and v in distance])


def top_metrics(frames):
    strongest = np.max(np.where(np.isfinite(frames), frames, -np.inf), axis=0)
    order = np.argsort(-strongest, kind='stable')
    return [dict(metric=CHANNELS[i], z_score=float(strongest[i]))
            for i in order[:3] if np.isfinite(strongest[i])]


def prepare(bundle):
    if set(bundle) - {'case', 'nodes', 'edges', 'anchor', 'frames_30', 'frames_15', 'role_features'}:
        raise ValueError('Bundle contains fields outside the label-free input schema')
    catalog_fields = {'name', 'image', 'port', 'env', 'depends_on', 'links'}
    if any(set(node) - catalog_fields for node in bundle['nodes']):
        raise ValueError('Service metadata must contain only catalog and manifest fields')
    names = [n['name'] for n in bundle['nodes']]
    if len(set(names)) != len(names) or not names:
        raise ValueError('Invalid service catalog')
    edges = sorted(set(map(tuple, bundle['edges'])))
    if any(min(pair) < 0 or max(pair) >= len(names) for pair in edges):
        raise ValueError('Edge outside the service catalog')
    f30 = np.asarray(bundle['frames_30'], dtype=float)
    f15 = np.asarray(bundle['frames_15'], dtype=float)
    anchor = np.asarray(bundle['anchor'], dtype=float)
    if f30.shape != (len(names), 2, 7) or f15.shape != (len(names), 4, 7) or anchor.shape != (len(names), 7):
        raise ValueError('Unexpected window dimensions')
    x = encode(anchor, np.minimum(f30, 30.), np.minimum(f15, 30.))
    z = np.max(np.where(np.isfinite(f30), f30, -1.), axis=(1, 2))
    return names, edges, x, z, anchor, f30


def negative_threshold(negatives, allowed):
    ordered = sorted(negatives, reverse=True)
    if not ordered:
        raise ValueError('At least one normal telemetry window is required')
    return float(np.nextafter(ordered[len(ordered)*allowed//100], np.inf))


def detection_threshold(model_dir, fold, far_level, override, calibration_file=None):
    if override is not None:
        if calibration_file is not None:
            raise ValueError('Choose either a calibrated file or a direct threshold')
        if not 0 <= override <= 1:
            raise ValueError('Fault threshold must be between 0 and 1')
        return override
    path = calibration_file or model_dir / 'improve' / 'GNN1_THRESHOLDS.json'
    settings = json.loads(path.read_bytes())[fold]
    checkpoint = model_dir / 'gnn1' / f'{fold}.pt'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != settings['checkpoint_sha256']:
        raise ValueError('GNN1 calibration checkpoint checksum mismatch')
    return settings['thresholds'][str(far_level)]


@torch.inference_mode()
def run(bundle, model_dir, fold, role_system=None, *, far_level=5, fault_threshold=None, calibration_file=None):
    now = perf_counter()
    names, edges, x, z, anchor, frames = prepare(bundle)
    case = bundle['case']
    decision_threshold = detection_threshold(model_dir, fold, far_level, fault_threshold, calibration_file)
    fault_model, _ = load(model_dir / 'gnn1' / f'{fold}.pt', 'fault')
    impact_model, _ = load(model_dir / 'gnnp' / f'{fold}.pt', 'impact')
    feat = app.Features(case, x, edges)
    with_models = perf_counter()
    roles = [rule(dict(node, **{key: node.get(key, []) for key in ('image', 'port', 'env', 'depends_on', 'links')}))
             for node in bundle['nodes']]
    if role_system and 'role_features' in bundle:
        m, cfg = load(model_dir / 'gnn0' / f'{role_system}.pt', 'role')
        p = app.predict(m, [app.Features(case, np.asarray(bundle['role_features'], dtype=np.float32), edges)])[0]
        for r, scores in zip(roles, p, strict=True):
            idx = int(np.argmax(scores))
            if r['tier'] in ('T4', 'unknown') and scores[idx] >= cfg['threshold']:
                r['gnn0_suggestion'] = cfg['parent'][idx]
    alert = app.predict(fault_model, [feat])[0]
    scores = historical_scores(model_dir, fold, case, edges, anchor, frames)
    order = np.argsort(-scores, kind='stable')
    root = int(order[0])
    impact = app.Features(case, rooted(dict(ids=names, edges=edges, x=x), root), edges)
    future = app.predict(impact_model, [impact])[0]
    # Untrained GNN3 never presents arbitrary random scores as recommendations.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1305)
        ranker = ActionRanker(x.shape[1], len(ACTIONS), 2).eval()
    action = torch.arange(len(ACTIONS))
    d = app.make_data(feat, 'real', 1305)
    edge = torch.cat([d.edge_index, d.edge_index.flip(0)], dim=1)
    attr = torch.eye(2).repeat_interleave(d.edge_index.shape[1], dim=0)
    ranker(d.x, edge, attr, root, action, torch.full_like(action, root), torch.ones(len(action), dtype=torch.bool))
    return dict(case=case, fold=fold, services=[dict(name=n, role=r, early_z=float(a), impact=p.tolist(), top_metrics=top_metrics(frame))
                for n, r, a, p, frame in zip(names, roles, z, future, frames, strict=True)], fault_probability=alert,
                detected=alert >= decision_threshold, fault_threshold=decision_threshold,
                fault_far_target=None if fault_threshold is not None else far_level / 100,
                roots=[dict(node=int(i), name=names[i], score=float(scores[i]), top_metrics=top_metrics(frames[i])) for i in order[:5]],
                root_model='frozen-historical-gatv2-60ep', subgraph=neighborhood(edges, root),
                action=dict(status='thử nghiệm, chưa đánh giá', suggestions=[dict(kind='investigate_further', target=names[root])]),
                cpu_seconds=perf_counter()-with_models, cpu_seconds_with_load=perf_counter()-now)


def calibrate_cli(argv):
    parser = argparse.ArgumentParser(description='Calibrate GNN1 from known normal target-system windows.')
    parser.add_argument('windows', type=Path)
    parser.add_argument('--fold', required=True)
    parser.add_argument('--model-dir', type=Path, default=Path('runs/rcaeval-v2/gnn-app'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    checkpoint = args.model_dir / 'gnn1' / f'{args.fold}.pt'
    app.verify_manifest(checkpoint.parent, 'CHECKPOINTS.sha256')
    windows = json.loads(args.windows.read_bytes())
    if not isinstance(windows,list) or not windows:
        parser.error('Windows must be a nonempty JSON array of normal telemetry bundles')
    items = []
    for bundle in windows:
        _,edges,x,_,_,_ = prepare(bundle)
        items.append(app.Features(bundle['case'],x,edges))
    if len({item.case for item in items}) != len(items):
        parser.error('Each normal window needs a unique case ID')
    model,_ = load(checkpoint,'fault')
    scores = app.predict(model,items)
    thresholds = {str(level):negative_threshold(scores,level) for level in (5,1)}
    result = {args.fold:dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                            thresholds=thresholds,calibration_n=len(scores),
                            calibration_far={k:sum(p>=t for p in scores)/len(scores) for k,t in thresholds.items()})}
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='calibrate':
        calibrate_cli(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('telemetry', type=Path)
    parser.add_argument('--fold', required=True)
    parser.add_argument('--model-dir', type=Path, default=Path('runs/rcaeval-v2/gnn-app'))
    parser.add_argument('--role-system', choices=('OB', 'SS', 'TT'))
    threshold_args = parser.add_mutually_exclusive_group()
    threshold_args.add_argument('--far-target', type=int, choices=(5, 1), default=5)
    threshold_args.add_argument('--fault-threshold', type=float)
    parser.add_argument('--calibration-file', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for stage in ('gnn1', 'gnnp', *(['gnn0'] if args.role_system else [])):
        app.verify_manifest(args.model_dir / stage, 'CHECKPOINTS.sha256')
    bundle = json.loads(args.telemetry.read_text(encoding='utf-8'))
    result = run(bundle, args.model_dir, args.fold, args.role_system,
                 far_level=args.far_target, fault_threshold=args.fault_threshold, calibration_file=args.calibration_file)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == '__main__':
    main()
