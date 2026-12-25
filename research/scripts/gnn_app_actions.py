"""Untrained GNN3 action-ranking scaffold and a simulation-only functional check."""
import argparse
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv


class ActionRanker(nn.Module):
    def __init__(self, node_width, num_actions, edge_width):
        super().__init__()
        self.stem = nn.Linear(node_width, 16)
        self.convs = nn.ModuleList(GATv2Conv(16, 16, edge_dim=edge_width, fill_value=0.0) for _ in range(2))
        self.action = nn.Embedding(num_actions, 8)
        self.readout = nn.Sequential(nn.Linear(16 * 3 + 8, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, nodes, edges, edge_features, root, action, target, eligible):
        h = self.stem(nodes)
        for conv in self.convs:
            h = h + torch.nn.functional.gelu(conv(h, edges, edge_features))
        combined = torch.cat((h[target], h[root].expand(len(target), -1), h.mean(0).expand(len(target), -1), self.action(action)), dim=1)
        scores = self.readout(combined).squeeze(-1)
        return scores.masked_fill(~eligible, -torch.inf)


def smoke(data, out):
    import pyarrow.parquet as pq

    spec = Path('runs/rcaeval-v2/gnn-app/PREREG_GNN3.md')
    assert subprocess.check_output(['git', 'show', f'HEAD:{spec.as_posix()}']) == spec.read_bytes()
    torch.set_num_threads(1)
    features = pq.read_table(data / 'action-features.parquet', columns=['incident_id', 'target_entity_id', 'before_median']).to_pylist()
    source = pq.read_table(data / 'action-candidates.parquet', columns=['incident_id', 'target_entity_id', 'action_type']).to_pylist()
    candidates = defaultdict(list)
    for r in source:
        candidates[r['incident_id']].append((r['action_type'], r['target_entity_id']))
    action_map = {action: i for i, action in enumerate(sorted({r['action_type'] for r in source}))}
    assert len(features) == 105 and len(candidates) == 105
    assert {r['incident_id'] for r in features} == set(candidates)
    checks = []
    for seed in (1305, 1306, 1307):
        torch.manual_seed(seed)
        model = ActionRanker(2, len(action_map), 2)
        for row in features:
            case, entity = row['incident_id'], row['target_entity_id']
            pairs = candidates[case]
            assert len(set(pairs)) == len(pairs) and all(e == entity for _, e in pairs)
            # The archive has one supplied target and no DKG. An extra synthetic
            # neutral node exercises propagation without treating it as observed.
            median = row['before_median']
            observed = median is not None and math.isfinite(median)
            nodes = torch.tensor([[median if observed else 0., float(observed)], [0., 0.]], dtype=torch.float32)
            ids = torch.tensor([action_map[a] for a, _ in pairs])
            target = torch.zeros(len(pairs), dtype=torch.long)
            eligible = torch.ones(len(pairs), dtype=torch.bool)
            eligible[-1] = False
            for condition, edge in [('synthetic', [[1], [0]]), ('edge_free', [[], []])]:
                edges = torch.tensor(edge, dtype=torch.long)
                edge_attr = torch.ones((edges.shape[1], 2))
                model.zero_grad(set_to_none=True)
                score = model(nodes, edges, edge_attr, 0, ids, target, eligible)
                assert torch.isfinite(score[eligible]).all() and torch.isneginf(score[~eligible]).all()
                score[eligible].mean().backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
                checks.append(dict(seed=seed, incident=case, condition=condition, eligible=int(eligible.sum())))
    with out.open('x', encoding='utf-8') as stream:
        json.dump(dict(checks=checks, projection='pre-inject feature only', weights='untrained'), stream, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    smoke(args.simulation, args.output)
