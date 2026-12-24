"""Directed typed GATv2 over a whole dependency graph, with raw task logits."""
from dataclasses import dataclass

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool


@dataclass(frozen=True)
class EncoderConfig:
    depth: int = 2
    jk: bool = True
    virtual: bool = True
    directed: bool = True
    width: int = 16


def typed_graph(edge, membership, directed, virtual):
    device = membership.device
    graphs = int(membership.max()) + 1
    n = len(membership)
    def unique_pairs(edge_index):
        key = torch.unique(edge_index[0]*n + edge_index[1], sorted=True)
        return torch.stack((key.div(n, rounding_mode='floor'), key.remainder(n)))

    forward = unique_pairs(edge)
    reverse = forward.flip(0)
    if directed:
        pairs = [forward, reverse]
        kinds = [torch.full((e.shape[1],), i, device=device, dtype=torch.long)
                 for i, e in enumerate(pairs)]
    else:
        pairs = [unique_pairs(torch.cat((forward, reverse), dim=1))]
        kinds = [torch.zeros(pairs[0].shape[1], device=device, dtype=torch.long)]
    if virtual:
        edge_to_virtual = torch.stack((torch.arange(n, device=device), n + membership))
        pairs.extend((edge_to_virtual, edge_to_virtual.flip(0)))
        kinds.extend(torch.full((n,), k, device=device, dtype=torch.long) for k in (2, 3))
    return (torch.cat(pairs, dim=1),
            nn.functional.one_hot(torch.cat(kinds), num_classes=4), graphs)


class SharedEncoder(nn.Module):
    def __init__(self, in_features, config):
        super().__init__()
        self.config = config
        self.adapter = nn.Linear(in_features, config.width)
        self.virtual_token = nn.Parameter(torch.zeros(1, config.width)) if config.virtual else None
        self.layers = nn.ModuleList(GATv2Conv(config.width, config.width, edge_dim=4,
                                             add_self_loops=False) for _ in range(config.depth))
        self.norms = nn.ModuleList(nn.LayerNorm(config.width) for _ in self.layers)
        self.jk = nn.Linear(config.depth * config.width, config.width) if config.jk else None

    def forward(self, graph):
        x = self.adapter(graph.x)
        n = len(x)
        edge, attr, graphs = typed_graph(graph.edge_index, graph.batch, self.config.directed,
                                         self.config.virtual)
        if self.virtual_token is not None:
            x = torch.cat((x, self.virtual_token.expand(graphs, -1)))
        states = []
        for layer, norm in zip(self.layers, self.norms, strict=True):
            x = norm(x + nn.functional.elu(layer(x, edge, attr.to(x.dtype))))
            states.append(x[:n])
        return self.jk(torch.cat(states, dim=1)) if self.jk is not None else states[-1]


class WholeNetwork(nn.Module):
    def __init__(self, in_features, config, heads):
        super().__init__()
        self.encoder = SharedEncoder(in_features, config)
        self.heads = nn.ModuleDict({task: nn.Linear(config.width * (2 if task == 'fault' else 1), size)
                                    for task, size in heads.items()})

    def forward(self, graph, task):
        x = self.encoder(graph)
        if task == 'fault':
            x = torch.cat((global_mean_pool(x, graph.batch), global_max_pool(x, graph.batch)), dim=1)
        output = self.heads[task](x)
        return output.squeeze(-1) if task in ('fault', 'root') else output
