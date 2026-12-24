"""GATv2 heads for lineage-validated LogRCA snapshots.

The caller provides observed edges from each cutoff-scoped snapshot. The
edge-free mode is an ablation on the same input, not a production graph mode.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

from logrca.training.gnn1_dynamic_entity import EntityFrame


@dataclass(frozen=True)
class GATv2Config:
    hidden: int = 32
    heads: int = 2
    layers: int = 2
    dropout: float = 0.15
    residual: bool = True
    pooling: str = "mean"


class GATv2SnapshotHead(nn.Module):
    def __init__(self, input_width: int, output_width: int, config: GATv2Config):
        super().__init__()
        if config.hidden <= 0 or config.heads <= 0 or config.layers <= 0:
            raise ValueError("GATv2 dimensions must be positive")
        if not 0 <= config.dropout < 1 or config.pooling not in {"mean", "last"}:
            raise ValueError("Invalid dropout or temporal pooling")
        self.config = config
        self.input = nn.Linear(input_width, config.hidden)
        self.layers = nn.ModuleList(
            GATv2Conv(
                config.hidden,
                config.hidden,
                heads=config.heads,
                concat=False,
                dropout=config.dropout,
                add_self_loops=False,
            )
            for _ in range(config.layers)
        )
        self.dropout = nn.Dropout(config.dropout)
        self.output = nn.Linear(config.hidden, output_width)

    def forward(
        self,
        frames: tuple[EntityFrame, ...],
        *,
        remove_edges: bool = False,
        allow_isolated_batch: bool = False,
    ) -> torch.Tensor:
        if not frames or (
            not allow_isolated_batch
            and not any(torch.any(f.edge_index[0] != f.edge_index[1]).item() for f in frames)
        ):
            raise ValueError("An observed non-self relation is required in the original graph")
        if any(len(f.target_rows) != len(frames[0].target_rows) for f in frames):
            raise ValueError("Frames must align the same targets in the same order")

        target_embeddings = []
        for frame in frames:
            edges = frame.edge_index[:, :0] if remove_edges else frame.edge_index
            # Retain identical self-messages in both variants. Only observed
            # inter-node relations differ between graph and edge-free runs.
            nodes = torch.arange(len(frame.node_features), device=edges.device)
            edges = edges[:, edges[0] != edges[1]]
            edges = torch.cat((edges, nodes.expand(2, -1)), dim=1)
            hidden = self.input(frame.node_features)
            for layer in self.layers:
                message = layer(hidden, edges)
                if self.config.residual:
                    message = message + hidden
                hidden = self.dropout(nn.functional.elu(message))
            target_embeddings.append(hidden[frame.target_rows])
        pooled = (
            torch.stack(target_embeddings).mean(dim=0)
            if self.config.pooling == "mean"
            else target_embeddings[-1]
        )
        return self.output(pooled)
