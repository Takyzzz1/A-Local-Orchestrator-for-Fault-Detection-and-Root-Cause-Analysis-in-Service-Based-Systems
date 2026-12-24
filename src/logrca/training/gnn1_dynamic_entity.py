"""Entity-level spatial GATv2 followed by an exact-ID temporal GRU."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from logrca.preprocessing.dkg_runtime import DkgEvidenceGraph
from logrca.training.gnn0_frozen import Attention


@dataclass(frozen=True)
class EntityObservation:
    observed_at: float
    available_at: float
    values: Mapping[str, float]


@dataclass(frozen=True)
class EntityWindow:
    start: float
    cutoff: float
    observations: Mapping[str, EntityObservation]


@dataclass(frozen=True)
class EntityFrame:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    target_rows: torch.Tensor


def build_entity_history(
    graph: DkgEvidenceGraph,
    windows: Sequence[EntityWindow],
    *,
    split: str,
    group_id: str,
    target_ids: Sequence[str],
    feature_columns: Sequence[str],
    relation_types: Sequence[str],
    history_length: int = 3,
) -> tuple[EntityFrame, ...]:
    """Align cutoff-safe observations to exact entity IDs in each snapshot."""
    if split not in ("train", "validation"):
        raise ValueError("Only Train/Validation model inputs are allowed")
    if not target_ids or len(set(target_ids)) != len(target_ids):
        raise ValueError("Expected unique exact target entity IDs")
    columns = set(feature_columns)
    if not columns or len(columns) != len(feature_columns):
        raise ValueError("Expected unique feature columns")
    if history_length < 2 or len(windows) != history_length:
        raise ValueError("History length does not match the configured number of windows")
    allowed_relations = set(relation_types)
    frames = []
    previous = -math.inf
    for window in windows:
        if not (
            math.isfinite(window.start)
            and math.isfinite(window.cutoff)
            and previous <= window.start < window.cutoff
        ):
            raise ValueError("Expected ordered, non-overlapping feature windows")
        previous = window.cutoff
        snapshot = graph.snapshot(split=split, group_id=group_id, as_of=window.cutoff)
        nodes = {
            node["entity_id"]
            for node in snapshot["nodes"]
            if node.get("first_observed_at") is None or node["first_observed_at"] < window.cutoff
        }
        values = {}
        for uid, observation in window.observations.items():
            if uid not in nodes:
                raise ValueError("Feature entity is absent from this cutoff-scoped snapshot")
            if (
                not window.start
                <= observation.observed_at
                <= observation.available_at
                < window.cutoff
            ):
                raise ValueError(
                    "Feature observation is outside its window or unavailable at cutoff"
                )
            if set(observation.values) != columns or any(
                type(x) not in (int, float) or not math.isfinite(x)
                for x in observation.values.values()
            ):
                raise ValueError("Feature values disagree with the numeric allowlist")
            values[uid] = [observation.values[column] for column in feature_columns]
        if any(uid not in values for uid in target_ids):
            raise ValueError("Target entity lacks feature history at a cutoff")
        by_id = {uid: row for row, uid in enumerate(values)}
        # Kubernetes edges describe the latest known topology. Trace edges are events.
        edges = sorted(
            {
                (by_id[edge["source_entity_id"]], by_id[edge["target_entity_id"]])
                for edge in snapshot["edges"]
                if edge["source_entity_id"] in by_id
                and edge["target_entity_id"] in by_id
                and edge["relation_type"] in allowed_relations
                and edge.get("available_at", math.inf) < window.cutoff
                and (
                    edge["evidence_ref"].get("kind")
                    in ("kubernetes_sample", "measured_runtime_sample")
                    or window.start <= edge["timestamp"]
                )
            }
        )
        matrix = torch.tensor(list(values.values()), dtype=torch.float32)
        if not torch.isfinite(matrix).all():
            raise ValueError("Feature value cannot be represented in float32")
        frames.append(
            EntityFrame(
                node_features=matrix,
                edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
                target_rows=torch.tensor([by_id[uid] for uid in target_ids], dtype=torch.long),
            )
        )
    return tuple(frames)


class DynamicEntityAnomalyModel(nn.Module):
    """Predict one normal/fault logit per target, in caller-specified order."""

    def __init__(self, width: int, *, hidden: int = 24, use_graph: bool = True) -> None:
        super().__init__()
        if width < 1 or hidden < 2 or hidden % 2:
            raise ValueError("Expected a positive feature width and even hidden dimension")
        self.encoder = nn.Sequential(nn.Linear(width, hidden), nn.ELU())
        self.attention = Attention(hidden, 2) if use_graph else None
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, history: Sequence[EntityFrame]) -> torch.Tensor:
        sequence = []
        for frame in history:
            x = self.encoder(frame.node_features)
            if self.attention is not None:
                x = self.attention(x, frame.edge_index)
            sequence.append(x[frame.target_rows])
        _, state = self.gru(torch.stack(sequence, dim=1))
        return self.head(state[-1]).squeeze(-1)
