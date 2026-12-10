"""Evidence-gated sequential anomaly detection and propagation-aware ranking."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AnomalySignal:
    entity_id: str
    score: float
    threshold: float
    observed_at: int
    split: str
    group_id: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class ImpactEdge:
    edge_id: str
    source_entity_id: str
    impacted_entity_id: str
    relation_type: str
    observed_at: int
    valid_from: int
    valid_to: int | None
    split: str
    group_id: str
    evidence_ids: tuple[str, ...]
    direction_semantics: str


@dataclass(frozen=True)
class PropagationPath:
    candidate_entity_id: str
    alerted_entity_id: str
    edge_ids: tuple[str, ...]


@dataclass(frozen=True)
class IncidentGraph:
    status: str
    node_ids: tuple[str, ...]
    signals: tuple[AnomalySignal, ...]
    candidate_mask: torch.Tensor
    eligible_candidate_mask: torch.Tensor
    anomaly_scores: torch.Tensor
    alert_entity_ids: tuple[str, ...]
    edge_index: torch.Tensor
    edge_type_ids: torch.Tensor
    edge_age_seconds: torch.Tensor
    edges: tuple[ImpactEdge, ...]
    paths: tuple[PropagationPath, ...]
    excluded_edge_ids: tuple[str, ...]


def _empty_incident(
    status: str,
    node_ids: tuple[str, ...],
    candidate_mask: torch.Tensor,
    anomaly_scores: torch.Tensor,
    alert_entity_ids: tuple[str, ...] = (),
) -> IncidentGraph:
    count = len(node_ids)
    return IncidentGraph(
        status=status,
        node_ids=node_ids,
        signals=(),
        candidate_mask=candidate_mask,
        eligible_candidate_mask=torch.zeros(count, dtype=torch.bool),
        anomaly_scores=anomaly_scores,
        alert_entity_ids=alert_entity_ids,
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_type_ids=torch.empty((0,), dtype=torch.long),
        edge_age_seconds=torch.empty((0,), dtype=torch.float32),
        edges=(),
        paths=(),
        excluded_edge_ids=(),
    )


def _shortest_impact_path(
    source: str,
    targets: set[str],
    edges: Sequence[ImpactEdge],
) -> PropagationPath | None:
    if source in targets:
        return PropagationPath(source, source, ())

    adjacency: dict[str, list[ImpactEdge]] = defaultdict(list)
    for edge in edges:
        adjacency[edge.source_entity_id].append(edge)
    for outgoing in adjacency.values():
        outgoing.sort(key=lambda edge: edge.edge_id)

    queue = deque([(source, ())])
    visited = {source}
    while queue:
        current, path = queue.popleft()
        for edge in adjacency.get(current, []):
            if edge.impacted_entity_id in visited:
                continue
            next_path = path + (edge.edge_id,)
            if edge.impacted_entity_id in targets:
                return PropagationPath(source, edge.impacted_entity_id, next_path)
            visited.add(edge.impacted_entity_id)
            queue.append((edge.impacted_entity_id, next_path))
    return None


def prepare_incident_graph(
    *,
    node_ids: Sequence[str],
    candidate_ids: Sequence[str],
    signals: Sequence[AnomalySignal],
    edges: Sequence[ImpactEdge],
    edge_type_ids: Mapping[str, int],
    split: str,
    group_id: str,
    cutoff: int,
) -> IncidentGraph:
    """Build a cutoff-safe graph; return no ranking state when there is no alert."""
    nodes = tuple(node_ids)
    candidates = tuple(candidate_ids)
    if split not in {"train", "validation", "inference"}:
        raise ValueError(f"Unsupported split for propagation ranking: {split}")
    if not nodes or len(set(nodes)) != len(nodes):
        raise ValueError("Graph node IDs must be non-empty and unique")
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("Candidate IDs must be non-empty and unique")
    if not set(candidates).issubset(nodes):
        raise ValueError("Every candidate must map to an exact graph node ID")
    if not group_id:
        raise ValueError("Incident group ID is required")
    if not edge_type_ids or sorted(edge_type_ids.values()) != list(
        range(len(edge_type_ids))
    ):
        raise ValueError("Edge type IDs must be a dense zero-based vocabulary")

    signal_by_entity = {signal.entity_id: signal for signal in signals}
    if len(signal_by_entity) != len(signals) or set(signal_by_entity) != set(nodes):
        raise ValueError("Exactly one GNN1 signal is required for every graph node")
    for signal in signals:
        if signal.split != split or signal.group_id != group_id:
            raise ValueError("GNN1 signal crosses the incident split or group")
        if signal.observed_at > cutoff:
            raise ValueError("GNN1 signal is later than the incident cutoff")
        if not math.isfinite(signal.score) or not math.isfinite(signal.threshold):
            raise ValueError("GNN1 signal and threshold must be finite")
        if not signal.evidence_ids or any(not item for item in signal.evidence_ids):
            raise ValueError("GNN1 signal must retain evidence IDs")

    scores = torch.tensor(
        [signal_by_entity[node].score for node in nodes], dtype=torch.float32
    )
    candidate_set = set(candidates)
    candidate_mask = torch.tensor(
        [node in candidate_set for node in nodes], dtype=torch.bool
    )
    alert_ids = tuple(
        node
        for node in nodes
        if signal_by_entity[node].score >= signal_by_entity[node].threshold
    )
    if not alert_ids:
        return _empty_incident(
            "NO_ALERT", nodes, candidate_mask, scores
        )

    valid_edges: list[ImpactEdge] = []
    excluded_edge_ids: list[str] = []
    seen_edge_ids: set[str] = set()
    for edge in edges:
        if not edge.edge_id or edge.edge_id in seen_edge_ids:
            raise ValueError("Evidence edge IDs must be non-empty and unique")
        seen_edge_ids.add(edge.edge_id)
        if (
            edge.source_entity_id not in signal_by_entity
            or edge.impacted_entity_id not in signal_by_entity
        ):
            raise ValueError("Evidence edge endpoint lacks an exact GNN1 node mapping")
        if edge.split != split or edge.group_id != group_id:
            raise ValueError("Evidence edge crosses the incident split or group")
        if edge.direction_semantics != "impact_source_to_impacted":
            raise ValueError("Impact direction must be explicit and source-grounded")
        if not edge.evidence_ids or any(not item for item in edge.evidence_ids):
            raise ValueError("Every impact edge must retain evidence IDs")
        if edge.valid_to is not None and edge.valid_to < edge.valid_from:
            raise ValueError("Impact edge validity interval is reversed")
        if edge.relation_type not in edge_type_ids:
            raise ValueError(f"Unknown evidence relation type: {edge.relation_type}")
        if (
            edge.observed_at > cutoff
            or edge.valid_from > cutoff
            or (edge.valid_to is not None and edge.valid_to < cutoff)
        ):
            excluded_edge_ids.append(edge.edge_id)
            continue
        valid_edges.append(edge)

    if not valid_edges:
        result = _empty_incident(
            "NO_GRAPH_EVIDENCE", nodes, candidate_mask, scores, alert_ids
        )
        return IncidentGraph(
            **{
                **result.__dict__,
                "excluded_edge_ids": tuple(sorted(excluded_edge_ids)),
            }
        )

    alert_set = set(alert_ids)
    path_by_candidate = {
        candidate: path
        for candidate in candidates
        if (path := _shortest_impact_path(candidate, alert_set, valid_edges))
        is not None
    }
    if not path_by_candidate:
        result = _empty_incident(
            "NO_PROPAGATION_PATH", nodes, candidate_mask, scores, alert_ids
        )
        return IncidentGraph(
            **{
                **result.__dict__,
                "edges": tuple(valid_edges),
                "excluded_edge_ids": tuple(sorted(excluded_edge_ids)),
            }
        )

    eligible_mask = torch.tensor(
        [node in path_by_candidate for node in nodes], dtype=torch.bool
    )
    index = {node: position for position, node in enumerate(nodes)}
    ordered_edges = tuple(sorted(valid_edges, key=lambda edge: edge.edge_id))
    edge_index = torch.tensor(
        [
            [index[edge.source_entity_id] for edge in ordered_edges],
            [index[edge.impacted_entity_id] for edge in ordered_edges],
        ],
        dtype=torch.long,
    )
    return IncidentGraph(
        status="READY",
        node_ids=nodes,
        signals=tuple(signals),
        candidate_mask=candidate_mask,
        eligible_candidate_mask=eligible_mask,
        anomaly_scores=scores,
        alert_entity_ids=alert_ids,
        edge_index=edge_index,
        edge_type_ids=torch.tensor(
            [edge_type_ids[edge.relation_type] for edge in ordered_edges],
            dtype=torch.long,
        ),
        edge_age_seconds=torch.tensor(
            [cutoff - edge.observed_at for edge in ordered_edges],
            dtype=torch.float32,
        ),
        edges=ordered_edges,
        paths=tuple(path_by_candidate[candidate] for candidate in candidates
                    if candidate in path_by_candidate),
        excluded_edge_ids=tuple(sorted(excluded_edge_ids)),
    )


class _ImpactMessageLayer(nn.Module):
    def __init__(self, hidden_width: int, relation_count: int, edge_width: int) -> None:
        super().__init__()
        self.relation = nn.Embedding(relation_count, edge_width)
        self.direction = nn.Embedding(2, edge_width)
        self.message = nn.Sequential(
            nn.Linear(hidden_width + edge_width * 2 + 1, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, hidden_width),
        )
        self.update = nn.Sequential(
            nn.Linear(hidden_width * 2, hidden_width),
            nn.LayerNorm(hidden_width),
            nn.GELU(),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type_ids: torch.Tensor,
        edge_age_seconds: torch.Tensor,
    ) -> torch.Tensor:
        source, target = edge_index
        edge_count = len(source)
        both_source = torch.cat((source, target))
        both_target = torch.cat((target, source))
        relation_ids = torch.cat((edge_type_ids, edge_type_ids))
        direction_ids = torch.cat((
            torch.zeros(edge_count, dtype=torch.long, device=hidden.device),
            torch.ones(edge_count, dtype=torch.long, device=hidden.device),
        ))
        edge_age = torch.log1p(edge_age_seconds.clamp_min(0)).repeat(2).unsqueeze(-1)
        message_input = torch.cat((
            hidden[both_source],
            self.relation(relation_ids),
            self.direction(direction_ids),
            edge_age,
        ), dim=-1)
        messages = self.message(message_input)
        aggregate = torch.zeros_like(hidden).index_add_(0, both_target, messages)
        degree = torch.zeros(
            (len(hidden), 1), dtype=hidden.dtype, device=hidden.device
        ).index_add_(
            0,
            both_target,
            torch.ones((len(both_target), 1), dtype=hidden.dtype, device=hidden.device),
        )
        aggregate = aggregate / degree.clamp_min(1)
        return hidden + self.update(torch.cat((hidden, aggregate), dim=-1))


class PropagationRanker(nn.Module):
    """Rank root candidates using GNN1 scores and directed evidence-edge messages."""

    def __init__(
        self,
        node_feature_width: int,
        relation_count: int,
        hidden_width: int = 64,
        layers: int = 2,
    ) -> None:
        super().__init__()
        if node_feature_width < 1 or relation_count < 1:
            raise ValueError("Node feature and relation widths must be positive")
        if hidden_width < 1 or layers < 1:
            raise ValueError("Hidden width and message-passing layers must be positive")
        self.input = nn.Sequential(
            nn.Linear(node_feature_width + 1, hidden_width),
            nn.LayerNorm(hidden_width),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            _ImpactMessageLayer(hidden_width, relation_count, 8)
            for _ in range(layers)
        )
        self.root_score = nn.Linear(hidden_width, 1)

    def forward(
        self,
        node_features: torch.Tensor,
        anomaly_scores: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type_ids: torch.Tensor,
        edge_age_seconds: torch.Tensor,
    ) -> torch.Tensor:
        if node_features.ndim != 2 or anomaly_scores.shape != (len(node_features),):
            raise ValueError("Node features and GNN1 anomaly scores are misaligned")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("Evidence edge index must have shape [2, edge_count]")
        if edge_index.shape[1] == 0:
            raise ValueError("Propagation ranking requires evidence-backed graph edges")
        if edge_type_ids.shape != (edge_index.shape[1],):
            raise ValueError("Edge types are misaligned with graph edges")
        if edge_age_seconds.shape != (edge_index.shape[1],):
            raise ValueError("Edge ages are misaligned with graph edges")
        if not torch.isfinite(node_features).all() or not torch.isfinite(anomaly_scores).all():
            raise ValueError("Model inputs must be finite")
        if not torch.isfinite(edge_age_seconds).all() or (edge_age_seconds < 0).any():
            raise ValueError("Evidence edge ages must be finite and non-negative")
        if edge_index.min() < 0 or edge_index.max() >= len(node_features):
            raise ValueError("Evidence edge endpoint index is out of bounds")

        hidden = self.input(torch.cat((node_features, anomaly_scores[:, None]), dim=-1))
        for layer in self.layers:
            hidden = layer(hidden, edge_index, edge_type_ids, edge_age_seconds)
        return self.root_score(hidden).squeeze(-1)


def listwise_root_loss(
    scores: torch.Tensor,
    eligible_candidate_mask: torch.Tensor,
    target_node_index: int,
) -> torch.Tensor:
    if scores.ndim != 1 or eligible_candidate_mask.shape != scores.shape:
        raise ValueError("Candidate scores and eligibility mask must align")
    eligible = torch.nonzero(eligible_candidate_mask, as_tuple=False).flatten()
    if not len(eligible):
        raise ValueError("No candidate has an evidence-backed path to an alert")
    if target_node_index < 0 or target_node_index >= len(scores):
        raise ValueError("Verified root target index is outside the graph")
    target_positions = torch.nonzero(
        eligible == target_node_index, as_tuple=False
    ).flatten()
    if len(target_positions) != 1:
        raise ValueError("Verified root target is absent from eligible candidates")
    eligible = eligible.to(scores.device)
    return F.cross_entropy(
        scores[eligible][None],
        target_positions.to(device=scores.device),
    )


def rank_incident(
    model: PropagationRanker,
    node_features: torch.Tensor,
    incident: IncidentGraph,
) -> dict:
    if incident.status != "READY":
        return {
            "status": incident.status,
            "alert_entity_ids": list(incident.alert_entity_ids),
            "ranking": [],
            "excluded_edge_ids": list(incident.excluded_edge_ids),
        }

    device = next(model.parameters()).device
    previous_mode = model.training
    model.eval()
    try:
        with torch.no_grad():
            scores = model(
                node_features.to(device),
                incident.anomaly_scores.to(device),
                incident.edge_index.to(device),
                incident.edge_type_ids.to(device),
                incident.edge_age_seconds.to(device),
            ).cpu()
    finally:
        model.train(previous_mode)

    edge_by_id = {edge.edge_id: edge for edge in incident.edges}
    signal_by_entity = {
        signal.entity_id: signal for signal in incident.signals
    }
    path_by_candidate = {
        path.candidate_entity_id: path for path in incident.paths
    }
    eligible_indices = torch.nonzero(
        incident.eligible_candidate_mask, as_tuple=False
    ).flatten().tolist()
    eligible_indices.sort(
        key=lambda index: (
            -float(scores[index]),
            incident.node_ids[index],
        )
    )
    ranking = []
    for index in eligible_indices:
        candidate = incident.node_ids[index]
        path = path_by_candidate[candidate]
        path_edges = [edge_by_id[edge_id] for edge_id in path.edge_ids]
        evidence_ids = {
            evidence_id
            for edge in path_edges
            for evidence_id in edge.evidence_ids
        }
        evidence_ids.update(signal_by_entity[path.alerted_entity_id].evidence_ids)
        ranking.append({
            "entity_id": candidate,
            "score": float(scores[index]),
            "alerted_entity_id": path.alerted_entity_id,
            "impact_edge_ids": list(path.edge_ids),
            "evidence_ids": sorted(evidence_ids),
        })
    return {
        "status": "RANKED",
        "alert_entity_ids": list(incident.alert_entity_ids),
        "ranking": ranking,
        "used_edge_ids": [edge.edge_id for edge in incident.edges],
        "excluded_edge_ids": list(incident.excluded_edge_ids),
    }
