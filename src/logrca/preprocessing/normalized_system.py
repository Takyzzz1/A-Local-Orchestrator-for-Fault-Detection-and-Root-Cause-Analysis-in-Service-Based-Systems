"""Validate a normalized system capture and prepare isolated source views for GNN0/1/2.

These views preserve source values and masks. They are not checkpoint-ready tensors
until a model-specific, frozen feature signature and source mapping are supplied.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from typing import Any


SCHEMA_VERSION = "logrca-normalized-system-v1"
RELATION_STATUSES = {"runtime_observed", "declarative", "candidate_unverified"}


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def prepare_normalized_system(document: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed on invalid identity/time/evidence, then return GNN-specific views."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(document, Mapping) or document.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")

    source = document.get("source")
    capture = document.get("capture")
    if not isinstance(source, Mapping) or not all(
        _text(source.get(key)) for key in ("source_id", "system_name", "source_revision")
    ):
        errors.append("source requires source_id, system_name and source_revision")
    if (
        not isinstance(capture, Mapping)
        or not all(_text(capture.get(key)) for key in ("capture_id", "group_id"))
        or capture.get("split") not in {"train", "validation", "inference"}
    ):
        errors.append("capture requires capture_id, group_id and a supported split")

    entities = document.get("entities")
    observations = document.get("observations")
    relations = document.get("relations")
    requests = document.get("analysis_requests", [])
    supervision = document.get("supervision", [])
    if (
        not isinstance(entities, list)
        or not isinstance(observations, list)
        or not isinstance(relations, list)
    ):
        errors.append("entities, observations and relations must be arrays")
        entities = entities if isinstance(entities, list) else []
        observations = observations if isinstance(observations, list) else []
        relations = relations if isinstance(relations, list) else []
    if not isinstance(requests, list) or not isinstance(supervision, list):
        errors.append("analysis_requests and supervision must be arrays")
        requests, supervision = [], []

    entity_by_id: dict[str, Mapping[str, Any]] = {}
    for row in entities:
        if not isinstance(row, Mapping):
            errors.append("entity entries must be objects")
            continue
        entity_id = row.get("entity_id")
        if not _text(entity_id) or not _text(row.get("source_type")):
            errors.append("entity requires entity_id and source_type")
            continue
        if entity_id in entity_by_id:
            errors.append(f"duplicate entity_id: {entity_id}")
        entity_by_id[entity_id] = row
        if row.get("identity_status") not in {
            "authoritative_uid",
            "resolved",
            "capture_scoped",
            "unresolved",
        }:
            errors.append(f"invalid identity_status for {entity_id}")
        if row.get("class_mapping_status") not in {"source_exact", "mapped_by_rule", "unresolved"}:
            errors.append(f"invalid class_mapping_status for {entity_id}")
        if not isinstance(row.get("provenance"), Mapping):
            errors.append(f"missing entity provenance for {entity_id}")

    cutoffs: list[float] = []
    for request in requests:
        if not isinstance(request, Mapping):
            errors.append("analysis request entries must be objects")
            continue
        cutoff = request.get("as_of_unix_seconds")
        if (
            isinstance(cutoff, bool)
            or not isinstance(cutoff, (int, float))
            or not math.isfinite(cutoff)
        ):
            errors.append("analysis request requires finite as_of_unix_seconds")
            continue
        cutoffs.append(float(cutoff))
        targets = request.get("target_entity_ids", [])
        candidates = request.get("candidate_entity_ids", [])
        if not isinstance(targets, list) or any(uid not in entity_by_id for uid in targets):
            errors.append(f"request {request.get('request_id', '')} has unknown target entity IDs")
        if not isinstance(candidates, list) or any(uid not in entity_by_id for uid in candidates):
            errors.append(
                f"request {request.get('request_id', '')} has unknown candidate entity IDs"
            )

    observations_by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    feature_names: set[str] = set()
    excluded_cutoff = 0
    for row in observations:
        if not isinstance(row, Mapping):
            errors.append("observation entries must be objects")
            continue
        entity_id = row.get("entity_id")
        observed = row.get("timestamp_unix_seconds")
        available = row.get("available_at_unix_seconds")
        if entity_id not in entity_by_id:
            errors.append(f"observation references unknown entity_id: {entity_id}")
            continue
        if (
            isinstance(observed, bool)
            or not isinstance(observed, (int, float))
            or not math.isfinite(observed)
        ):
            errors.append(f"invalid timestamp for observation {row.get('observation_id', '')}")
            continue
        if available is not None and (
            isinstance(available, bool)
            or not isinstance(available, (int, float))
            or not math.isfinite(available)
        ):
            errors.append(f"invalid available_at for observation {row.get('observation_id', '')}")
            continue
        values = row.get("values", {})
        masks = row.get("observation_mask", {})
        if not isinstance(values, Mapping) or not isinstance(masks, Mapping):
            errors.append(
                f"values/mask must be objects for observation {row.get('observation_id', '')}"
            )
            continue
        bad_value = False
        for name, value in values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                errors.append(
                    f"non-finite numeric value {name} in observation {row.get('observation_id', '')}"
                )
                bad_value = True
        for name, present in masks.items():
            if not isinstance(present, bool) or (present and name not in values):
                errors.append(
                    f"inconsistent observation mask {name} in {row.get('observation_id', '')}"
                )
                bad_value = True
        if bad_value:
            continue
        # With decision cutoffs, unknown availability time is not safe to consume.
        eligible = not cutoffs or (
            available is not None
            and all(float(observed) < cutoff and float(available) < cutoff for cutoff in cutoffs)
        )
        if not eligible:
            excluded_cutoff += 1
            continue
        feature_names.update(values.keys())
        observations_by_entity[entity_id].append(
            {
                "observation_id": row.get("observation_id"),
                "timestamp_unix_seconds": float(observed),
                "available_at_unix_seconds": float(available) if available is not None else None,
                "signal_kind": row.get("signal_kind", "unknown"),
                "values": dict(values),
                "observation_mask": dict(masks),
                "provenance": row.get("provenance"),
            }
        )

    for sequence in observations_by_entity.values():
        sequence.sort(key=lambda row: (row["timestamp_unix_seconds"], row["observation_id"] or ""))

    active_relations = []
    for edge in relations:
        if not isinstance(edge, Mapping):
            errors.append("relation entries must be objects")
            continue
        if (
            edge.get("source_entity_id") not in entity_by_id
            or edge.get("target_entity_id") not in entity_by_id
        ):
            errors.append(f"relation has unknown endpoint: {edge.get('relation_id', '')}")
            continue
        if edge.get("relation_status") not in RELATION_STATUSES:
            errors.append(f"relation has invalid relation_status: {edge.get('relation_id', '')}")
            continue
        evidence_ids = edge.get("evidence_ids")
        if not isinstance(evidence_ids, list) or not evidence_ids:
            errors.append(f"relation has no evidence IDs: {edge.get('relation_id', '')}")
            continue
        start, end = edge.get("valid_from_unix_seconds"), edge.get("valid_to_unix_seconds")
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, float))
            or not math.isfinite(start)
        ):
            errors.append(f"relation has invalid valid_from: {edge.get('relation_id', '')}")
            continue
        if end is not None and (
            isinstance(end, bool)
            or not isinstance(end, (int, float))
            or not math.isfinite(end)
            or end < start
        ):
            errors.append(f"relation has invalid valid_to: {edge.get('relation_id', '')}")
            continue
        if cutoffs and all(start < cutoff and (end is None or end >= cutoff) for cutoff in cutoffs):
            active_relations.append(dict(edge))
    if not cutoffs:
        warnings.append("No analysis cutoff supplied; temporal filtering cannot be applied.")
    if excluded_cutoff:
        warnings.append(
            f"Excluded {excluded_cutoff} observations without safe availability before every requested cutoff."
        )
    if capture and capture.get("split") == "inference" and supervision:
        warnings.append("Inference supervision is ignored and never included in feature views.")
    unresolved = sum(
        1
        for entity in entity_by_id.values()
        if entity.get("class_mapping_status") == "unresolved" or not entity.get("canonical_class")
    )
    if unresolved:
        warnings.append(
            f"{unresolved} entities have unresolved ontology mapping; GNN0 must abstain if its type is unknown."
        )
    if errors:
        raise ValueError("Normalized system input rejected: " + "; ".join(dict.fromkeys(errors)))

    numeric_columns = sorted(feature_names)
    # Per-file exploratory X0 excludes names/types/labels. It must not be loaded into
    # a trained checkpoint until its frozen vocabulary/order/scaling is reconciled.
    x0_rows = []
    x0_feature_names: set[str] = set()
    for entity_id, entity in entity_by_id.items():
        attr = entity.get("attributes", {})
        attr = attr if isinstance(attr, Mapping) else {}
        numeric_attr = {
            key: float(value)
            for key, value in attr.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        }
        last = observations_by_entity.get(entity_id, [])
        last_values = last[-1]["values"] if last else {}
        x0_feature_names.update(f"attribute.{key}" for key in numeric_attr)
        x0_feature_names.update(f"observation.{key}" for key in last_values)
        x0_rows.append(
            (entity_id, numeric_attr, last_values, last[-1]["observation_mask"] if last else {})
        )
    x0_feature_names = sorted(x0_feature_names)
    x0_values, x0_mask = [], []
    for _, attr, last_values, last_mask in x0_rows:
        row_values, row_mask = [], []
        for name in x0_feature_names:
            kind, key = name.split(".", 1)
            if kind == "attribute":
                present = key in attr
                value = attr.get(key, 0.0)
            else:
                present = key in last_values and bool(last_mask.get(key, True))
                value = last_values.get(key, 0.0)
            row_values.append(float(value) if present else 0.0)
            row_mask.append(bool(present))
        x0_values.append(row_values)
        x0_mask.append(row_mask)

    x1 = []
    for entity_id, entity in entity_by_id.items():
        sequence = observations_by_entity.get(entity_id, [])
        matrix, mask = [], []
        for observation in sequence:
            matrix.append([float(observation["values"].get(name, 0.0)) for name in numeric_columns])
            mask.append(
                [
                    bool(observation["observation_mask"].get(name, name in observation["values"]))
                    for name in numeric_columns
                ]
            )
        x1.append(
            {
                "entity_id": entity_id,
                "times": [row["timestamp_unix_seconds"] for row in sequence],
                "feature_names": numeric_columns,
                "values": matrix,
                "mask": mask,
            }
        )

    request_views = []
    for request in requests:
        if not isinstance(request, Mapping):
            continue
        candidates = request.get("candidate_entity_ids", [])
        degree: dict[str, int] = defaultdict(int)
        for edge in active_relations:
            if edge.get("relation_status") != "candidate_unverified":
                degree[edge["source_entity_id"]] += 1
                degree[edge["target_entity_id"]] += 1
        candidate_feature_names = ["evidence_observed_degree", "gnn1_fault_score"]
        candidate_values = [[float(degree.get(uid, 0)), 0.0] for uid in candidates]
        candidate_mask = [[True, False] for _ in candidates]
        request_views.append(
            {
                "request_id": request.get("request_id"),
                "as_of_unix_seconds": request.get("as_of_unix_seconds"),
                "candidate_entity_ids": list(candidates),
                "x2_feature_names": candidate_feature_names,
                "x2_candidate_values": candidate_values,
                "x2_candidate_mask": candidate_mask,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "source": dict(source),
        "capture": dict(capture),
        "counts": {
            "entities": len(entity_by_id),
            "observations": len(observations),
            "cutoff_safe_observations": sum(len(rows) for rows in observations_by_entity.values()),
            "relations": len(relations),
            "cutoff_safe_evidence_relations": len(active_relations),
        },
        "warnings": warnings,
        "model_readiness": {
            "gnn0": "requires frozen GNN0 feature signature and categorical encoder",
            "gnn1": "requires frozen temporal feature signature and checkpoint compatibility",
            "gnn2": "requires GNN1 scores and a compatible candidate-ranker signature",
        },
        "feature_views": {
            "gnn0_entity_ids": [row[0] for row in x0_rows],
            "gnn0_x0_feature_names": x0_feature_names,
            "gnn0_x0_values": x0_values,
            "gnn0_x0_mask": x0_mask,
            "gnn1_x1_temporal_view": x1,
            "gnn2_x2_request_views": request_views,
            "evidence_relations": active_relations,
        },
    }
