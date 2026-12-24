"""Validation rules for evidence-backed, scope-aligned DKG relationships."""

from __future__ import annotations

from collections.abc import Mapping


EDGE_CLASSIFICATIONS = {
    "runtime_observed",
    "declarative_dependency",
    "candidate_unverified",
    "no_observed_interaction",
}

MESSAGE_RELATIONS = {"dispatches", "produces", "consumes", "published_to", "delivered_to"}
RUNTIME_EVIDENCE_KINDS = {
    "trace_span",
    "correlated_log",
    "message_event",
    "network_flow",
    "runtime_event",
}


def validate_edge(
    edge: Mapping,
    nodes: Mapping[str, Mapping],
    split_by_id: Mapping[str, str],
) -> list[str]:
    """Return deterministic validation errors for one DKG edge record."""
    errors: list[str] = []
    source, target = edge.get("source_entity_id"), edge.get("target_entity_id")
    classification = edge.get("classification")
    evidence = edge.get("evidence_ref")
    if not source or not target:
        errors.append("missing_endpoint_id")
        return errors
    if source not in nodes:
        errors.append("source_entity_missing")
    if target not in nodes:
        errors.append("target_entity_missing")
    if (
        not isinstance(evidence, Mapping)
        or not evidence.get("locator")
        or not evidence.get("sha256")
    ):
        errors.append("missing_or_unresolvable_evidence_ref")
        evidence = {}
    if classification not in EDGE_CLASSIFICATIONS:
        errors.append("invalid_classification")
    if not edge.get("identity_scope"):
        errors.append("missing_identity_scope")

    if source in nodes and target in nodes:
        left, right = nodes[source], nodes[target]
        left_split, right_split = split_by_id.get(source), split_by_id.get(target)
        if left_split and right_split and left_split != right_split:
            errors.append("cross_split_edge")
        if edge.get("split") and left_split and edge["split"] != left_split:
            errors.append("edge_split_mismatch")
        left_scope, right_scope = left.get("environment_scope"), right.get("environment_scope")
        if left_scope and right_scope and left_scope != right_scope:
            errors.append("cross_environment_edge")
        edge_scope = edge.get("identity_scope")
        left_identity_scope = left.get("identity_scope")
        right_identity_scope = right.get("identity_scope")
        if any((left_identity_scope, right_identity_scope)) and not (
            left_identity_scope
            and right_identity_scope
            and edge_scope == left_identity_scope == right_identity_scope
        ):
            errors.append("identity_scope_mismatch")
        edge_deployment = edge.get("deployment_id")
        left_deployment, right_deployment = left.get("deployment_id"), right.get("deployment_id")
        known = {value for value in (edge_deployment, left_deployment, right_deployment) if value}
        if len(known) > 1:
            errors.append("deployment_or_uid_mismatch")

        event_time = edge.get("timestamp")
        window = edge.get("time_window")
        if event_time is not None and isinstance(window, Mapping):
            start, end = window.get("start"), window.get("end")
            if start is not None and event_time < start or end is not None and event_time > end:
                errors.append("timestamp_outside_window")
        for endpoint in (left, right):
            if event_time is not None:
                valid_from, valid_to = endpoint.get("valid_from"), endpoint.get("valid_to")
                if valid_from is not None and event_time < valid_from:
                    errors.append("timestamp_before_entity_validity")
                    break
                if valid_to is not None and event_time > valid_to:
                    errors.append("timestamp_after_entity_validity")
                    break

    evidence_kind = evidence.get("kind")
    if classification == "runtime_observed" and evidence_kind not in RUNTIME_EVIDENCE_KINDS:
        errors.append("runtime_edge_without_runtime_evidence")
    if classification == "runtime_observed" and evidence_kind in {
        "manifest",
        "configuration",
        "yaml",
    }:
        errors.append("runtime_edge_inferred_from_declaration")
    if edge.get("relation_type") in MESSAGE_RELATIONS and classification == "runtime_observed":
        if not edge.get("correlation_id"):
            errors.append("message_edge_missing_correlation_id")

    if evidence_kind == "trace_span":
        required = ("trace_id", "parent_span_id", "span_id", "source_service", "target_service")
        if any(not evidence.get(key) for key in required):
            errors.append("trace_id_not_linked_to_complete_service_span_pair")
        if evidence.get("parent_trace_id") and evidence.get("parent_trace_id") != evidence.get(
            "trace_id"
        ):
            errors.append("cross_trace_parent_link")
    return sorted(set(errors))


def validate_trace_rows(rows: list[Mapping]) -> dict:
    """Check trace-to-span/service identity completeness without inventing aliases."""
    missing_trace = missing_span = missing_service = 0
    duplicate_span_ids = 0
    seen: set[tuple[str, str]] = set()
    for row in rows:
        trace_id, span_id = row.get("traceID"), row.get("spanID")
        missing_trace += not bool(trace_id)
        missing_span += not bool(span_id)
        missing_service += not bool(row.get("serviceName"))
        if trace_id and span_id:
            key = (trace_id, span_id)
            if key in seen:
                duplicate_span_ids += 1
            seen.add(key)
    return {
        "span_rows": len(rows),
        "missing_trace_id_rows": int(missing_trace),
        "missing_span_id_rows": int(missing_span),
        "missing_service_identity_rows": int(missing_service),
        "duplicate_trace_span_keys": duplicate_span_ids,
    }
