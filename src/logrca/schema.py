from __future__ import annotations

import pyarrow as pa

SCHEMA_VERSION = "logrca-unified-v1"

PROVENANCE_TYPE = pa.struct(
    [
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("source_uri", pa.string(), nullable=False),
        pa.field("source_revision", pa.string(), nullable=False),
        pa.field("artifact_sha256", pa.string(), nullable=False),
        pa.field("locator", pa.string(), nullable=False),
        pa.field("source_record_id", pa.string(), nullable=False),
    ]
)

ENTITY_SCHEMA = pa.schema(
    [
        ("schema_version", pa.string()),
        ("entity_id", pa.string()),
        ("display_name", pa.string()),
        ("representation", pa.string()),
        ("identity_resolution_status", pa.string()),
        ("deployment_id", pa.string()),
        ("application_family", pa.string()),
        ("source_case_id", pa.string()),
        ("collection_group_id", pa.string()),
        ("attributes", pa.map_(pa.string(), pa.string())),
        ("provenance", PROVENANCE_TYPE),
    ]
)

OBSERVATION_SCHEMA = pa.schema(
    [
        ("schema_version", pa.string()),
        ("observation_id", pa.string()),
        ("window_id", pa.string()),
        ("entity_id", pa.string()),
        ("timestamp_unix_seconds", pa.int64()),
        ("signal_kind", pa.string()),
        ("values", pa.map_(pa.string(), pa.float64())),
        ("payload", pa.string()),
        ("observation_mask", pa.map_(pa.string(), pa.string())),
        ("measurement_age_seconds", pa.float64()),
        ("deployment_id", pa.string()),
        ("collection_group_id", pa.string()),
        ("provenance", PROVENANCE_TYPE),
    ]
)

RELATION_SCHEMA = pa.schema(
    [
        ("schema_version", pa.string()),
        ("relation_id", pa.string()),
        ("source_entity_id", pa.string()),
        ("target_entity_id", pa.string()),
        ("relation_type", pa.string()),
        ("valid_from_unix_seconds", pa.int64()),
        ("valid_to_unix_seconds", pa.int64()),
        ("deployment_id", pa.string()),
        ("evidence_ids", pa.list_(pa.string())),
        ("provenance", PROVENANCE_TYPE),
    ]
)

LABEL_SCHEMA = pa.schema(
    [
        ("schema_version", pa.string()),
        ("label_id", pa.string()),
        ("target_type", pa.string()),
        ("target_id", pa.string()),
        ("target_entity_id", pa.string()),
        ("value", pa.string()),
        ("label_source", pa.string()),
        ("verification_status", pa.string()),
        ("evidence_ids", pa.list_(pa.string())),
        ("deployment_id", pa.string()),
        ("collection_group_id", pa.string()),
        ("provenance", PROVENANCE_TYPE),
    ]
)

SPLIT_SCHEMA = pa.schema(
    [
        ("capture_id", pa.string()),
        ("group_id", pa.string()),
        ("split", pa.string()),
    ]
)

INCIDENT_SCHEMA = pa.schema(
    [
        ("schema_version", pa.string()),
        ("incident_id", pa.string()),
        ("source_case_id", pa.string()),
        ("application_family", pa.string()),
        ("collection_group_id", pa.string()),
        ("deployment_id", pa.string()),
        ("fault_start_time_unix_seconds", pa.int64()),
        ("fault_end_time_unix_seconds", pa.int64()),
        ("recovery_status", pa.string()),
        ("provenance", PROVENANCE_TYPE),
    ]
)

ACTION_SCHEMA = pa.schema(
    [
        ("schema_version", pa.string()),
        ("action_id", pa.string()),
        ("incident_id", pa.string()),
        ("target_entity_id", pa.string()),
        ("action_type", pa.string()),
        ("deployment_id", pa.string()),
        ("timestamp_unix_seconds", pa.int64()),
        ("outcome", pa.string()),
        ("evidence_ids", pa.list_(pa.string())),
        ("provenance", PROVENANCE_TYPE),
    ]
)
