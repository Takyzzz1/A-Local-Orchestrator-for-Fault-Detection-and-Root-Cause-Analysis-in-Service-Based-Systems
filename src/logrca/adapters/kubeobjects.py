from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import yaml

import logrca.schema as schema_module
from logrca.schema import (
    ACTION_SCHEMA,
    ENTITY_SCHEMA,
    INCIDENT_SCHEMA,
    LABEL_SCHEMA,
    OBSERVATION_SCHEMA,
    RELATION_SCHEMA,
    SCHEMA_VERSION,
    SPLIT_SCHEMA,
)

SOURCE_ID = "KubeObjects"
SOURCE_URI = "https://github.com/TheGrella/KubeObjects"
SOURCE_REVISION = "ebd62dd2b4114eef52b3263c4a9a01fbbb059ce5"
ARTIFACT_SHA256 = "f5e07c68f5fa0d4663463b7c2172431b139a5619aec73969a2c1fc2663e376e0"
README_SHA256 = "44179461f5e0db9725b955549881941a2004eabe6a84219d116ca82ef9854e17"
LICENSE_SHA256 = "96a394a651a93c02c2d561f6584c77d5f730088d82341b6fe8f010dc075f8efd"
SEED = 1305
OUTPUT_FILES = (
    "entities.parquet",
    "observations.parquet",
    "relations.parquet",
    "labels.parquet",
    "splits.parquet",
    "incidents.parquet",
    "actions.parquet",
    "class-coverage.csv",
    "metrics.json",
)

KIND_TO_ENTITY_TYPE = {
    "Application": "Application",
    "Component": "Component",
    "Service": "KubernetesService",
    "Pod": "Pod",
    "Deployment": "Deployment",
    "ReplicaSet": "ReplicaSet",
    "Namespace": "Namespace",
    "Node": "Node",
    "ConfigMap": "ConfigMap",
    "StatefulSet": "StatefulSet",
    "DaemonSet": "DaemonSet",
    "Job": "Job",
    "CronJob": "CronJob",
    "HorizontalPodAutoscaler": "HorizontalPodAutoscaler",
    "ResourceQuota": "ResourceQuota",
    "NetworkPolicy": "NetworkPolicy",
    "Ingress": "Ingress",
    "PersistentVolumeClaim": "PersistentVolumeClaim",
    "PersistentVolume": "PersistentVolume",
    "StorageClass": "StorageClass",
    "Secret": "Secret",
    "ServiceAccount": "ServiceAccount",
    "Role": "Role",
    "ClusterRole": "Role",
    "RoleBinding": "RoleBinding",
    "ClusterRoleBinding": "RoleBinding",
    "Certificate": "Certificate",
    "Gateway": "Gateway",
    "Database": "Database",
    "Queue": "Queue",
    "Topic": "Topic",
    "Table": "Table",
    "Route": "Route",
    "Subnet": "Subnet",
    "Firewall": "Firewall",
    "VirtualNetwork": "VirtualNetwork",
    "Policy": "Policy",
    "Tenant": "Tenant",
    "Workflow": "Workflow",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_id(namespace: str, *parts: str) -> str:
    if not namespace or any(not isinstance(part, str) or not part for part in parts):
        raise ValueError("stable identity parts must be non-empty strings")
    return hashlib.sha256("\0".join((namespace, *parts)).encode("utf-8")).hexdigest()


def _git_head(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _load_class_mapping(project_root: Path) -> tuple[dict[str, int], str]:
    mapping_path = project_root / "configs" / "class-mapping.json"
    ontology_path = project_root / "configs" / "ontology.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    ontology_hash = _sha256_file(ontology_path)
    if mapping["ontology_sha256"] != ontology_hash:
        raise ValueError("ontology checksum differs from the preserved class mapping")
    class_ids = {
        name: int(class_id) for class_id, name in mapping["class_ids"].items()
    }
    if len(class_ids) != 100:
        raise ValueError("official 100-class mapping is malformed")
    return class_ids, ontology_hash


def _assert_source_inputs(source_root: Path) -> dict[str, str]:
    expected_hashes = {
        "kubeobjects.arrow": ARTIFACT_SHA256,
        "README.md": README_SHA256,
        "LICENSE.md": LICENSE_SHA256,
    }
    missing = [
        name for name in expected_hashes if not (source_root / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "missing pinned KubeObjects inputs: " + ", ".join(missing)
        )

    actual_hashes = {
        name: _sha256_file(source_root / name) for name in expected_hashes
    }
    for name, expected in expected_hashes.items():
        if actual_hashes[name] != expected:
            raise ValueError(f"KubeObjects source checksum mismatch: {name}")

    license_text = (source_root / "LICENSE.md").read_text(encoding="utf-8")
    if "CC BY 4.0" not in license_text:
        raise ValueError("KubeObjects dataset license evidence is not CC BY 4.0")
    return actual_hashes


def _split_for_group(repository_hash: str) -> str:
    digest = hashlib.sha256(
        f"{SEED}\0{SOURCE_REVISION}\0{repository_hash}".encode("utf-8")
    ).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def _source_provenance(
    artifact_sha256: str,
    row_index: int,
    json_pointer: str | None = None,
) -> dict[str, str]:
    source_record_id = f"arrow-row-{row_index}"
    locator = f"k8s_dataset/data-00000-of-00001.arrow#row={row_index}"
    if json_pointer is not None:
        source_record_id = f"{source_record_id}#{json_pointer}"
        locator = f"{locator}#{json_pointer}"
    return {
        "source_id": SOURCE_ID,
        "source_uri": SOURCE_URI,
        "source_revision": SOURCE_REVISION,
        "artifact_sha256": artifact_sha256,
        "locator": locator,
        "source_record_id": source_record_id,
    }


def _nested_pod_specs(content: str) -> list[tuple[str, str]]:
    document = yaml.safe_load(content)
    if not isinstance(document, dict) or document.get("kind") != "Pod":
        return []
    spec = document.get("spec")
    if not isinstance(spec, dict):
        return []
    declarations: list[tuple[str, str]] = []
    for field in ("containers", "initContainers", "ephemeralContainers"):
        entries = spec.get(field, [])
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise ValueError(f"Pod spec {field} must be a YAML list")
        for index, entry in enumerate(entries):
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("name"), str)
                or not entry["name"].strip()
            ):
                continue
            declarations.append(("Container", f"/spec/{field}/{index}"))
    entries = spec.get("volumes", [])
    if entries is not None:
        if not isinstance(entries, list):
            raise ValueError("Pod spec volumes must be a YAML list")
        for index, entry in enumerate(entries):
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("name"), str)
                or not entry["name"].strip()
            ):
                continue
            declarations.append(("Volume", f"/spec/volumes/{index}"))
    return declarations


MANIFEST_FEATURE_KEYS = (
    "spec_mapping_nodes",
    "spec_list_items",
    "spec_numeric_scalars",
    "spec_boolean_scalars",
    "spec_string_scalars",
    "spec_max_depth",
    "spec_max_list_length",
)
MANIFEST_STRUCTURE_FEATURE_KEYS = (
    "manifest_mapping_nodes",
    "manifest_list_items",
    "manifest_numeric_scalars",
    "manifest_boolean_scalars",
    "manifest_string_scalars",
    "manifest_max_depth",
    "manifest_max_list_length",
)
MANIFEST_METADATA_FEATURE_KEYS = (
    *MANIFEST_STRUCTURE_FEATURE_KEYS,
    "metadata_label_count",
    "metadata_annotation_count",
    "metadata_owner_reference_count",
    "metadata_finalizer_count",
)
_EXCLUDED_SPEC_KEYS = {
    "annotations",
    "args",
    "command",
    "data",
    "env",
    "image",
    "labels",
    "managedfields",
    "name",
    "namespace",
    "ownerreferences",
    "password",
    "privatekey",
    "resourceversion",
    "secret",
    "stringdata",
    "token",
    "uid",
    "value",
}


def _summarize_spec(value: Any) -> dict[str, float]:
    totals = {
        "spec_mapping_nodes": 0.0,
        "spec_list_items": 0.0,
        "spec_numeric_scalars": 0.0,
        "spec_boolean_scalars": 0.0,
        "spec_string_scalars": 0.0,
        "spec_max_depth": 0.0,
        "spec_max_list_length": 0.0,
    }
    if not isinstance(value, (dict, list)):
        return totals

    pending = [(value, 0)]
    visited_containers: set[int] = set()
    while pending:
        current, depth = pending.pop()
        totals["spec_max_depth"] = max(totals["spec_max_depth"], float(depth))
        if isinstance(current, dict):
            if id(current) in visited_containers:
                continue
            visited_containers.add(id(current))
            totals["spec_mapping_nodes"] += 1.0
            for key, child in current.items():
                if str(key).replace("_", "").lower() in _EXCLUDED_SPEC_KEYS:
                    continue
                pending.append((child, depth + 1))
        elif isinstance(current, list):
            if id(current) in visited_containers:
                continue
            visited_containers.add(id(current))
            totals["spec_list_items"] += float(len(current))
            totals["spec_max_list_length"] = max(
                totals["spec_max_list_length"], float(len(current))
            )
            pending.extend((child, depth + 1) for child in current)
        elif isinstance(current, bool):
            totals["spec_boolean_scalars"] += 1.0
        elif isinstance(current, int):
            totals["spec_numeric_scalars"] += 1.0
        elif isinstance(current, float) and math.isfinite(current):
            totals["spec_numeric_scalars"] += 1.0
        elif isinstance(current, str):
            totals["spec_string_scalars"] += 1.0
    return totals


def _manifest_spec_features(
    content: str,
    expected_kind: str,
    expected_name: str,
    json_pointer: str | None = None,
) -> dict[str, float] | None:
    return _manifest_features(
        content,
        expected_kind,
        expected_name,
        json_pointer=json_pointer,
        feature_keys=MANIFEST_FEATURE_KEYS,
        include_configmap_data=False,
    )


def _manifest_structure_features(
    content: str,
    expected_kind: str,
    expected_name: str,
    json_pointer: str | None = None,
    include_metadata_structure: bool = False,
) -> dict[str, float] | None:
    return _manifest_features(
        content,
        expected_kind,
        expected_name,
        json_pointer=json_pointer,
        feature_keys=MANIFEST_STRUCTURE_FEATURE_KEYS,
        include_configmap_data=True,
        include_metadata_structure=include_metadata_structure,
    )


def _manifest_full_structure_features(
    content: str,
    expected_kind: str,
    expected_name: str,
    json_pointer: str | None = None,
    include_metadata_structure: bool = False,
) -> dict[str, float] | None:
    if expected_kind == "ConfigMap":
        return _manifest_structure_features(
            content,
            expected_kind,
            expected_name,
            json_pointer=json_pointer,
            include_metadata_structure=include_metadata_structure,
        )
    return _manifest_features(
        content,
        expected_kind,
        expected_name,
        json_pointer=json_pointer,
        feature_keys=MANIFEST_STRUCTURE_FEATURE_KEYS,
        include_configmap_data=False,
        include_full_manifest=True,
        include_metadata_structure=include_metadata_structure,
    )


def _manifest_metadata_structure_features(
    content: str,
    expected_kind: str,
    expected_name: str,
    json_pointer: str | None = None,
) -> dict[str, float] | None:
    return _manifest_full_structure_features(
        content,
        expected_kind,
        expected_name,
        json_pointer=json_pointer,
        include_metadata_structure=True,
    )


def _manifest_features(
    content: str,
    expected_kind: str,
    expected_name: str,
    json_pointer: str | None,
    feature_keys: tuple[str, ...],
    include_configmap_data: bool,
    include_full_manifest: bool = False,
    include_metadata_structure: bool = False,
) -> dict[str, float] | None:
    try:
        documents = list(yaml.safe_load_all(content))
    except yaml.YAMLError:
        return None

    candidates = []
    for document in documents:
        if not isinstance(document, dict):
            continue
        if document.get("kind") == "List" and isinstance(document.get("items"), list):
            candidates.extend(item for item in document["items"] if isinstance(item, dict))
        else:
            candidates.append(document)
    document = next(
        (
            candidate
            for candidate in candidates
            if candidate.get("kind") == expected_kind
            and isinstance(candidate.get("metadata"), dict)
            and candidate["metadata"].get("name") == expected_name
        ),
        None,
    )
    if document is None:
        return None

    def finalize(features: dict[str, float]) -> dict[str, float] | None:
        if not include_metadata_structure:
            return features
        metadata = document.get("metadata")
        if not isinstance(metadata, dict):
            return None
        metadata_fields = (
            ("labels", "metadata_label_count", dict),
            ("annotations", "metadata_annotation_count", dict),
            ("ownerReferences", "metadata_owner_reference_count", list),
            ("finalizers", "metadata_finalizer_count", list),
        )
        for field_name, _, expected_type in metadata_fields:
            value = metadata.get(field_name)
            if value is not None and not isinstance(value, expected_type):
                return None
        return {
            **features,
            **{
                feature_name: float(len(metadata[field_name]))
                if isinstance(metadata.get(field_name), expected_type)
                else 0.0
                for field_name, feature_name, expected_type in metadata_fields
            },
        }

    if json_pointer is None and include_full_manifest:
        safe_document = {
            key: value
            for key, value in document.items()
            if str(key).replace("_", "").lower()
            not in {"apiversion", "kind", "metadata", "status"}
        }
        if not safe_document and not include_metadata_structure:
            return None
        summarized = _summarize_spec(safe_document)
        return finalize(
            {
                feature_name: summarized[legacy_name]
                for feature_name, legacy_name in zip(feature_keys, MANIFEST_FEATURE_KEYS)
            }
        )
    if json_pointer is None:
        spec = document.get("spec")
        if isinstance(spec, (dict, list)):
            summarized = _summarize_spec(spec)
        elif include_configmap_data and expected_kind == "ConfigMap":
            data_sections = [
                document[key]
                for key in ("data", "binaryData")
                if isinstance(document.get(key), dict)
            ]
            if not data_sections and not include_metadata_structure:
                return None
            summarized = _summarize_spec(data_sections)
        else:
            if not include_metadata_structure:
                return None
            summarized = _summarize_spec({})
        return finalize(
            {
                feature_name: summarized[legacy_name]
                for feature_name, legacy_name in zip(feature_keys, MANIFEST_FEATURE_KEYS)
            }
        )

    current: Any = document
    for part in json_pointer.strip("/").split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(current, dict):
            if part not in current:
                return None
            current = current[part]
        else:
            return None
    summarized = _summarize_spec(current)
    return finalize(
        {
            feature_name: summarized[legacy_name]
            for feature_name, legacy_name in zip(feature_keys, MANIFEST_FEATURE_KEYS)
        }
    )


def _extract_records(
    source_root: Path,
    artifact_sha256: str,
    class_ids: dict[str, int],
    include_nested_specs: bool = False,
    include_manifest_features: bool = False,
    include_configmap_data_features: bool = False,
    include_full_manifest_features: bool = False,
    include_metadata_features: bool = False,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, str]],
    Counter[tuple[str, str]],
    Counter[str],
    list[dict[str, Any]],
]:
    source_path = source_root / "kubeobjects.arrow"
    required_columns = {
        "content",
        "kind",
        "metadata_name",
        "hash_author_repo",
    }
    entities: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    split_rows: list[dict[str, str]] = []
    class_split_counts: Counter[tuple[str, str]] = Counter()
    source_counts: Counter[str] = Counter()
    seen_content: dict[str, tuple[str, str]] = {}
    row_index = 0

    with pa.memory_map(str(source_path), "r") as source:
        reader = ipc.open_stream(source)
        missing_columns = required_columns.difference(reader.schema.names)
        if missing_columns:
            raise ValueError(
                "KubeObjects Arrow stream lacks required columns: "
                + ", ".join(sorted(missing_columns))
            )
        column_indexes = {
            name: reader.schema.get_field_index(name)
            for name in required_columns
        }

        for batch in reader:
            columns = {
                name: batch.column(index).to_pylist()
                for name, index in column_indexes.items()
            }
            for offset in range(batch.num_rows):
                source_counts["source_rows"] += 1
                current_index = row_index
                row_index += 1

                kind = columns["kind"][offset]
                name = columns["metadata_name"][offset]
                repository_hash = columns["hash_author_repo"][offset]
                content = columns["content"][offset]

                if not isinstance(kind, str) or not kind.strip():
                    source_counts["missing_kind_rows"] += 1
                    continue
                entity_type = KIND_TO_ENTITY_TYPE.get(kind)
                if entity_type is None:
                    source_counts["unsupported_kind_rows"] += 1
                    continue
                source_counts["mapped_kind_rows"] += 1
                if not isinstance(name, str) or not name.strip():
                    source_counts["missing_name_rows"] += 1
                    continue
                if not isinstance(repository_hash, str) or not repository_hash.strip():
                    source_counts["missing_repository_group_rows"] += 1
                    continue

                source_counts["mapped_records_before_deduplication"] += 1
                if isinstance(content, str) and content:
                    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
                    existing = seen_content.get(content_hash)
                    if existing is not None:
                        if existing != (kind, name):
                            raise ValueError(
                                "identical KubeObjects manifest content has conflicting "
                                "kind/name metadata"
                            )
                        source_counts["exact_manifest_duplicates_removed"] += 1
                        continue
                    seen_content[content_hash] = (kind, name)

                split = _split_for_group(repository_hash)
                collection_group_id = _stable_id(
                    "KubeObjects/repository-group",
                    SOURCE_REVISION,
                    repository_hash,
                )
                entity_id = _stable_id(
                    "KubeObjects/source-record",
                    SOURCE_REVISION,
                    str(current_index),
                )
                provenance = _source_provenance(artifact_sha256, current_index)
                entities.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "entity_id": entity_id,
                        "display_name": name.strip(),
                        "representation": "declarative_kubernetes_object",
                        "identity_resolution_status": "source_record_scoped",
                        "deployment_id": None,
                        "application_family": None,
                        "source_case_id": None,
                        "collection_group_id": collection_group_id,
                        "attributes": None,
                        "provenance": provenance,
                    }
                )
                labels.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "label_id": _stable_id(
                            "LogRCA/label/entity-type",
                            entity_id,
                            entity_type,
                        ),
                        "target_type": "entity_type",
                        "target_id": entity_id,
                        "target_entity_id": entity_id,
                        "value": entity_type,
                        "label_source": "rule",
                        "verification_status": "source_declared_kind",
                        "evidence_ids": [
                            f"{provenance['source_record_id']}:kind"
                        ],
                        "deployment_id": None,
                        "collection_group_id": collection_group_id,
                        "provenance": provenance,
                    }
                )
                split_rows.append(
                    {
                        "capture_id": entity_id,
                        "group_id": collection_group_id,
                        "split": split,
                    }
                )
                class_split_counts[(entity_type, split)] += 1
                source_counts["labeled_declarative_records"] += 1

                if include_manifest_features:
                    feature_extractor = (
                        _manifest_metadata_structure_features
                        if include_metadata_features
                        else _manifest_full_structure_features
                        if include_full_manifest_features
                        else _manifest_structure_features
                        if include_configmap_data_features
                        else _manifest_spec_features
                    )
                    features = (
                        feature_extractor(content, kind, name)
                        if isinstance(content, str) and content
                        else None
                    )
                    if features is None:
                        source_counts["manifest_feature_parse_or_match_failures"] += 1
                    else:
                        observations.append(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "observation_id": _stable_id(
                                    "KubeObjects/manifest-structure-observation",
                                    SOURCE_REVISION,
                                    str(current_index),
                                ),
                                "window_id": None,
                                "entity_id": entity_id,
                                "timestamp_unix_seconds": None,
                                "signal_kind": "declarative_manifest_structure",
                                "values": list(features.items()),
                                "payload": None,
                                "observation_mask": [
                                    (feature_name, "observed")
                                    for feature_name in features
                                ],
                                "measurement_age_seconds": None,
                                "deployment_id": None,
                                "collection_group_id": collection_group_id,
                                "provenance": provenance,
                            }
                        )
                        source_counts["manifest_featured_root_records"] += 1

                if include_nested_specs and kind == "Pod":
                    if not isinstance(content, str) or not content:
                        source_counts["pod_manifest_content_missing"] += 1
                        continue
                    try:
                        declarations = _nested_pod_specs(content)
                    except yaml.YAMLError as error:
                        raise ValueError(
                            f"invalid Pod YAML at KubeObjects source row {current_index}"
                        ) from error
                    source_counts["pod_manifests_parsed"] += 1
                    if not declarations:
                        source_counts["pod_manifests_without_nested_specs"] += 1
                    for nested_type, json_pointer in declarations:
                        nested_id = _stable_id(
                            "KubeObjects/nested-declaration",
                            SOURCE_REVISION,
                            str(current_index),
                            json_pointer,
                        )
                        nested_provenance = _source_provenance(
                            artifact_sha256, current_index, json_pointer
                        )
                        nested_representation = (
                            "declarative_container_spec"
                            if nested_type == "Container"
                            else "declarative_volume_spec"
                        )
                        entities.append(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "entity_id": nested_id,
                                "display_name": None,
                                "representation": nested_representation,
                                "identity_resolution_status": (
                                    "parent_manifest_scoped"
                                ),
                                "deployment_id": None,
                                "application_family": None,
                                "source_case_id": None,
                                "collection_group_id": collection_group_id,
                                "attributes": None,
                                "provenance": nested_provenance,
                            }
                        )
                        labels.append(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "label_id": _stable_id(
                                    "LogRCA/label/entity-type",
                                    nested_id,
                                    nested_type,
                                ),
                                "target_type": "entity_type",
                                "target_id": nested_id,
                                "target_entity_id": nested_id,
                                "value": nested_type,
                                "label_source": "rule",
                                "verification_status": (
                                    "source_declared_pod_spec"
                                ),
                                "evidence_ids": [
                                    f"{nested_provenance['source_record_id']}:entity_type"
                                ],
                                "deployment_id": None,
                                "collection_group_id": collection_group_id,
                                "provenance": nested_provenance,
                            }
                        )
                        split_rows.append(
                            {
                                "capture_id": nested_id,
                                "group_id": collection_group_id,
                                "split": split,
                            }
                        )
                        relations.append(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "relation_id": _stable_id(
                                    "KubeObjects/declaration-relation",
                                    SOURCE_REVISION,
                                    entity_id,
                                    nested_id,
                                ),
                                "source_entity_id": entity_id,
                                "target_entity_id": nested_id,
                                "relation_type": "declares",
                                "valid_from_unix_seconds": None,
                                "valid_to_unix_seconds": None,
                                "deployment_id": None,
                                "evidence_ids": [
                                    f"{nested_provenance['source_record_id']}:declaration"
                                ],
                                "provenance": nested_provenance,
                            }
                        )
                        class_split_counts[(nested_type, split)] += 1
                        source_counts[f"nested_{nested_type.lower()}_spec_records"] += 1
                        source_counts["labeled_declarative_records"] += 1
                        if include_manifest_features:
                            feature_extractor = (
                                _manifest_structure_features
                                if include_configmap_data_features
                                else _manifest_spec_features
                            )
                            nested_features = feature_extractor(
                                content, kind, name, json_pointer
                            )
                            if nested_features is not None and include_metadata_features:
                                nested_features.update(
                                    {
                                        feature_name: 0.0
                                        for feature_name in MANIFEST_METADATA_FEATURE_KEYS[
                                            len(MANIFEST_STRUCTURE_FEATURE_KEYS) :
                                        ]
                                    }
                                )
                            if nested_features is None:
                                source_counts[
                                    "manifest_feature_parse_or_match_failures"
                                ] += 1
                            else:
                                observations.append(
                                    {
                                        "schema_version": SCHEMA_VERSION,
                                        "observation_id": _stable_id(
                                            "KubeObjects/manifest-structure-observation",
                                            SOURCE_REVISION,
                                            str(current_index),
                                            json_pointer,
                                        ),
                                        "window_id": None,
                                        "entity_id": nested_id,
                                        "timestamp_unix_seconds": None,
                                        "signal_kind": "declarative_manifest_structure",
                                        "values": list(nested_features.items()),
                                        "payload": None,
                                        "observation_mask": [
                                            (feature_name, "observed")
                                            for feature_name in nested_features
                                        ],
                                        "measurement_age_seconds": None,
                                        "deployment_id": None,
                                        "collection_group_id": collection_group_id,
                                        "provenance": nested_provenance,
                                    }
                                )
                                source_counts["manifest_featured_nested_records"] += 1

    if not entities:
        raise ValueError("KubeObjects extraction produced no supported labeled records")
    if set(class_split_counts) and any(
        class_name not in class_ids
        for class_name, _ in class_split_counts
    ):
        raise ValueError("KubeObjects kind mapping references a class outside the ontology")
    return (
        entities,
        labels,
        relations,
        split_rows,
        class_split_counts,
        source_counts,
        observations,
    )


def _write_parquet(
    path: Path,
    rows: list[dict[str, Any]],
    schema: pa.Schema,
) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _write_class_coverage(
    path: Path,
    project_root: Path,
    class_ids: dict[str, int],
    class_split_counts: Counter[tuple[str, str]],
) -> None:
    ontology = json.loads(
        (project_root / "configs" / "ontology.json").read_text(encoding="utf-8")
    )
    class_names = [row["id"] for row in ontology["types"]]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "class_id",
                "entity_type",
                "source_id",
                "train_source_labeled_records",
                "validation_source_labeled_records",
                "test_source_labeled_records",
                "train_independent_runtime_entities",
                "validation_independent_runtime_entities",
                "test_independent_runtime_entities",
                "label_source",
                "coverage_status",
            ],
        )
        writer.writeheader()
        for class_name in class_names:
            class_total = sum(
                class_split_counts[(class_name, split)]
                for split in ("train", "validation", "test")
            )
            writer.writerow(
                {
                    "class_id": class_ids[class_name],
                    "entity_type": class_name,
                    "source_id": SOURCE_ID if class_total else "",
                    "train_source_labeled_records": class_split_counts[
                        (class_name, "train")
                    ],
                    "validation_source_labeled_records": class_split_counts[
                        (class_name, "validation")
                    ],
                    "test_source_labeled_records": class_split_counts[
                        (class_name, "test")
                    ],
                    "train_independent_runtime_entities": 0,
                    "validation_independent_runtime_entities": 0,
                    "test_independent_runtime_entities": 0,
                    "label_source": "rule" if class_total else "",
                    "coverage_status": (
                        "source_labeled_declarative_records_only"
                        if class_total
                        else "not_supported_by_this_source"
                    ),
                }
            )


def build_dataset(project_root: Path, output_dir_name: str = "kubeobjects") -> Path:
    source_root = project_root / "data" / "raw" / "kubeobjects"
    if output_dir_name not in {
        "kubeobjects",
        "kubeobjects-expanded",
        "kubeobjects-expanded-v2",
        "kubeobjects-expanded-v3",
        "kubeobjects-expanded-v4",
        "kubeobjects-expanded-v5",
        "kubeobjects-expanded-v6",
    }:
        raise ValueError(f"unsupported immutable KubeObjects output: {output_dir_name}")
    include_nested_specs = output_dir_name in {
        "kubeobjects-expanded-v2",
        "kubeobjects-expanded-v3",
        "kubeobjects-expanded-v4",
        "kubeobjects-expanded-v5",
        "kubeobjects-expanded-v6",
    }
    include_manifest_features = output_dir_name in {
        "kubeobjects-expanded-v3",
        "kubeobjects-expanded-v4",
        "kubeobjects-expanded-v5",
        "kubeobjects-expanded-v6",
    }
    include_configmap_data_features = output_dir_name in {
        "kubeobjects-expanded-v4",
        "kubeobjects-expanded-v5",
        "kubeobjects-expanded-v6",
    }
    include_full_manifest_features = output_dir_name == "kubeobjects-expanded-v5"
    include_metadata_features = output_dir_name == "kubeobjects-expanded-v6"
    output_path = project_root / "data" / "processed" / output_dir_name
    staging_path = output_path.with_name(output_path.name + ".staging")
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(
            "refusing to overwrite an existing dataset or staging directory: "
            f"{output_path if output_path.exists() else staging_path}"
        )

    source_hashes = _assert_source_inputs(source_root)
    class_ids, ontology_hash = _load_class_mapping(project_root)
    (
        entities,
        labels,
        relations,
        split_rows,
        class_split_counts,
        source_counts,
        observations,
    ) = _extract_records(
        source_root,
        source_hashes["kubeobjects.arrow"],
        class_ids,
        include_nested_specs=include_nested_specs,
        include_manifest_features=include_manifest_features,
        include_configmap_data_features=include_configmap_data_features,
        include_full_manifest_features=include_full_manifest_features,
        include_metadata_features=include_metadata_features,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path.mkdir(parents=True)

    _write_parquet(staging_path / "entities.parquet", entities, ENTITY_SCHEMA)
    _write_parquet(staging_path / "labels.parquet", labels, LABEL_SCHEMA)
    _write_parquet(staging_path / "splits.parquet", split_rows, SPLIT_SCHEMA)
    _write_parquet(
        staging_path / "observations.parquet", observations, OBSERVATION_SCHEMA
    )
    _write_parquet(staging_path / "relations.parquet", relations, RELATION_SCHEMA)
    _write_parquet(staging_path / "incidents.parquet", [], INCIDENT_SCHEMA)
    _write_parquet(staging_path / "actions.parquet", [], ACTION_SCHEMA)
    _write_class_coverage(
        staging_path / "class-coverage.csv",
        project_root,
        class_ids,
        class_split_counts,
    )

    split_rows_by_name = Counter(row["split"] for row in split_rows)
    groups_by_split = {
        split: len(
            {
                row["group_id"]
                for row in split_rows
                if row["split"] == split
            }
        )
        for split in ("train", "validation", "test")
    }
    class_counts = {
        class_name: {
            split: class_split_counts[(class_name, split)]
            for split in ("train", "validation", "test")
        }
        for class_name in sorted(
            {name for name, _ in class_split_counts},
            key=lambda name: class_ids[name],
        )
    }
    counts = {
        **dict(source_counts),
        "source_repository_groups_by_split": groups_by_split,
        "labeled_records_by_split": dict(sorted(split_rows_by_name.items())),
        "labeled_records_by_class_and_split": class_counts,
        "supported_class_count": len(class_counts),
        "independent_runtime_entities": 0,
        "observation_records": len(observations),
        "relation_records": 0,
        "incident_records": 0,
        "action_records": 0,
    }
    dataset_id = (
        "KubeObjects-declarative-gnn0-development-v6"
        if include_metadata_features
        else "KubeObjects-declarative-gnn0-development-v5"
        if include_full_manifest_features
        else "KubeObjects-declarative-gnn0-development-v4"
        if include_configmap_data_features
        else "KubeObjects-declarative-gnn0-development-v3"
        if include_manifest_features
        else (
            "KubeObjects-declarative-gnn0-development-v2"
            if include_nested_specs
            else "KubeObjects-declarative-gnn0-development"
        )
    )
    counts["relation_records"] = len(relations)
    metrics = {
        "dataset_id": dataset_id,
        "seed": SEED,
        "git_head": _git_head(project_root),
        "counts": counts,
    }
    (staging_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if include_metadata_features:
        manifest_derivation = (
            "Generic structural counts plus counts of metadata labels, "
            "annotations, ownerReferences, and finalizers. Metadata keys and values "
            "are excluded; ConfigMap data and binaryData contribute shape counts only."
        )
    elif include_configmap_data_features:
        if include_full_manifest_features:
            manifest_derivation = (
                "Generic structural counts from the matching object, excluding kind, "
                "apiVersion, metadata, status, data, and scalar contents. ConfigMap "
                "data/binaryData contribute only container counts and scalar types; "
                "no keys or values are emitted."
            )
        else:
            manifest_derivation = (
                "Generic structural counts from the matching object's spec; "
                "ConfigMap data/binaryData values contribute only container counts "
                "and scalar types. No keys or values are emitted."
            )
    else:
        manifest_derivation = "Generic counts from the matching object's spec only."
    if not include_metadata_features:
        manifest_derivation += (
            " No kind, apiVersion, metadata, names, labels, annotations, images, "
            "env values, secrets, or scalar contents are emitted."
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "source": {
            "id": SOURCE_ID,
            "uri": SOURCE_URI,
            "revision": SOURCE_REVISION,
            "artifact_uri": (
                "https://github.com/TheGrella/KubeObjects/blob/"
                f"{SOURCE_REVISION}/k8s_dataset/data-00000-of-00001.arrow"
            ),
            "author": "Matteo Grella",
            "license": "CC BY 4.0",
            "license_evidence_uri": (
                "https://github.com/TheGrella/KubeObjects/blob/"
                f"{SOURCE_REVISION}/LICENSE.md"
            ),
            "license_notes": (
                "The source README states collected repositories use permissive "
                "licenses. The Arrow rows do not contain per-repository license "
                "or author fields; raw YAML is not copied into the normalized bundle."
            ),
        },
        "seed": SEED,
        "git_head": _git_head(project_root),
        "generator": {
            "command": ["python", "main.py", f"build-{output_dir_name}"],
            "python_version": platform.python_version(),
            "pyarrow_version": pa.__version__,
            "adapter_sha256": _sha256_file(Path(__file__)),
            "schema_sha256": _sha256_file(Path(schema_module.__file__)),
            "class_mapping_sha256": _sha256_file(
                project_root / "configs" / "class-mapping.json"
            ),
        },
        "ontology_sha256": ontology_hash,
        "split_policy": {
            "group_key": "hash_author_repo",
            "method": "deterministic SHA-256 bucket by source repository group",
            "seed": SEED,
            "target_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
            "repository_groups_by_split": groups_by_split,
            "group_leakage": False,
            "test_access": "reserved; not used for model selection or tuning",
        },
        "extraction_policy": {
            "label_rule": "Explicit Kubernetes kind-to-ontology mapping only.",
            "kind_mapping": dict(sorted(KIND_TO_ENTITY_TYPE.items())),
            "label_source": "rule from source-declared kind field",
            "entity_type_label_is_a_feature": False,
            "representation": "declarative Kubernetes object; not runtime telemetry",
            "identity": (
                "root records are source-record scoped; nested Pod-spec records "
                "are parent-manifest scoped. No runtime UID or independent runtime "
                "identity is asserted"
            ),
            "namespace": (
                "source metadata_namespace is not used because the source README "
                "documents a synthetic default when namespace is absent"
            ),
            "features": (
                "kind, raw YAML, repository metadata and container image values "
                "are excluded from entity attributes"
            ),
            "duplicate_policy": (
                "exact duplicate manifest content is deduplicated by SHA-256 "
                "before splitting"
            ),
            "unsupported_kinds": "excluded and counted; no heuristic type guessing",
            "nested_specs": (
                "For V2 only, Container and Volume declarations are extracted from "
                "source-declared Pod spec paths. Their IDs are scoped to the parent "
                "manifest; raw names, images and YAML are not features."
                if include_nested_specs
                else "not extracted in this immutable bundle"
            ),
            "relations": (
                "V2 declares nested Container/Volume spec records from their parent "
                "Pod manifest using source-pointer evidence. These are declaration "
                "links, not runtime topology."
                if include_nested_specs
                else "not present in this declarative-object source; empty table emitted"
            ),
            "observations": (
                {
                    "signal_kind": "declarative_manifest_structure",
                    "fields": list(
                        MANIFEST_METADATA_FEATURE_KEYS
                        if include_metadata_features
                        else MANIFEST_STRUCTURE_FEATURE_KEYS
                        if include_configmap_data_features
                        else MANIFEST_FEATURE_KEYS
                    ),
                    "derivation": manifest_derivation,
                    "timestamp": "null; declarative snapshots have no measurement time",
                    "parse_failures": source_counts.get(
                        "manifest_feature_parse_or_match_failures", 0
                    ),
                }
                if include_manifest_features
                else "not present in this immutable source bundle"
            ),
            "incidents_actions": (
                "not present in this declarative-object source; empty tables emitted"
            ),
        },
        "counts": counts,
        "source_inputs": source_hashes,
        "sha256": {
            name: _sha256_file(staging_path / name)
            for name in OUTPUT_FILES
        },
    }
    (staging_path / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    verify_dataset(staging_path)
    os.replace(staging_path, output_path)
    return output_path


def verify_dataset(dataset_path: Path) -> dict[str, Any]:
    manifest_path = dataset_path / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    project_root = dataset_path.resolve().parents[2]
    source_root = project_root / "data" / "raw" / "kubeobjects"

    for name, expected in manifest["sha256"].items():
        if _sha256_file(dataset_path / name) != expected:
            raise ValueError(f"derived dataset checksum mismatch: {name}")
    for name, expected in manifest["source_inputs"].items():
        if _sha256_file(source_root / name) != expected:
            raise ValueError(f"KubeObjects source input checksum mismatch: {name}")
    if _sha256_file(project_root / "configs" / "ontology.json") != manifest[
        "ontology_sha256"
    ]:
        raise ValueError("ontology checksum differs from dataset manifest")

    class_ids, _ = _load_class_mapping(project_root)
    entities = pq.read_table(dataset_path / "entities.parquet").to_pylist()
    labels = pq.read_table(dataset_path / "labels.parquet").to_pylist()
    splits = pq.read_table(dataset_path / "splits.parquet").to_pylist()
    entity_by_id = {row["entity_id"]: row for row in entities}
    if len(entity_by_id) != len(entities):
        raise ValueError("entity IDs are not unique")
    if len({row["label_id"] for row in labels}) != len(labels):
        raise ValueError("label IDs are not unique")
    if len({row["capture_id"] for row in splits}) != len(splits):
        raise ValueError("split table contains duplicate entity IDs")
    if len(labels) != len(entities) or len(splits) != len(entities):
        raise ValueError("entity, label and split record counts differ")

    split_by_group: dict[str, str] = {}
    split_by_entity: dict[str, str] = {}
    for row in splits:
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError(f"unexpected split: {row['split']}")
        previous = split_by_group.setdefault(row["group_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("repository group crosses data splits")
        split_by_entity[row["capture_id"]] = row["split"]
    if set(split_by_entity) != set(entity_by_id):
        raise ValueError("split references differ from extracted entity IDs")

    class_split_counts: Counter[tuple[str, str]] = Counter()
    for label in labels:
        entity = entity_by_id.get(label["target_entity_id"])
        expected_representation = (
            "declarative_kubernetes_object"
            if label["verification_status"] == "source_declared_kind"
            else {
                "Container": "declarative_container_spec",
                "Volume": "declarative_volume_spec",
            }.get(label["value"])
        )
        expected_identity_status = (
            "source_record_scoped"
            if label["verification_status"] == "source_declared_kind"
            else "parent_manifest_scoped"
        )
        if (
            entity is None
            or label["target_type"] != "entity_type"
            or label["target_id"] != label["target_entity_id"]
            or label["value"] not in class_ids
            or label["label_source"] != "rule"
            or label["verification_status"]
            not in {"source_declared_kind", "source_declared_pod_spec"}
            or label["collection_group_id"] != entity["collection_group_id"]
            or split_by_entity[label["target_entity_id"]]
            != split_by_group[label["collection_group_id"]]
            or entity["representation"] != expected_representation
            or entity["identity_resolution_status"] != expected_identity_status
        ):
            raise ValueError("invalid entity label or missing entity/split reference")
        attributes = dict(entity["attributes"] or [])
        if "kind" in attributes or "entity_type" in attributes:
            raise ValueError("entity labels or source kind leaked into model features")
        class_split_counts[
            (label["value"], split_by_entity[label["target_entity_id"]])
        ] += 1

    feature_version = (
        6
        if manifest["dataset_id"].endswith("-v6")
        else 5
        if manifest["dataset_id"].endswith("-v5")
        else 4
        if manifest["dataset_id"].endswith("-v4")
        else 3
        if manifest["dataset_id"].endswith("-v3")
        else 0
    )
    is_feature_bundle = feature_version in {3, 4, 5, 6}
    for table_name in ("incidents.parquet", "actions.parquet"):
        if pq.read_metadata(dataset_path / table_name).num_rows:
            raise ValueError(f"unsupported source data was synthesized in {table_name}")
    observations = pq.read_table(dataset_path / "observations.parquet").to_pylist()
    if not is_feature_bundle and observations:
        raise ValueError("observations are not supported in this immutable KubeObjects bundle")
    observation_ids: set[str] = set()
    observations_by_entity: Counter[str] = Counter()
    for observation in observations:
        values = dict(observation["values"] or [])
        masks = dict(observation["observation_mask"] or [])
        entity = entity_by_id.get(observation["entity_id"])
        if (
            not is_feature_bundle
            or observation["observation_id"] in observation_ids
            or entity is None
            or observation["signal_kind"] != "declarative_manifest_structure"
            or observation["timestamp_unix_seconds"] is not None
            or observation["payload"] is not None
            or observation["collection_group_id"] != entity["collection_group_id"]
            or observation["provenance"] != entity["provenance"]
            or not values
            or set(values)
            != set(
                MANIFEST_METADATA_FEATURE_KEYS
                if feature_version >= 6
                else MANIFEST_STRUCTURE_FEATURE_KEYS
                if feature_version >= 4
                else MANIFEST_FEATURE_KEYS
            )
            or set(masks) != set(values)
            or any(mask != "observed" for mask in masks.values())
            or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in values.values())
        ):
            raise ValueError("invalid or unprovenanced KubeObjects manifest observation")
        observation_ids.add(observation["observation_id"])
        observations_by_entity[observation["entity_id"]] += 1
    if any(count != 1 for count in observations_by_entity.values()):
        raise ValueError("KubeObjects entity has multiple manifest feature observations")
    relations = pq.read_table(dataset_path / "relations.parquet").to_pylist()
    nested_bundle = manifest["dataset_id"].endswith(
        ("-v2", "-v3", "-v4", "-v5", "-v6")
    )
    if not nested_bundle and relations:
        raise ValueError("relations are not supported in this immutable KubeObjects bundle")
    nested_ids = {
        row["entity_id"]
        for row in entities
        if row["representation"]
        in {"declarative_container_spec", "declarative_volume_spec"}
    }
    declared_ids: set[str] = set()
    for relation in relations:
        parent = entity_by_id.get(relation["source_entity_id"])
        child = entity_by_id.get(relation["target_entity_id"])
        if (
            parent is None
            or child is None
            or parent["representation"] != "declarative_kubernetes_object"
            or child["representation"]
            not in {"declarative_container_spec", "declarative_volume_spec"}
            or relation["relation_type"] != "declares"
            or relation["valid_from_unix_seconds"] is not None
            or relation["valid_to_unix_seconds"] is not None
            or parent["collection_group_id"] != child["collection_group_id"]
            or split_by_entity[parent["entity_id"]]
            != split_by_entity[child["entity_id"]]
            or not relation["evidence_ids"]
            or relation["evidence_ids"]
            != [
                f"{child['provenance']['source_record_id']}:declaration"
            ]
            or relation["provenance"] != child["provenance"]
            or child["provenance"]["source_record_id"].split("#", 1)[0]
            != parent["provenance"]["source_record_id"]
        ):
            raise ValueError("KubeObjects declaration relation lacks valid provenance")
        if child["entity_id"] in declared_ids:
            raise ValueError("nested declaration has multiple parent relations")
        declared_ids.add(child["entity_id"])
    if declared_ids != nested_ids:
        raise ValueError("nested declaration records and relations differ")

    with (dataset_path / "class-coverage.csv").open(
        "r", newline="", encoding="utf-8"
    ) as stream:
        coverage = list(csv.DictReader(stream))
    if (
        len(coverage) != 100
        or {row["entity_type"] for row in coverage} != set(class_ids)
    ):
        raise ValueError("class-coverage.csv must contain all 100 ontology classes")
    for row in coverage:
        if int(row["class_id"]) != class_ids[row["entity_type"]]:
            raise ValueError("coverage class ID differs from the stable mapping")
        for split in ("train", "validation", "test"):
            column = f"{split}_source_labeled_records"
            if int(row[column]) != class_split_counts[(row["entity_type"], split)]:
                raise ValueError("class coverage count differs from source labels")
            if int(row[f"{split}_independent_runtime_entities"]) != 0:
                raise ValueError("declarative objects cannot count as runtime entities")

    metrics = json.loads((dataset_path / "metrics.json").read_text(encoding="utf-8"))
    if metrics["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("KubeObjects metrics dataset ID differs from its manifest")
    if metrics["counts"] != manifest["counts"]:
        raise ValueError("metrics summary differs from dataset manifest")
    if manifest["counts"]["labeled_declarative_records"] != len(entities):
        raise ValueError("entity count differs from dataset manifest")
    if manifest["counts"]["observation_records"] != len(observations):
        raise ValueError("observation count differs from dataset manifest")
    if manifest["counts"]["independent_runtime_entities"] != 0:
        raise ValueError("dataset manifest overstates runtime entity support")

    return {
        "dataset_path": str(dataset_path),
        "declarative_entity_records": len(entities),
        "entity_type_labels": len(labels),
        "supported_classes": len({row["value"] for row in labels}),
        "ontology_classes": len(coverage),
        "repository_groups": len(split_by_group),
        "labeled_records_by_split": dict(Counter(split_by_entity.values())),
        "runtime_entities": 0,
    }
