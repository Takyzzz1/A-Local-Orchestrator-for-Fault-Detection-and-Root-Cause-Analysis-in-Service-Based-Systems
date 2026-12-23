from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
V8_CLASS_CONFIG = ROOT / "results" / "gnn0-development-v8" / "config.json"

from logrca.preprocessing.evidence import verify_local_evidence_file
from logrca.preprocessing.gnn1_fault_intake import (
    SCHEMA_VERSION,
    SPLIT_SCHEMA_VERSION,
    TAXONOMY_SCHEMA_VERSION,
    validate_fault_collection,
)


def _read_json(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read {description}: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{description} must be a JSON object")
    return value


def _read_hashed_json(
    manifest_path: Path,
    name_field: str,
    hash_field: str,
    manifest: dict[str, Any],
    description: str,
) -> dict[str, Any]:
    name = manifest.get(name_field)
    if not isinstance(name, str) or not name:
        raise ValueError(f"Manifest must specify {name_field}")
    path = verify_local_evidence_file(
        manifest_path.parent,
        {"locator": name, "sha256": manifest.get(hash_field)},
    )
    return _read_json(path, description)


def _read_target_classes(class_config_path: Path) -> list[str]:
    config = _read_json(class_config_path, "GNN0 class config")
    selection = config.get("class_selection")
    classes = selection.get("selected_classes") if isinstance(selection, dict) else None
    if (
        not isinstance(classes, list)
        or len(classes) != 27
        or any(not isinstance(value, str) or not value for value in classes)
        or len(set(classes)) != 27
    ):
        raise ValueError("GNN0 V8 config must contain 27 unique selected classes")
    return classes


def _read_records(manifest_path: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    name = manifest.get("records_file")
    if not isinstance(name, str) or not name:
        raise ValueError("Manifest must specify records_file")
    path = verify_local_evidence_file(
        manifest_path.parent,
        {"locator": name, "sha256": manifest.get("records_sha256")},
    )
    records = []
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON on line {line_number}") from error
                if not isinstance(record, dict):
                    raise ValueError(f"Line {line_number} must contain a JSON object")
                records.append(record)
    except OSError as error:
        raise ValueError(f"Cannot read GNN1 records: {path}") from error
    if len(records) != manifest.get("record_count"):
        raise ValueError("Record count disagrees with the intake manifest")
    return records


def _read_source_groups(
    manifest_path: Path, manifest: dict[str, Any]
) -> dict[str, dict[str, str]]:
    split_manifest = _read_hashed_json(
        manifest_path,
        "source_split_manifest_file",
        "source_split_manifest_sha256",
        manifest,
        "source split manifest",
    )
    if (
        split_manifest.get("schema_version") != SPLIT_SCHEMA_VERSION
        or split_manifest.get("test_rows_materialized") is not False
    ):
        raise ValueError("Invalid source split manifest or Test was materialized")
    groups = split_manifest.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Source split manifest must contain source groups")

    result: dict[str, dict[str, str]] = {}
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("Each source group must be an object")
        group_id = group.get("group_id")
        split = group.get("split")
        application = group.get("application_family")
        deployment = group.get("deployment_id")
        if (
            not isinstance(group_id, str)
            or not group_id
            or not isinstance(split, str)
            or split not in {"train", "validation"}
            or not isinstance(application, str)
            or not application
            or not isinstance(deployment, str)
            or not deployment
        ):
            raise ValueError("Source groups require ID, Train/Validation, application, and deployment")
        if group_id in result:
            raise ValueError(f"Duplicate source group ID: {group_id}")
        result[group_id] = {
            "split": split,
            "application_family": application,
            "deployment_id": deployment,
        }
    if {group["split"] for group in result.values()} != {"train", "validation"}:
        raise ValueError("Source split manifest must contain both Train and Validation groups")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate source-backed GNN1 fault labels and 27-class coverage."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument(
        "--class-config",
        type=Path,
        default=V8_CLASS_CONFIG,
    )
    args = parser.parse_args()

    manifest = _read_json(args.manifest, "GNN1 intake manifest")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Manifest schema version does not match the validator")
    if manifest.get("test_rows_materialized") is not False:
        raise ValueError("Manifest must certify that Test rows were not materialized")

    class_config_hash = hashlib.sha256(args.class_config.read_bytes()).hexdigest()
    if manifest.get("target_class_config_sha256") != class_config_hash:
        raise ValueError("Target-class config checksum does not match the intake manifest")
    target_classes = _read_target_classes(args.class_config)
    if target_classes != _read_target_classes(V8_CLASS_CONFIG):
        raise ValueError("Intake classes must exactly match the frozen GNN0 V8 selection")

    taxonomy = _read_hashed_json(
        args.manifest,
        "fault_taxonomy_file",
        "fault_taxonomy_sha256",
        manifest,
        "fault taxonomy",
    )
    if taxonomy.get("schema_version") != TAXONOMY_SCHEMA_VERSION:
        raise ValueError("Fault taxonomy schema version is unsupported")
    fault_types = taxonomy.get("fault_types")
    if not isinstance(fault_types, list):
        raise ValueError("Fault taxonomy must contain a fault_types array")

    records = _read_records(args.manifest, manifest)
    source_groups = _read_source_groups(args.manifest, manifest)
    report = validate_fault_collection(
        records,
        args.evidence_root,
        target_classes,
        fault_types,
        source_groups,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
