from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from logrca.preprocessing.evidence import verify_local_evidence_file
from logrca.preprocessing.gnn3_outcomes import (
    SCHEMA_VERSION,
    SPLIT_SCHEMA_VERSION,
    validate_action_outcome_collection,
)


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read action-outcome manifest: {path}") from error
    if not isinstance(manifest, dict):
        raise ValueError("Action-outcome manifest must be a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Manifest schema version does not match the validator")
    if manifest.get("test_rows_materialized") is not False:
        raise ValueError("Manifest must certify that Test rows were not materialized")
    return manifest


def _read_records(manifest_path: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    record_name = manifest.get("records_file")
    if not isinstance(record_name, str) or not record_name:
        raise ValueError("Manifest must specify records_file")
    record_ref = {
        "locator": record_name,
        "sha256": manifest.get("records_sha256"),
    }
    records_path = verify_local_evidence_file(manifest_path.parent, record_ref)
    records = []
    with records_path.open("r", encoding="utf-8") as stream:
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
    if len(records) != manifest.get("record_count"):
        raise ValueError("Record count disagrees with source manifest")
    return records


def _read_split_manifest(
    manifest_path: Path, manifest: dict[str, Any]
) -> dict[str, str]:
    split_name = manifest.get("source_split_manifest_file")
    split_sha256 = manifest.get("source_split_manifest_sha256")
    if not isinstance(split_name, str) or not split_name:
        raise ValueError("Manifest must reference a source split manifest")
    split_ref = {"locator": split_name, "sha256": split_sha256}
    split_path = verify_local_evidence_file(manifest_path.parent, split_ref)
    try:
        split_manifest = json.loads(split_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read source split manifest: {split_path}") from error
    if (
        not isinstance(split_manifest, dict)
        or split_manifest.get("schema_version") != SPLIT_SCHEMA_VERSION
        or split_manifest.get("test_rows_materialized") is not False
    ):
        raise ValueError("Invalid source split manifest or Test was materialized")
    groups_by_split = split_manifest.get("groups_by_split")
    if not isinstance(groups_by_split, dict) or set(groups_by_split) != {
        "train",
        "validation",
    }:
        raise ValueError("Source split manifest must contain only Train/Validation")
    group_to_split = {}
    for split, groups in groups_by_split.items():
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"Source split manifest has no {split} groups")
        for group_id in groups:
            if not isinstance(group_id, str) or not group_id:
                raise ValueError(f"Invalid source {split} group ID")
            if group_id in group_to_split:
                raise ValueError(f"Source group appears more than once: {group_id}")
            group_to_split[group_id] = split
    return group_to_split


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate verified GNN3 action/outcome records without training."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    args = parser.parse_args()
    manifest = _read_manifest(args.manifest)
    source_split_by_group = _read_split_manifest(args.manifest, manifest)
    records = _read_records(args.manifest, manifest)
    report = validate_action_outcome_collection(
        records, args.evidence_root, source_split_by_group
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
