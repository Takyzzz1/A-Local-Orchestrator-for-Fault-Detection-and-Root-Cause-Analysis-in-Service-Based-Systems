from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.parquet as pq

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

SOURCE_ID = "LogRCA-Controlled-Local-Testbed"
SOURCE_URI = "local://controlled-testbed-captures"
SEED = 1305
RAW_DIR_NAME = "local-runtime-captures"
OUTPUT_DIR_NAME = "local-runtime-captures"
SELECTION_PATH = Path("configs") / "local-testbed-capture-selection.json"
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
FORBIDDEN_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".p7b", ".p7c"}
SENSITIVE_NAME_PARTS = ("credential", "secret", "private-key", "token")
FEATURE_TEXT_KEYS = {
    "capacity",
    "engine",
    "method",
    "operation",
    "path",
    "record_type",
    "route",
    "transport",
    "version",
    "zone",
}
FEATURE_NUMERIC_KEYS = {
    "capacity",
    "cache_hits",
    "connections",
    "currsize",
    "elapsed_ns",
    "duration_ms",
    "duration_ns",
    "hits",
    "maxsize",
    "misses",
    "pending",
    "request_count",
    "requests",
    "response_bytes",
    "row_count",
    "rows",
    "rss_bytes",
    "size",
}
EXCLUDED_FEATURE_KEYS = {
    "class_id",
    "entity_type",
    "evidence",
    "id",
    "kind",
    "label",
    "pid",
    "source",
    "state",
    "status",
    "target_id",
    "timestamp",
    "type",
}
_LOCATOR_RE = re.compile(r"^(?P<file>[^#]+)(?:#(?P<fragment>.*))?$")
_ISO_TIME_KEYS = ("timestamp", "observed_at", "started", "finished", "time")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_id(namespace: str, *parts: str) -> str:
    if not namespace or any(not isinstance(part, str) or not part for part in parts):
        raise ValueError("stable identity parts must be non-empty strings")
    digest = hashlib.sha256("\0".join((namespace, *parts)).encode("utf-8")).hexdigest()
    return f"{namespace}:{digest}"


def _load_class_mapping(project_root: Path) -> tuple[dict[str, int], str, str]:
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
    return class_ids, ontology_hash, _sha256_file(mapping_path)


def _selection(project_root: Path) -> tuple[dict[str, Any], str]:
    path = project_root / SELECTION_PATH
    data = json.loads(path.read_text(encoding="utf-8"))
    captures = data.get("captures")
    if (
        data.get("schema_version") != "logrca-local-capture-selection-v1"
        or not isinstance(captures, list)
        or not captures
        or len(captures) != len(set(captures))
        or any(not isinstance(item, str) or not item for item in captures)
    ):
        raise ValueError("local capture selection manifest is malformed")
    return data, _sha256_file(path)


def _evidence_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for nested in value.values():
            yield from _evidence_strings(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _evidence_strings(nested)


def _locator_parts(locator: str) -> tuple[str, str | None]:
    match = _LOCATOR_RE.fullmatch(locator)
    if match is None:
        raise ValueError(f"invalid evidence locator: {locator}")
    filename = Path(match.group("file")).name
    if filename != match.group("file") or filename in {"", ".", ".."}:
        raise ValueError(f"evidence locator escapes its capture directory: {locator}")
    return filename, match.group("fragment")


def _read_locator(capture_dir: Path, locator: str) -> Any:
    filename, fragment = _locator_parts(locator)
    path = capture_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"evidence file is missing: {locator}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        if fragment is None:
            raise ValueError(f"JSONL evidence needs a line locator: {locator}")
        match = re.fullmatch(r"line:(\d+)", fragment)
        if match is None:
            raise ValueError(f"unsupported JSONL evidence locator: {locator}")
        line_number = int(match.group(1))
        with path.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream, start=1):
                if index == line_number:
                    return json.loads(line)
        raise ValueError(f"JSONL evidence line does not exist: {locator}")
    if suffix == ".sqlite" or suffix == ".db":
        _verify_sqlite_locator(path, fragment, locator)
        return None
    if suffix != ".json":
        raise ValueError(f"unsupported evidence file type: {locator}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if fragment in (None, ""):
        return value
    if not fragment.startswith("/"):
        raise ValueError(f"JSON evidence must use a JSON Pointer: {locator}")
    for token in fragment.lstrip("/").split("/"):
        key = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            try:
                value = value[int(key)]
            except (ValueError, IndexError) as error:
                raise ValueError(f"JSON Pointer does not resolve: {locator}") from error
        elif isinstance(value, dict) and key in value:
            value = value[key]
        else:
            raise ValueError(f"JSON Pointer does not resolve: {locator}")
    return value


def _verify_sqlite_locator(path: Path, fragment: str | None, locator: str) -> None:
    uri = path.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.execute("PRAGMA query_only = ON")
        if not fragment:
            connection.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
            return
        table_name = fragment.rsplit("/", 1)[-1].rsplit(".", 1)[-1]
        if not table_name or table_name in {"sqlite_schema", "sqlite_master"}:
            raise ValueError(f"SQLite evidence does not name a table: {locator}")
        result = connection.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
            (table_name,),
        ).fetchone()
        if result is None:
            raise ValueError(f"SQLite evidence table is missing: {locator}")
    finally:
        connection.close()


def _validate_label_evidence(
    capture_dir: Path,
    label: dict[str, Any],
    class_ids: dict[str, int],
) -> list[str]:
    entity_id = label.get("id")
    kind = label.get("kind")
    source = label.get("source")
    evidence = label.get("evidence")
    if not isinstance(entity_id, str) or not entity_id:
        raise ValueError("source entity label has no stable ID")
    source_class_id = label.get("class_id")
    if not isinstance(kind, str) or kind not in class_ids:
        raise ValueError(f"entity kind and official ontology ID disagree: {kind}")
    if source_class_id is not None:
        try:
            source_class_id = int(source_class_id)
        except (TypeError, ValueError) as error:
            raise ValueError(f"source class ID is malformed: {kind}") from error
        if class_ids[kind] != source_class_id:
            raise ValueError(f"entity kind and official ontology ID disagree: {kind}")
    if source not in {"authoritative", "rule"}:
        raise ValueError(f"unsupported local entity label source: {source}")
    locators = list(dict.fromkeys(_evidence_strings(evidence)))
    if not locators:
        raise ValueError(f"entity label has no evidence: {entity_id}")
    for locator in locators:
        _read_locator(capture_dir, locator)
    return locators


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


def stage_captures(project_root: Path, source_root: Path) -> dict[str, Any]:
    selection, selection_hash = _selection(project_root)
    class_ids, _, _ = _load_class_mapping(project_root)
    raw_path = project_root / "data" / "raw" / RAW_DIR_NAME
    staging_path = raw_path.with_name(raw_path.name + ".staging")
    if raw_path.exists() or staging_path.exists():
        raise FileExistsError(
            f"refusing to overwrite staged local captures: {raw_path}"
        )

    captures_manifest: list[dict[str, Any]] = []
    staging_path.mkdir(parents=True)
    try:
        for capture_id in selection["captures"]:
            source_capture = source_root / capture_id
            manifest_path = source_capture / "manifest.json"
            labels_path = source_capture / "entity-labels.json"
            if not manifest_path.is_file() or not labels_path.is_file():
                raise FileNotFoundError(f"capture is missing its manifest or labels: {capture_id}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
            if manifest.get("scope") != "DEVELOPMENT_ONLY":
                raise ValueError(f"capture is not marked development-only: {capture_id}")
            group_id = manifest.get("collection_group") or manifest.get("deployment_id")
            if not isinstance(group_id, str) or not group_id:
                raise ValueError(f"capture has no collection group: {capture_id}")
            raw_entities = labels.get("entities")
            if not isinstance(raw_entities, list) or not raw_entities:
                raise ValueError(f"capture has no explicit entity labels: {capture_id}")

            expected_hashes = manifest.get("sha256", {})
            for filename, expected in expected_hashes.items():
                path = source_capture / filename
                if not path.is_file() or _sha256_file(path) != expected:
                    raise ValueError(
                        f"capture source checksum mismatch: {capture_id}/{filename}"
                    )

            referenced_files = {"manifest.json", "entity-labels.json"}
            for label in raw_entities:
                for locator in _validate_label_evidence(
                    source_capture, label, class_ids
                ):
                    filename, _ = _locator_parts(locator)
                    if filename in {"manifest.json", "entity-labels.json"}:
                        raise ValueError("labels cannot serve as runtime evidence")
                    if any(part in filename.lower() for part in SENSITIVE_NAME_PARTS):
                        raise ValueError(f"refusing sensitive evidence file: {filename}")
                    if Path(filename).suffix.lower() in FORBIDDEN_SUFFIXES:
                        raise ValueError(f"refusing to copy private-key material: {filename}")
                    referenced_files.add(filename)

            capture_target = staging_path / capture_id
            capture_target.mkdir()
            file_hashes: dict[str, str] = {}
            for filename in sorted(referenced_files):
                source_file = source_capture / filename
                if not source_file.is_file():
                    raise FileNotFoundError(
                        f"referenced local evidence is missing: {capture_id}/{filename}"
                    )
                shutil.copyfile(source_file, capture_target / filename)
                file_hashes[filename] = _sha256_file(capture_target / filename)

            copied_manifest = capture_target / "manifest.json"
            copied_labels = capture_target / "entity-labels.json"
            if _sha256_file(copied_manifest) != _sha256_file(manifest_path):
                raise ValueError(f"manifest changed while staging: {capture_id}")
            staged_labels = json.loads(copied_labels.read_text(encoding="utf-8"))
            for label in staged_labels["entities"]:
                _validate_label_evidence(capture_target, label, class_ids)
            captures_manifest.append(
                {
                    "capture_id": capture_id,
                    "family": manifest.get("family"),
                    "collection_group_id": group_id,
                    "deployment_id": manifest.get("deployment_id"),
                    "source_revision": manifest.get("commit") or "local-capture-revision-unrecorded",
                    "scope": manifest["scope"],
                    "files": file_hashes,
                }
            )

        staging_manifest = {
            "schema_version": "logrca-local-capture-staging-v1",
            "source_id": SOURCE_ID,
            "source_uri": SOURCE_URI,
            "origin": "selected first-party raw captures; no legacy source code or checkpoints copied",
            "license": selection["license"],
            "selection_sha256": selection_hash,
            "capture_count": len(captures_manifest),
            "captures": captures_manifest,
        }
        (staging_path / "staging_manifest.json").write_text(
            json.dumps(staging_manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except Exception as error:
        try:
            shutil.rmtree(staging_path)
        except OSError as cleanup_error:
            raise RuntimeError(
                f"capture staging failed and its temporary directory could not be removed: "
                f"{staging_path}"
            ) from cleanup_error
        raise

    try:
        shutil.copytree(staging_path, raw_path)
    except Exception as error:
        if raw_path.exists():
            try:
                shutil.rmtree(raw_path)
            except OSError as cleanup_error:
                raise RuntimeError(
                    f"publishing failed and the partial raw directory could not be removed: "
                    f"{raw_path}"
                ) from cleanup_error
        try:
            shutil.rmtree(staging_path)
        except OSError as cleanup_error:
            raise RuntimeError(
                f"publishing failed and the temporary directory could not be removed: "
                f"{staging_path}"
            ) from cleanup_error
        raise RuntimeError("could not publish staged local captures") from error

    for capture in captures_manifest:
        for filename, expected_hash in capture["files"].items():
            copied = raw_path / capture["capture_id"] / filename
            if _sha256_file(copied) != expected_hash:
                raise ValueError(f"published local capture checksum mismatch: {copied}")
    cleanup_warning = None
    try:
        shutil.rmtree(staging_path)
    except OSError as error:
        cleanup_warning = f"temporary stage remains at {staging_path}: {error}"

    class_names = sorted(
        {
            label["kind"]
            for capture in captures_manifest
            for label in json.loads(
                (raw_path / capture["capture_id"] / "entity-labels.json").read_text(
                    encoding="utf-8"
                )
            )["entities"]
        },
        key=lambda name: class_ids[name],
    )
    return {
        "raw_path": str(raw_path),
        "capture_groups": len(captures_manifest),
        "cleanup_warning": cleanup_warning,
        "source_bytes": sum(
            (raw_path / item["capture_id"] / filename).stat().st_size
            for item in captures_manifest
            for filename in item["files"]
        ),
        "labeled_classes": class_names,
    }


def _split_by_group(captures: list[dict[str, Any]]) -> dict[str, str]:
    groups_by_family: dict[str, set[str]] = defaultdict(set)
    for capture in captures:
        family = capture.get("family") or capture["capture_id"]
        groups_by_family[family].add(capture["collection_group_id"])
    split_by_group: dict[str, str] = {}
    for family, groups in groups_by_family.items():
        ordered = sorted(
            groups,
            key=lambda group: hashlib.sha256(
                f"{SEED}\0{family}\0{group}".encode("utf-8")
            ).hexdigest(),
        )
        if len(ordered) == 1:
            assigned = ["train"]
        elif len(ordered) == 2:
            assigned = ["train", "validation"]
        else:
            train_end = max(1, min(math.floor(len(ordered) * 0.7), len(ordered) - 2))
            validation_end = max(
                train_end + 1,
                min(math.floor(len(ordered) * 0.85), len(ordered) - 1),
            )
            assigned = [
                "train" if index < train_end
                else "validation" if index < validation_end
                else "test"
                for index in range(len(ordered))
            ]
        split_by_group.update(zip(ordered, assigned))
    return split_by_group


def _flatten_numeric(value: Any, prefix: str = "") -> dict[str, float]:
    output: dict[str, float] = {}
    if isinstance(value, dict):
        for key, nested in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            output.update(_flatten_numeric(nested, name))
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            output.update(_flatten_numeric(nested, f"{prefix}.{index}"))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        key = prefix.rsplit(".", 1)[-1].lower()
        if key and not any(token in key for token in ("id", "pid", "port", "time")):
            number = float(value)
            if math.isfinite(number):
                output[prefix[:180]] = number
    return output


def _feature_attributes(evidence_objects: list[Any]) -> list[tuple[str, str]]:
    attributes: dict[str, str] = {}
    for evidence in evidence_objects:
        numeric = _flatten_numeric(evidence)
        for name, value in numeric.items():
            leaf = name.rsplit(".", 1)[-1].lower()
            if leaf in FEATURE_NUMERIC_KEYS and leaf not in EXCLUDED_FEATURE_KEYS:
                attributes.setdefault(name[:180], format(value, ".12g"))
        if isinstance(evidence, dict):
            for key, value in evidence.items():
                lowered = key.lower()
                if (
                    lowered in FEATURE_TEXT_KEYS
                    and lowered not in EXCLUDED_FEATURE_KEYS
                    and isinstance(value, str)
                ):
                    attributes.setdefault(key[:180], value[:256])
    return sorted(attributes.items())


def _state_for_observation(record: Any) -> str:
    if isinstance(record, dict):
        state = record.get("state")
        if state in {"observed_error", "observed_no_error"}:
            return state
        status = record.get("status", record.get("status_code"))
        if isinstance(status, int):
            return "observed_error" if status >= 500 else "observed_no_error"
    return "observed"


def _timestamp_for_record(record: Any) -> int | None:
    if not isinstance(record, dict):
        return None
    for key in _ISO_TIME_KEYS:
        value = record.get(key)
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed.tzinfo is not None:
                return int(parsed.timestamp())
        if isinstance(value, (int, float)) and value >= 1_000_000_000:
            return int(value)
    for key in ("created_epoch", "boot_epoch"):
        value = record.get(key)
        if isinstance(value, (int, float)) and value >= 1_000_000_000:
            return int(value)
    return None


def _write_parquet(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _entity_provenance(
    capture: dict[str, Any],
    file_hashes: dict[str, str],
    locator: str,
    source_record_id: str,
) -> dict[str, str]:
    filename, _ = _locator_parts(locator)
    return {
        "source_id": SOURCE_ID,
        "source_uri": SOURCE_URI,
        "source_revision": capture["source_revision"],
        "artifact_sha256": file_hashes[filename],
        "locator": locator,
        "source_record_id": source_record_id,
    }


def _write_class_coverage(
    path: Path,
    project_root: Path,
    class_ids: dict[str, int],
    labels: list[dict[str, Any]],
    entities: list[dict[str, Any]],
    splits: list[dict[str, Any]],
    observations: list[dict[str, Any]],
) -> None:
    class_names = sorted(class_ids, key=class_ids.__getitem__)
    entity_by_id = {entity["entity_id"]: entity for entity in entities}
    split_by_entity = {row["capture_id"]: row["split"] for row in splits}
    observation_counts = Counter(row["entity_id"] for row in observations)
    class_entities: dict[str, set[str]] = defaultdict(set)
    counts: Counter[tuple[str, str]] = Counter()
    groups: dict[str, set[str]] = defaultdict(set)
    sources: dict[str, set[str]] = defaultdict(set)
    label_sources: dict[str, set[str]] = defaultdict(set)
    for label in labels:
        entity = entity_by_id[label["target_entity_id"]]
        class_name = label["value"]
        split = split_by_entity[entity["entity_id"]]
        counts[(class_name, split)] += 1
        class_entities[class_name].add(entity["entity_id"])
        groups[class_name].add(entity["collection_group_id"])
        sources[class_name].add(label["provenance"]["source_id"])
        label_sources[class_name].add(label["label_source"])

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
                "collection_groups",
                "source_count",
                "observation_records",
                "capture_scoped_runtime_records",
            ],
        )
        writer.writeheader()
        for class_name in class_names:
            total = sum(
                counts[(class_name, split)]
                for split in ("train", "validation", "test")
            )
            writer.writerow(
                {
                    "class_id": class_ids[class_name],
                    "entity_type": class_name,
                    "source_id": SOURCE_ID if total else "",
                    "train_source_labeled_records": counts[(class_name, "train")],
                    "validation_source_labeled_records": counts[
                        (class_name, "validation")
                    ],
                    "test_source_labeled_records": counts[(class_name, "test")],
                    "train_independent_runtime_entities": 0,
                    "validation_independent_runtime_entities": 0,
                    "test_independent_runtime_entities": 0,
                    "label_source": ",".join(sorted(label_sources[class_name])),
                    "coverage_status": (
                        "capture_scoped_runtime_records_development_only"
                        if total
                        else "not_supported_by_this_source"
                    ),
                    "collection_groups": len(groups[class_name]),
                    "source_count": len(sources[class_name]),
                    "observation_records": sum(
                        observation_counts[entity_id]
                        for entity_id in class_entities[class_name]
                    ),
                    "capture_scoped_runtime_records": sum(
                        counts[(class_name, split)]
                        for split in ("train", "validation", "test")
                    ),
                }
            )


def build_dataset(project_root: Path) -> Path:
    raw_path = project_root / "data" / "raw" / RAW_DIR_NAME
    output_path = project_root / "data" / "processed" / OUTPUT_DIR_NAME
    staging_path = output_path.with_name(output_path.name + ".staging")
    if output_path.exists() or staging_path.exists():
        raise FileExistsError(f"refusing to overwrite local capture bundle: {output_path}")
    class_ids, ontology_hash, class_mapping_hash = _load_class_mapping(project_root)
    selection, selection_hash = _selection(project_root)
    staging_manifest_path = raw_path / "staging_manifest.json"
    staging_manifest = json.loads(staging_manifest_path.read_text(encoding="utf-8"))
    if staging_manifest.get("selection_sha256") != selection_hash:
        raise ValueError("staged captures were built from a different selection manifest")
    captures = staging_manifest.get("captures", [])
    if {item.get("capture_id") for item in captures} != set(selection["captures"]):
        raise ValueError("staged capture set differs from the selected input set")

    entities: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    incidents: list[dict[str, Any]] = []
    input_hashes: dict[str, str] = {
        str(SELECTION_PATH).replace("\\", "/"): selection_hash,
        "data/raw/local-runtime-captures/staging_manifest.json": _sha256_file(
            staging_manifest_path
        ),
    }
    group_split = _split_by_group(captures)
    group_seen_splits: dict[str, str] = {}
    split_rows: list[dict[str, str]] = []

    for capture in captures:
        capture_id = capture["capture_id"]
        capture_dir = raw_path / capture_id
        file_hashes = capture["files"]
        for filename, expected_hash in file_hashes.items():
            path = capture_dir / filename
            if not path.is_file() or _sha256_file(path) != expected_hash:
                raise ValueError(f"staged local capture checksum mismatch: {capture_id}/{filename}")
            input_hashes[
                f"data/raw/local-runtime-captures/{capture_id}/{filename}"
            ] = expected_hash
        manifest = json.loads((capture_dir / "manifest.json").read_text(encoding="utf-8"))
        source_labels = json.loads(
            (capture_dir / "entity-labels.json").read_text(encoding="utf-8")
        )
        group_id = capture["collection_group_id"]
        split = group_split[group_id]
        previous_split = group_seen_splits.setdefault(group_id, split)
        if previous_split != split:
            raise ValueError("one local collection group was assigned to multiple splits")

        entity_id_map: dict[str, str] = {}
        label_entries = source_labels["entities"]
        evidence_by_entity: dict[str, list[tuple[str, Any]]] = {}
        for index, source_label in enumerate(label_entries, start=1):
            locators = _validate_label_evidence(capture_dir, source_label, class_ids)
            source_entity_id = source_label["id"]
            if source_entity_id in entity_id_map:
                raise ValueError(f"duplicate source entity ID in capture: {source_entity_id}")
            target_id = _stable_id(SOURCE_ID, capture_id, source_entity_id)
            entity_id_map[source_entity_id] = target_id
            evidence_objects: list[Any] = []
            evidence_runtime: list[tuple[str, Any]] = []
            for locator in locators:
                evidence_object = _read_locator(capture_dir, locator)
                if evidence_object is not None:
                    evidence_objects.append(evidence_object)
                    if Path(_locator_parts(locator)[0]).name in {
                        "runtime.json",
                        "events.jsonl",
                    }:
                        evidence_runtime.append((locator, evidence_object))
            evidence_by_entity[source_entity_id] = evidence_runtime
            primary_locator = locators[0]
            label_locator = f"entity-labels.json#/entities/{index - 1}"
            entities.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "entity_id": target_id,
                    "display_name": f"capture-object-{index:04d}",
                    "representation": "capture_scoped_runtime_entity",
                    "identity_resolution_status": "capture_scoped_unresolved",
                    "deployment_id": capture.get("deployment_id"),
                    "application_family": None,
                    "source_case_id": capture_id,
                    "collection_group_id": group_id,
                    "attributes": _feature_attributes(evidence_objects),
                    "provenance": _entity_provenance(
                        capture, file_hashes, primary_locator, source_entity_id
                    ),
                }
            )
            label_source = source_label["source"]
            labels.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "label_id": _stable_id(SOURCE_ID, capture_id, "label", source_entity_id),
                    "target_type": "entity_type",
                    "target_id": target_id,
                    "target_entity_id": target_id,
                    "value": source_label["kind"],
                    "label_source": label_source,
                    "verification_status": "capture_evidence_pointer_verified",
                    "evidence_ids": locators,
                    "deployment_id": capture.get("deployment_id"),
                    "collection_group_id": group_id,
                    "provenance": _entity_provenance(
                        capture, file_hashes, label_locator, source_entity_id
                    ),
                }
            )
            split_rows.append(
                {
                    "capture_id": target_id,
                    "group_id": group_id,
                    "split": split,
                }
            )
            for locator, evidence_object in evidence_runtime:
                if not isinstance(evidence_object, (dict, list)):
                    continue
                numeric_values = _flatten_numeric(evidence_object)
                observation_id = _stable_id(
                    SOURCE_ID, capture_id, "observation", source_entity_id, locator
                )
                observations.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "observation_id": observation_id,
                        "window_id": None,
                        "entity_id": target_id,
                        "timestamp_unix_seconds": _timestamp_for_record(evidence_object),
                        "signal_kind": "runtime_capture",
                        "values": numeric_values,
                        "payload": json.dumps(
                            evidence_object,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )[:8192],
                        "observation_mask": {
                            "runtime_event": _state_for_observation(evidence_object)
                        },
                        "measurement_age_seconds": None,
                        "deployment_id": capture.get("deployment_id"),
                        "collection_group_id": group_id,
                        "provenance": _entity_provenance(
                            capture, file_hashes, locator, source_entity_id
                        ),
                    }
                )

            if source_label["kind"] == "Incident":
                runtime_path = capture_dir / "runtime.json"
                if runtime_path.is_file():
                    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
                    incident = _incident_row(
                        capture, file_hashes, source_entity_id, target_id, runtime
                    )
                    if incident is not None:
                        incidents.append(incident)

        for relation_index, relation in enumerate(source_labels.get("relations", [])):
            source_id = relation.get("source")
            target_id = relation.get("target")
            relation_type = relation.get("kind") or relation.get("relation")
            evidence = relation.get("evidence")
            evidence_locators = list(dict.fromkeys(_evidence_strings(evidence)))
            if (
                source_id not in entity_id_map
                or target_id not in entity_id_map
                or not isinstance(relation_type, str)
                or not relation_type
                or not evidence_locators
            ):
                raise ValueError(f"local relation lacks mapped endpoints or evidence: {capture_id}")
            for locator in evidence_locators:
                _read_locator(capture_dir, locator)
            relation_rows = [
                _read_locator(capture_dir, locator) for locator in evidence_locators
            ]
            timestamps = [
                timestamp
                for timestamp in (_timestamp_for_record(row) for row in relation_rows)
                if timestamp is not None
            ]
            primary_locator = evidence_locators[0]
            relations.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "relation_id": _stable_id(
                        SOURCE_ID, capture_id, "relation", str(relation_index)
                    ),
                    "source_entity_id": entity_id_map[source_id],
                    "target_entity_id": entity_id_map[target_id],
                    "relation_type": relation_type,
                    "valid_from_unix_seconds": min(timestamps) if timestamps else None,
                    "valid_to_unix_seconds": max(timestamps) if timestamps else None,
                    "deployment_id": capture.get("deployment_id"),
                    "evidence_ids": evidence_locators,
                    "provenance": _entity_provenance(
                        capture, file_hashes, primary_locator, str(relation_index)
                    ),
                }
            )

    if len({row["entity_id"] for row in entities}) != len(entities):
        raise ValueError("local capture entity IDs are not unique")
    if len({row["observation_id"] for row in observations}) != len(observations):
        raise ValueError("local capture observation IDs are not unique")
    if len({row["label_id"] for row in labels}) != len(labels):
        raise ValueError("local capture label IDs are not unique")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path.mkdir()
    _write_parquet(staging_path / "entities.parquet", entities, ENTITY_SCHEMA)
    _write_parquet(staging_path / "observations.parquet", observations, OBSERVATION_SCHEMA)
    _write_parquet(staging_path / "relations.parquet", relations, RELATION_SCHEMA)
    _write_parquet(staging_path / "labels.parquet", labels, LABEL_SCHEMA)
    _write_parquet(staging_path / "splits.parquet", split_rows, SPLIT_SCHEMA)
    _write_parquet(staging_path / "incidents.parquet", incidents, INCIDENT_SCHEMA)
    _write_parquet(staging_path / "actions.parquet", [], ACTION_SCHEMA)
    _write_class_coverage(
        staging_path / "class-coverage.csv",
        project_root,
        class_ids,
        labels,
        entities,
        split_rows,
        observations,
    )

    metrics = {
        "scope": "development_only",
        "seed": SEED,
        "counts": {
            "capture_groups": len({row["group_id"] for row in split_rows}),
            "entities": len(entities),
            "entity_type_labels": len(labels),
            "labeled_classes": len({row["value"] for row in labels}),
            "observations": len(observations),
            "relations": len(relations),
            "incidents": len(incidents),
            "actions": 0,
            "capture_scoped_runtime_identity_records": len(entities),
            "independent_runtime_entities": 0,
        },
        "split_counts": dict(Counter(row["split"] for row in split_rows)),
        "split_groups": {
            split: len(
                {
                    row["group_id"]
                    for row in split_rows
                    if row["split"] == split
                }
            )
            for split in ("train", "validation", "test")
        },
        "class_counts": dict(
            Counter(row["value"] for row in labels)
        ),
        "resource_note": "No model training or remote compute was run.",
    }
    (staging_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output_hashes = {
        name: _sha256_file(staging_path / name) for name in OUTPUT_FILES
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "LogRCA-local-runtime-captures-development",
        "source": {
            "id": SOURCE_ID,
            "uri": SOURCE_URI,
            "license": selection["license"],
            "scope": "development_only",
        },
        "seed": SEED,
        "git_head": _git_head(project_root),
        "generator": {
            "command": ["python", "main.py", "build-local-runtime-captures"],
            "python_version": __import__("platform").python_version(),
            "pyarrow_version": pa.__version__,
            "adapter_sha256": _sha256_file(Path(__file__)),
        },
        "ontology_sha256": ontology_hash,
        "class_mapping_sha256": class_mapping_hash,
        "split_policy": {
            "group_key": "collection_group_id",
            "method": "deterministic group assignment within capture family",
            "seed": SEED,
            "two_groups": "one Train group and one Validation group",
            "single_group": "Train only",
            "test_access": "reserved; no model evaluation or tuning performed",
            "group_leakage": False,
        },
        "label_policy": {
            "label_source": "preserved rule or authoritative source label",
            "evidence": "each label locator is resolved against staged raw capture files",
            "entity_type_label_is_a_feature": False,
            "identity": "capture-scoped; no cross-capture identity resolution",
            "representation": "controlled local runtime capture",
            "actions": "empty unless an executed remedial action is explicitly evidenced",
        },
        "source_inputs": input_hashes,
        "counts": metrics["counts"],
        "sha256": output_hashes,
    }
    (staging_path / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    verify_dataset(staging_path)
    os.replace(staging_path, output_path)
    return output_path


def _incident_row(
    capture: dict[str, Any],
    file_hashes: dict[str, str],
    source_entity_id: str,
    entity_id: str,
    runtime: dict[str, Any],
) -> dict[str, Any] | None:
    raw_id = source_entity_id.rsplit("/", 1)[-1]
    transitions = [
        row
        for row in runtime.get("transitions", [])
        if row.get("incident_id") in {raw_id, source_entity_id}
    ]
    opened = next((row for row in transitions if row.get("state") == "opened"), None)
    closed = next((row for row in transitions if row.get("state") == "closed"), None)
    if opened is None:
        return None
    probes = {row.get("id"): row for row in runtime.get("probes", [])}
    closed_probe = probes.get(closed.get("probe_id")) if closed else None
    recovery_verified = bool(
        closed
        and closed_probe
        and isinstance(closed_probe.get("status"), int)
        and 200 <= closed_probe["status"] < 300
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "incident_id": entity_id,
        "source_case_id": capture["capture_id"],
        "application_family": capture.get("family"),
        "collection_group_id": capture["collection_group_id"],
        "deployment_id": capture.get("deployment_id"),
        "fault_start_time_unix_seconds": _timestamp_for_record(opened),
        "fault_end_time_unix_seconds": (
            _timestamp_for_record(closed) if recovery_verified and closed else None
        ),
        "recovery_status": "verified" if recovery_verified else "unverified",
        "provenance": _entity_provenance(
            capture,
            file_hashes,
            "runtime.json#/transitions",
            source_entity_id,
        ),
    }


def verify_dataset(dataset_path: Path) -> dict[str, Any]:
    manifest_path = dataset_path / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    project_root = dataset_path.resolve().parents[2]
    raw_path = project_root / "data" / "raw" / RAW_DIR_NAME
    selection, selection_hash = _selection(project_root)
    if manifest["source_inputs"].get(str(SELECTION_PATH).replace("\\", "/")) != selection_hash:
        raise ValueError("local capture selection checksum differs from the manifest")
    if manifest["source_inputs"].get(
        "data/raw/local-runtime-captures/staging_manifest.json"
    ) != _sha256_file(raw_path / "staging_manifest.json"):
        raise ValueError("staging manifest checksum differs from the dataset manifest")
    raw_manifest = json.loads(
        (raw_path / "staging_manifest.json").read_text(encoding="utf-8")
    )
    for capture in raw_manifest["captures"]:
        capture_dir = raw_path / capture["capture_id"]
        for filename, expected_hash in capture["files"].items():
            if _sha256_file(capture_dir / filename) != expected_hash:
                raise ValueError(f"staged source checksum mismatch: {capture['capture_id']}/{filename}")
            manifest_key = (
                f"data/raw/local-runtime-captures/{capture['capture_id']}/{filename}"
            )
            if manifest["source_inputs"].get(manifest_key) != expected_hash:
                raise ValueError("dataset manifest omits a staged source checksum")
    for name, expected_hash in manifest["sha256"].items():
        if _sha256_file(dataset_path / name) != expected_hash:
            raise ValueError(f"local capture output checksum mismatch: {name}")

    class_ids, ontology_hash, class_mapping_hash = _load_class_mapping(project_root)
    if manifest["ontology_sha256"] != ontology_hash:
        raise ValueError("local capture ontology checksum mismatch")
    if manifest["class_mapping_sha256"] != class_mapping_hash:
        raise ValueError("local capture class mapping checksum mismatch")

    entities = pq.read_table(dataset_path / "entities.parquet").to_pylist()
    observations = pq.read_table(dataset_path / "observations.parquet").to_pylist()
    relations = pq.read_table(dataset_path / "relations.parquet").to_pylist()
    labels = pq.read_table(dataset_path / "labels.parquet").to_pylist()
    splits = pq.read_table(dataset_path / "splits.parquet").to_pylist()
    incidents = pq.read_table(dataset_path / "incidents.parquet").to_pylist()
    actions = pq.read_table(dataset_path / "actions.parquet").to_pylist()
    entity_by_id = {row["entity_id"]: row for row in entities}
    split_by_entity = {row["capture_id"]: row["split"] for row in splits}
    if len(entity_by_id) != len(entities):
        raise ValueError("local capture entity IDs are not unique")
    if len(split_by_entity) != len(splits) or set(split_by_entity) != set(entity_by_id):
        raise ValueError("local capture split records do not match entities")
    if len({row["label_id"] for row in labels}) != len(labels):
        raise ValueError("local capture label IDs are not unique")
    if len({row["observation_id"] for row in observations}) != len(observations):
        raise ValueError("local capture observation IDs are not unique")

    group_splits: dict[str, str] = {}
    group_by_entity: dict[str, str] = {}
    for row in splits:
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError("unexpected local capture split")
        prior = group_splits.setdefault(row["group_id"], row["split"])
        if prior != row["split"]:
            raise ValueError("a local collection group crosses splits")
        group_by_entity[row["capture_id"]] = row["group_id"]
    for entity in entities:
        if (
            entity["representation"] != "capture_scoped_runtime_entity"
            or entity["identity_resolution_status"] != "capture_scoped_unresolved"
        ):
            raise ValueError("local runtime identities must remain capture-scoped")
        if entity["collection_group_id"] != group_by_entity[entity["entity_id"]]:
            raise ValueError("entity and split collection groups differ")
        attrs = dict(entity["attributes"] or [])
        if any(key.lower() in EXCLUDED_FEATURE_KEYS for key in attrs):
            raise ValueError("supervision or identity field leaked into entity features")
    if len(labels) != len(entities):
        raise ValueError("each captured entity must have exactly one type label")
    for label in labels:
        entity = entity_by_id.get(label["target_entity_id"])
        if (
            entity is None
            or label["target_type"] != "entity_type"
            or label["target_id"] != label["target_entity_id"]
            or label["value"] not in class_ids
            or label["label_source"] not in {"authoritative", "rule"}
            or label["verification_status"] != "capture_evidence_pointer_verified"
            or label["collection_group_id"] != entity["collection_group_id"]
        ):
            raise ValueError("local entity label has invalid provenance or target")
    for observation in observations:
        entity = entity_by_id.get(observation["entity_id"])
        if entity is None or entity["collection_group_id"] != observation["collection_group_id"]:
            raise ValueError("local observation points outside its capture group")
        if not observation["observation_mask"]:
            raise ValueError("local observation lacks an observation state")
    for relation in relations:
        source = entity_by_id.get(relation["source_entity_id"])
        target = entity_by_id.get(relation["target_entity_id"])
        if (
            source is None
            or target is None
            or source["collection_group_id"] != target["collection_group_id"]
            or not relation["evidence_ids"]
        ):
            raise ValueError("local relation is missing an endpoint or source evidence")
    if actions:
        raise ValueError("no local remedial action evidence was selected")
    if any(row["incident_id"] not in entity_by_id for row in incidents):
        raise ValueError("local incident references a missing incident entity")

    with (dataset_path / "class-coverage.csv").open(
        "r", newline="", encoding="utf-8"
    ) as stream:
        coverage = list(csv.DictReader(stream))
    if len(coverage) != 100 or {row["entity_type"] for row in coverage} != set(class_ids):
        raise ValueError("local class coverage must list all 100 ontology classes")
    counts = Counter(
        (label["value"], split_by_entity[label["target_entity_id"]])
        for label in labels
    )
    for row in coverage:
        if int(row["class_id"]) != class_ids[row["entity_type"]]:
            raise ValueError("local coverage class ID differs from the stable mapping")
        for split in ("train", "validation", "test"):
            column = f"{split}_source_labeled_records"
            if int(row[column]) != counts[(row["entity_type"], split)]:
                raise ValueError("local class coverage count differs from source labels")
            if int(row[f"{split}_independent_runtime_entities"]) != 0:
                raise ValueError("capture-scoped records cannot count as resolved identities")

    metrics = json.loads((dataset_path / "metrics.json").read_text(encoding="utf-8"))
    if metrics["counts"]["entities"] != len(entities):
        raise ValueError("local metrics differ from entity records")
    if metrics["counts"]["independent_runtime_entities"] != 0:
        raise ValueError("local capture metrics overstate independent runtime entities")
    return {
        "dataset_path": str(dataset_path),
        "entity_records": len(entities),
        "entity_type_labels": len(labels),
        "supported_classes": len({row["value"] for row in labels}),
        "ontology_classes": len(coverage),
        "observations": len(observations),
        "relations": len(relations),
        "incidents": len(incidents),
        "actions": len(actions),
        "capture_groups_by_split": {
            split: len(
                {
                    row["group_id"]
                    for row in splits
                    if row["split"] == split
                }
            )
            for split in ("train", "validation", "test")
        },
        "independent_runtime_entities": 0,
    }
