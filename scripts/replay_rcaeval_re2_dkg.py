from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import quote, urlencode

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from logrca.preprocessing.dkg_runtime import DkgEvidenceGraph
from logrca.preprocessing.v22_pilot import SPAN, parent_edges


SOURCE_REVISION = "8b6c06a7a15bcecdbf70b611a13b789c5925dc17"
CASES = (
    "re2ob_emailservice_cpu_1",
    "re2tt_ts-order-service_cpu_1",
)
SPLIT = "development_only"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_source_manifest(raw_dir: Path) -> tuple[dict, dict[str, dict]]:
    manifest_path = raw_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("revision") != SOURCE_REVISION
        or manifest.get("license") != "MIT"
        or manifest.get("split") != SPLIT
        or tuple(manifest.get("cases", ())) != CASES
    ):
        raise ValueError("Unexpected RCAEval RE2 source scope or provenance")

    expected_paths = {f"{case}/traces.parquet" for case in CASES}
    matching_records = [
        record
        for record in manifest.get("files", [])
        if record.get("path") in expected_paths
    ]
    trace_records = {record["path"]: record for record in matching_records}
    if len(matching_records) != len(expected_paths) or set(trace_records) != expected_paths:
        raise ValueError("Manifest must contain exactly the two approved trace files")

    for relative_path, record in trace_records.items():
        path = raw_dir / relative_path
        if not path.is_file() or path.stat().st_size != record.get("bytes"):
            raise ValueError(f"Missing or size-mismatched source file: {relative_path}")
        if sha256_file(path) != record.get("sha256"):
            raise ValueError(f"Source checksum mismatch: {relative_path}")
    return manifest, trace_records


def _encoded(value: str) -> str:
    return quote(value, safe="")


def _entity_id(case: str, trace_id: str, service_name: str) -> str:
    return (
        f"re2:{case}:trace:{_encoded(trace_id)}:"
        f"service:{_encoded(service_name)}"
    )


def _identity_scope(case: str, trace_id: str) -> str:
    return f"rcaeval-re2:{case}:trace:{_encoded(trace_id)}"


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def _replay_representative_trace(
    raw_dir: Path,
    case: str,
    trace_id: str,
    spans: pd.DataFrame,
    calls: pd.DataFrame,
    trace_sha256: str,
) -> dict:
    trace_spans = spans[spans["traceID"] == trace_id]
    trace_calls = calls[calls["traceID"] == trace_id]
    environment_scope = f"rcaeval-re2-pilot-v22:{case}"
    identity_scope = _identity_scope(case, trace_id)
    graph = DkgEvidenceGraph(raw_dir)

    for service_name, observations in trace_spans.groupby("serviceName", sort=True):
        graph.register_node(
            {
                "entity_id": _entity_id(case, trace_id, service_name),
                "service_name": service_name,
                "group_id": case,
                "environment_scope": environment_scope,
                "identity_scope": identity_scope,
                "first_observed_at": int(observations["end_us"].min()),
                "last_observed_at": int(observations["end_us"].max()),
                "span_observations": int(len(observations)),
                "split": SPLIT,
            },
            SPLIT,
        )

    for row in trace_calls.itertuples(index=False):
        source_id = _entity_id(case, trace_id, row.serviceName_parent)
        target_id = _entity_id(case, trace_id, row.serviceName_child)
        locator = (
            f"{case}/traces.parquet#"
            + urlencode(
                {
                    "traceID": trace_id,
                    "parentSpanID": row.spanID_parent,
                    "spanID": row.spanID_child,
                }
            )
        )
        graph.ingest_edge(
            {
                "source_entity_id": source_id,
                "target_entity_id": target_id,
                "relation_type": "TRACE_PARENT_CHILD",
                "classification": "runtime_observed",
                "identity_scope": identity_scope,
                "split": SPLIT,
                "timestamp": int(row.observed_us),
                "time_window": {
                    "start": int(min(row.startTime_parent, row.startTime_child)),
                    "end": int(max(row.end_us_parent, row.end_us_child)),
                },
                "evidence_ref": {
                    "kind": "trace_span",
                    "locator": locator,
                    "sha256": trace_sha256,
                    "trace_id": trace_id,
                    "parent_span_id": row.spanID_parent,
                    "span_id": row.spanID_child,
                    "source_service": row.serviceName_parent,
                    "target_service": row.serviceName_child,
                },
            }
        )

    first = int(trace_spans["startTime"].min()) - 1
    last = int(trace_spans["end_us"].max())
    cutoffs = [first + ((last - first) * index // 4) for index in range(5)]
    return {
        "case": case,
        "trace_id": trace_id,
        "group_id": case,
        "identity_scope": identity_scope,
        "split": SPLIT,
        "selection": "trace with the most observed cross-service parent-child spans",
        "frames": [
            graph.snapshot(split=SPLIT, group_id=case, as_of=cutoff)
            for cutoff in cutoffs
        ],
    }


def _build_case(
    raw_dir: Path,
    output_dir: Path,
    case: str,
    trace_record: dict,
) -> dict:
    relative_trace_path = f"{case}/traces.parquet"
    trace_path = raw_dir / relative_trace_path
    trace_sha256 = trace_record["sha256"]
    spans = pd.read_parquet(trace_path, columns=SPAN)
    input_rows = len(spans)
    missing_identity = spans[["traceID", "spanID", "serviceName", "startTime", "duration"]].isna().any(axis=1)
    missing_identity_rows = int(missing_identity.sum())
    negative_duration_rows = int((spans["duration"].dropna() < 0).sum())
    usable = spans.dropna(
        subset=["traceID", "spanID", "serviceName", "startTime", "duration"]
    )
    usable = usable[usable["duration"] >= 0].drop_duplicates().copy()
    duplicate_keys = usable.duplicated(["traceID", "spanID"], keep=False)
    conflicting_span_keys = int(
        usable.loc[duplicate_keys, ["traceID", "spanID"]]
        .drop_duplicates()
        .shape[0]
    )
    usable = usable[~duplicate_keys].copy()
    if not usable["traceID"].map(lambda value: isinstance(value, str)).all():
        raise ValueError(f"Non-string trace identity in {relative_trace_path}")
    if not usable["spanID"].map(lambda value: isinstance(value, str)).all():
        raise ValueError(f"Non-string span identity in {relative_trace_path}")
    if not usable["serviceName"].map(lambda value: isinstance(value, str)).all():
        raise ValueError(f"Non-string service identity in {relative_trace_path}")
    usable["end_us"] = usable["startTime"] + usable["duration"]

    relations = parent_edges(usable)
    same_service = relations["serviceName_parent"] == relations["serviceName_child"]
    calls = relations[~same_service].copy()
    if calls.empty:
        raise ValueError(f"No exact cross-service parent-child spans in {case}")

    nodes = (
        usable.groupby(["traceID", "serviceName"], as_index=False, sort=True)
        .agg(
            first_observed_at=("end_us", "min"),
            last_observed_at=("end_us", "max"),
            span_observations=("spanID", "size"),
        )
        .rename(columns={"traceID": "trace_id", "serviceName": "service_name"})
    )
    nodes["entity_id"] = [
        _entity_id(case, trace_id, service_name)
        for trace_id, service_name in zip(nodes["trace_id"], nodes["service_name"])
    ]
    nodes["group_id"] = case
    nodes["environment_scope"] = f"rcaeval-re2-pilot-v22:{case}"
    nodes["identity_scope"] = nodes["trace_id"].map(
        lambda trace_id: _identity_scope(case, trace_id)
    )
    nodes["split"] = SPLIT
    node_ids = {
        (trace_id, service_name): entity_id
        for trace_id, service_name, entity_id in zip(
            nodes["trace_id"], nodes["service_name"], nodes["entity_id"]
        )
    }

    edges = calls.copy()
    edges["case"] = case
    edges["group_id"] = case
    edges["split"] = SPLIT
    edges["trace_id"] = edges["traceID"]
    edges["source_service"] = edges["serviceName_parent"]
    edges["target_service"] = edges["serviceName_child"]
    edges["source_entity_id"] = [
        node_ids[(trace_id, service_name)]
        for trace_id, service_name in zip(edges["traceID"], edges["serviceName_parent"])
    ]
    edges["target_entity_id"] = [
        node_ids[(trace_id, service_name)]
        for trace_id, service_name in zip(edges["traceID"], edges["serviceName_child"])
    ]
    edges["identity_scope"] = edges["traceID"].map(
        lambda trace_id: _identity_scope(case, trace_id)
    )
    edges["relation_type"] = "TRACE_PARENT_CHILD"
    edges["classification"] = "runtime_observed"
    edges["timestamp"] = edges["observed_us"]
    edges["window_start"] = edges[["startTime_parent", "startTime_child"]].min(axis=1)
    edges["window_end"] = edges[["end_us_parent", "end_us_child"]].max(axis=1)
    edges["parent_span_id"] = edges["spanID_parent"]
    edges["span_id"] = edges["spanID_child"]
    edges["evidence_kind"] = "trace_span"
    edges["evidence_sha256"] = trace_sha256
    edges["evidence_locator"] = [
        f"{case}/traces.parquet#"
        + urlencode(
            {
                "traceID": trace_id,
                "parentSpanID": parent_span_id,
                "spanID": span_id,
            }
        )
        for trace_id, parent_span_id, span_id in zip(
            edges["traceID"], edges["spanID_parent"], edges["spanID_child"]
        )
    ]
    edge_columns = [
        "case",
        "group_id",
        "split",
        "trace_id",
        "identity_scope",
        "source_entity_id",
        "target_entity_id",
        "source_service",
        "target_service",
        "parent_span_id",
        "span_id",
        "relation_type",
        "classification",
        "timestamp",
        "window_start",
        "window_end",
        "evidence_kind",
        "evidence_locator",
        "evidence_sha256",
    ]
    node_columns = [
        "entity_id",
        "service_name",
        "trace_id",
        "group_id",
        "environment_scope",
        "identity_scope",
        "split",
        "first_observed_at",
        "last_observed_at",
        "span_observations",
    ]

    case_output = output_dir / case
    case_output.mkdir()
    nodes[node_columns].to_parquet(
        case_output / "nodes.parquet", index=False, compression="zstd"
    )
    edges[edge_columns].to_parquet(
        case_output / "edges.parquet", index=False, compression="zstd"
    )

    trace_counts = calls.groupby("traceID").size().sort_values(ascending=False)
    representative_trace = trace_counts.index[0]
    replay = _replay_representative_trace(
        raw_dir,
        case,
        representative_trace,
        usable,
        calls,
        trace_sha256,
    )
    _write_json(case_output / "replay.json", replay)

    source_services = set(calls["serviceName_parent"]) | set(calls["serviceName_child"])
    unique_pairs = calls[["serviceName_parent", "serviceName_child"]].drop_duplicates()
    return {
        "split": SPLIT,
        "training_eligible": False,
        "source_trace_file": relative_trace_path,
        "source_trace_sha256": trace_sha256,
        "input_span_rows": input_rows,
        "missing_identity_rows": missing_identity_rows,
        "negative_duration_rows": negative_duration_rows,
        "usable_unique_spans": int(len(usable)),
        "conflicting_trace_span_keys_excluded": conflicting_span_keys,
        "unique_trace_ids": int(usable["traceID"].nunique()),
        "case_groups": 1,
        "trace_scoped_service_nodes": int(len(nodes)),
        "services_in_cross_service_edges": len(source_services),
        "parent_child_relations": int(len(relations)),
        "same_service_parent_child_relations_excluded": int(same_service.sum()),
        "cross_service_parent_child_edges": int(len(calls)),
        "unique_directed_service_pairs": int(len(unique_pairs)),
        "representative_trace_id": representative_trace,
        "representative_trace_edges": int(trace_counts.iloc[0]),
        "causal_or_root_cause_labels_created": 0,
        "action_outcome_labels_created": 0,
    }


def run(raw_dir: Path, output_dir: Path) -> dict:
    raw_dir = raw_dir.resolve(strict=True)
    if not raw_dir.is_dir():
        raise ValueError("Raw evidence path must be a directory")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite derived output: {output_dir}")
    manifest, trace_records = validate_source_manifest(raw_dir)
    output_dir.mkdir(parents=True)

    coverage = {
        "source_revision": SOURCE_REVISION,
        "source_license": "MIT",
        "split": SPLIT,
        "training_eligible": False,
        "grouping_policy": "one independent group per source case; traces are nested observations",
        "relation_policy": (
            "exact parentSpanID-to-spanID links within traceID; cross-service only; "
            "observed call nesting is not causal or root-cause evidence"
        ),
        "cases": {},
    }
    output_files = {}
    for case in CASES:
        case_summary = _build_case(
            raw_dir,
            output_dir,
            case,
            trace_records[f"{case}/traces.parquet"],
        )
        coverage["cases"][case] = case_summary
        for filename in ("nodes.parquet", "edges.parquet", "replay.json"):
            path = output_dir / case / filename
            relative_path = f"{case}/{filename}"
            output_files[relative_path] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }

    _write_json(output_dir / "coverage.json", coverage)
    output_files["coverage.json"] = {
        "bytes": (output_dir / "coverage.json").stat().st_size,
        "sha256": sha256_file(output_dir / "coverage.json"),
    }
    derived_manifest = {
        "schema_version": 1,
        "source_manifest_sha256": sha256_file(raw_dir / "manifest.json"),
        "source_revision": manifest["revision"],
        "source_license": manifest["license"],
        "split": SPLIT,
        "training_eligible": False,
        "case_groups": list(CASES),
        "source_trace_files": {
            path: {
                "bytes": record["bytes"],
                "sha256": record["sha256"],
            }
            for path, record in sorted(trace_records.items())
        },
        "derived_files": output_files,
        "test_accessed": False,
    }
    _write_json(output_dir / "manifest.json", derived_manifest)
    return coverage


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a checksum-verified, development-only DKG replay from the "
            "two pinned RCAEval RE2 trace captures."
        )
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "rcaeval-re2-pilot-v22",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "dkg-re2-development-v1",
    )
    args = parser.parse_args()
    coverage = run(args.raw_dir, args.output_dir)
    print(json.dumps(coverage, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
