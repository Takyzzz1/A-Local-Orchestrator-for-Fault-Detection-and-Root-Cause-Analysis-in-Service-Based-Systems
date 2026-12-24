"""Normalize identity-scoped RCAEval RE2 traces into LogRCA tables."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from logrca.schema import (
    ENTITY_SCHEMA,
    LABEL_SCHEMA,
    OBSERVATION_SCHEMA,
    RELATION_SCHEMA,
    SPLIT_SCHEMA,
    SCHEMA_VERSION,
)

REVISION = "8b6c06a7a15bcecdbf70b611a13b789c5925dc17"
SOURCE = f"https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/{REVISION}"
CASES = {
    "re2ob_checkoutservice_cpu_1": ("Online Boutique", "train"),
    "re2tt_ts-auth-service_cpu_1": ("Train Ticket", "validation"),
}
TABLES = {
    "entities": ENTITY_SCHEMA,
    "labels": LABEL_SCHEMA,
    "observations": OBSERVATION_SCHEMA,
    "relations": RELATION_SCHEMA,
    "splits": SPLIT_SCHEMA,
}


def write_tables(output, tables):
    for name, schema in TABLES.items():
        pq.write_table(
            pa.Table.from_pylist(tables[name], schema=schema), output / f"{name}.parquet"
        )


def build(root: Path, output: Path):
    tables = defaultdict(list)
    counts = {}
    for case, (family, split) in CASES.items():
        path = root / "data" / "raw" / "rcaeval-re2-traces-v1" / f"{case}.parquet"
        digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        prefix = f"re2:{case}:"
        traces = defaultdict(dict)
        rejected = set()
        selected = {}
        columns = ["traceID", "spanID", "parentSpanID", "startTime", "duration", "operationName"]
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=8192, columns=columns, use_threads=False
        ):
            for index, row in enumerate(batch.to_pylist(), offset):
                trace, span = row["traceID"], row["spanID"]
                if not isinstance(trace, str) or not trace or not isinstance(span, str) or not span:
                    continue
                if trace not in selected:
                    selected[trace] = hashlib.sha256(trace.encode()).digest()[0] % 64 == 0
                if not selected[trace]:
                    continue
                signature = tuple(row.values())
                previous = traces[trace].get(span)
                if previous is not None and previous[0] != signature:
                    rejected.add(trace)
                elif previous is None:
                    traces[trace][span] = (signature, index)
            offset += batch.num_rows

        def provenance(index):
            return dict(
                source_id="RCAEval-RE2",
                source_uri=f"{SOURCE}/{case}/traces.parquet",
                source_revision=REVISION,
                artifact_sha256=digest,
                locator=f"traces.parquet#row={index}",
                source_record_id=str(index),
            )

        def record(key, kind, group, index):
            base = dict(
                schema_version=SCHEMA_VERSION, deployment_id=prefix, provenance=provenance(index)
            )
            tables["entities"].append(
                dict(
                    base,
                    entity_id=key,
                    representation="trace_native",
                    identity_resolution_status="resolved",
                    source_case_id=prefix,
                    collection_group_id=group,
                    application_family=family,
                )
            )
            tables["labels"].append(
                dict(
                    base,
                    label_id=key + ":label",
                    target_type="entity_type",
                    target_id=key,
                    target_entity_id=key,
                    value=kind,
                    label_source="rule",
                    verification_status="source_schema",
                    evidence_ids=[f"{digest}#row={index}"],
                    collection_group_id=group,
                )
            )
            tables["splits"].append(dict(capture_id=key, group_id=group, split=split))

        def observation(key, group, index, time, values, operation=None):
            tables["observations"].append(
                dict(
                    schema_version=SCHEMA_VERSION,
                    observation_id=key + ":obs",
                    entity_id=key,
                    timestamp_unix_seconds=time // 1_000_000,
                    signal_kind="trace",
                    values=list(values.items()),
                    observation_mask=[(field, "observed") for field in values],
                    payload=json.dumps({"operation": operation})
                    if isinstance(operation, str)
                    else None,
                    collection_group_id=group,
                    deployment_id=prefix,
                    provenance=provenance(index),
                )
            )

        def relation(src, dst, relation_type, start, index, other):
            tables["relations"].append(
                dict(
                    schema_version=SCHEMA_VERSION,
                    relation_id=f"{src}>{dst}",
                    source_entity_id=src,
                    target_entity_id=dst,
                    relation_type=relation_type,
                    valid_from_unix_seconds=start // 1_000_000,
                    deployment_id=prefix,
                    evidence_ids=list(
                        dict.fromkeys([f"{digest}#row={index}", f"{digest}#row={other}"])
                    ),
                    provenance=provenance(index),
                )
            )

        for trace, spans in traces.items():
            if trace in rejected:
                continue
            spans = {
                span: (entry, idx)
                for span, (entry, idx) in spans.items()
                if isinstance(entry[3], int)
                and entry[3] > 0
                and isinstance(entry[4], int)
                and entry[4] >= 0
            }
            if not spans:
                continue
            group = prefix + trace
            earliest, first_idx = min((entry[3], idx) for entry, idx in spans.values())
            cutoff = max(entry[3] + entry[4] for entry, _ in spans.values())
            record(group, "Trace", group, first_idx)
            observation(
                group, group, first_idx, cutoff, {"duration_seconds": (cutoff - earliest) / 1e6}
            )
            for span, (entry, idx) in spans.items():
                _, _, parent, start, duration, operation = entry
                key = f"{group}:{span}"
                record(key, "Span", group, idx)
                observation(
                    key,
                    group,
                    idx,
                    start + duration,
                    {"duration_seconds": duration / 1e6},
                    operation,
                )
                relation(group, key, "contains", start, idx, first_idx)
                if parent != span and parent in spans:
                    parent_entry, parent_index = spans[parent]
                    relation(
                        f"{group}:{parent}",
                        key,
                        "parent_of",
                        max(start, parent_entry[3]),
                        idx,
                        parent_index,
                    )
        counts[case] = dict(
            raw_rows=offset,
            selected_traces=len(traces),
            conflicting_traces=len(rejected),
            sha256=digest,
            family=family,
            split=split,
            license="MIT",
            uri=f"{SOURCE}/{case}/traces.parquet",
        )
    write_tables(output, tables)
    (output / "sources.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
