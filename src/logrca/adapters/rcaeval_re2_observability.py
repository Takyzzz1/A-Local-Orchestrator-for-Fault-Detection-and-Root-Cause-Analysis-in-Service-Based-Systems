"""Extract log records and capture-scoped metric series without exporting messages."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from logrca.adapters.rcaeval_re2_traces import REVISION, SOURCE, write_tables
from logrca.schema import SCHEMA_VERSION

CASE_SPLITS = {
    "re2ob_checkoutservice_cpu_1": "train",
    "re2ob_currencyservice_cpu_1": "train",
    "re2ss_carts_cpu_1": "validation",
    "re2tt_ts-auth-service_cpu_1": "validation",
}


def build(root: Path, output: Path):
    tables = defaultdict(list)
    input_dir = root / "data/raw/rcaeval-re2-logs-v1"
    input_counts = {}

    def provenance(case, filename, digest, locator):
        return dict(
            source_id="RCAEval-RE2",
            source_uri=f"{SOURCE}/{case}/{filename}",
            source_revision=REVISION,
            artifact_sha256=digest,
            locator=locator,
            source_record_id=locator,
        )

    def add_entity(key, kind, case, source):
        group = f"re2-observability:{case}"
        base = dict(
            schema_version=SCHEMA_VERSION,
            source_case_id=group,
            collection_group_id=group,
            provenance=source,
        )
        tables["entities"].append(
            dict(
                base,
                entity_id=key,
                representation="capture_scoped_observability",
                identity_resolution_status="capture_scoped_unresolved",
            )
        )
        label_base = {k: v for k, v in base.items() if k != "source_case_id"}
        tables["labels"].append(
            dict(
                label_base,
                label_id=key + ":label",
                target_id=key,
                target_type="entity_type",
                target_entity_id=key,
                value=kind,
                label_source="rule",
                verification_status="source_schema",
                evidence_ids=[source["locator"]],
            )
        )
        tables["splits"].append(dict(capture_id=key, group_id=group, split=CASE_SPLITS[case]))

    def observe(entity, kind, case, time, values, source):
        tables["observations"].append(
            dict(
                schema_version=SCHEMA_VERSION,
                observation_id=f"{entity}:{source['locator']}",
                entity_id=entity,
                timestamp_unix_seconds=time,
                signal_kind=kind,
                collection_group_id=f"re2-observability:{case}",
                provenance=source,
                values=list(values.items()),
                observation_mask=[(key, "observed") for key in values],
            )
        )

    for case in CASE_SPLITS:
        for modality, local_suffix in (("logs", ".parquet"), ("metrics", ".metrics.parquet")):
            path = input_dir / (case + local_suffix)
            if not path.exists():
                continue
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            parquet = pq.ParquetFile(path)
            filename = f"{modality}.parquet"
            input_counts[f"{case}/{filename}"] = dict(rows=parquet.metadata.num_rows, sha256=digest)
            if modality == "logs":
                offset = 0
                for batch in parquet.iter_batches(
                    batch_size=4096, columns=["timestamp", "message"], use_threads=False
                ):
                    for i, row in enumerate(batch.to_pylist(), offset):
                        if (
                            i % 64
                            or not isinstance(row["timestamp"], int)
                            or not isinstance(row["message"], str)
                        ):
                            continue
                        source = provenance(case, filename, digest, f"row={i}")
                        key = f"re2-observability:{case}:log:{i}"
                        add_entity(key, "LogEvent", case, source)
                        observe(
                            key,
                            "log",
                            case,
                            row["timestamp"],
                            {"message_bytes": len(row["message"].encode("utf-8"))},
                            source,
                        )
                    offset += batch.num_rows
            else:
                if "time" not in parquet.schema_arrow.names:
                    raise ValueError("RE2 metrics timestamp column missing")
                data = parquet.read(use_threads=False)
                sample = data.take(list(range(0, data.num_rows, 12)))
                stamps = sample["time"].to_pylist()
                for column_no, column in enumerate(sample.column_names):
                    if column == "time":
                        continue
                    measurements = [
                        (i, t, v)
                        for i, (t, v) in enumerate(zip(stamps, sample[column].to_pylist()))
                        if isinstance(t, int) and isinstance(v, (float, int)) and math.isfinite(v)
                    ]
                    if not measurements:
                        continue
                    key = f"re2-observability:{case}:metric:{column_no}"
                    add_entity(
                        key,
                        "MetricSeries",
                        case,
                        provenance(case, filename, digest, f"column={column_no}"),
                    )
                    for i, stamp, value in measurements:
                        source = provenance(
                            case, filename, digest, f"row={i * 12};column={column_no}"
                        )
                        observe(key, "metric", case, stamp, {"value": float(value)}, source)
    write_tables(output, tables)
    (output / "sources.json").write_text(
        json.dumps(
            dict(
                inputs=input_counts,
                license="MIT",
                labels=Counter(row["value"] for row in tables["labels"]),
                observations=len(tables["observations"]),
                note="Only message byte length is exported. No authoritative log or series IDs.",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
