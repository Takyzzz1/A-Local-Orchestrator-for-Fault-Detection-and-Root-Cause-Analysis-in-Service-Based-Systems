"""Stream the nine RCAEval v2 subsets into bounded Parquet row groups."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq

from rcaeval_disk_guard import check_resources

SOURCE_MD5 = {
    "RE2-SS": "bd747a8fc7c5be00c613e13fbf9dd74b",
    "RE2-OB": "b9e23f8842c404b396ffd2becff15de4",
    "RE3-SS": "467964eddb2a4fef4d6486c4679e749b",
    "RE3-OB": "96947589084348f9d12cba370313458e",
    "RE2-TT": "a7fbcd1ada406067dcc50771ae398408",
    "RE3-TT": "ae1eb5906fb4d13a16a6a5e58faaf30b",
    "RE1-OB": "47cce26ed24140e8974e68f9db2a5e9c",
    "RE1-SS": "d2b15cbd3bb3cf6ec5f3cc65f7fac225",
    "RE1-TT": "48a26925ce47fd4bcfbedbae4f31475b",
}
CASE_COUNTS = {"RE1": 125, "RE2": 90, "RE3": 30}
TRACE_COLUMNS = ("traceID", "spanID", "parentSpanID", "serviceName", "methodName",
                 "operationName", "startTime", "duration", "statusCode")
LOG_COLUMNS = ("timestamp", "container_name", "message")
RESOURCE_FAULTS = frozenset(("cpu", "mem", "disk", "delay", "loss", "socket"))
CODE_FAULTS = frozenset(("f1", "f2", "f3", "f4", "f5"))


def unique_header(columns):
    """Preserve duplicate release columns under deterministic unique names."""
    used = set()
    reserved = set(columns)
    names = []
    for column in columns:
        name = column
        suffix = 2
        while name in used or (name != column and name in reserved):
            name = f"{column}__{suffix}"
            suffix += 1
        used.add(name)
        names.append(name)
    return names


def convert_member(archive, member, destination, labels):
    """Write bounded batches and reconcile counts, nulls and source samples."""
    with archive.open(member) as stream:
        columns = next(csv.reader([stream.readline().decode("utf-8-sig")]))
    filename = PurePosixPath(member).name
    series = filename not in {"traces.csv", "logs.csv"}
    header = unique_header(columns)
    if series:
        selected = header
        # Both integer- and decimal-formatted Unix seconds occur in the release.
        types = {name: pa.float64() if original == "time" else pa.float32()
                 for original, name in zip(columns, header)}
    else:
        expected = TRACE_COLUMNS if filename == "traces.csv" else LOG_COLUMNS
        selected = [column for column in expected if column in columns]
        if not {"traceID", "spanID", "serviceName", "startTime", "duration"}.issubset(selected) and filename == "traces.csv":
            raise ValueError(f"Missing span columns in {member}: {columns}")
        types = {column: pa.string() for column in selected}
        if "message" in selected:
            types["message"] = pa.binary()
        for column in set(selected) & {"startTime", "duration", "timestamp"}:
            types[column] = pa.int64()
    temporary = destination.with_suffix(".part")
    total = 0
    nulls = Counter()
    first = None
    source_first = None
    previous = None
    with archive.open(member) as stream:
        reader = arrow_csv.open_csv(
            stream, read_options=arrow_csv.ReadOptions(block_size=4 * 1024**2, encoding="utf8",
                                                        column_names=header, skip_rows=1),
            parse_options=arrow_csv.ParseOptions(newlines_in_values=filename == "logs.csv"),
            convert_options=arrow_csv.ConvertOptions(column_types=types, include_columns=selected,
                                                     check_utf8=True),
        )
        schema = pa.schema([*reader.schema, *((key, pa.string()) for key in labels)])
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for batch in reader:
                check_resources(destination)
                if not batch.num_rows:
                    continue
                if series:
                    time = batch.column("time")
                    if total == 0:
                        source_first = time[0].as_py()
                    timestamps = pc.drop_null(time).to_pylist()
                    if pc.any(pc.invert(pc.is_finite(time))).as_py():
                        raise ValueError(f"Invalid timestamp boundary in {member}")
                    if timestamps:
                        if (previous is not None and timestamps[0] < previous) or any(
                            a > b for a, b in zip(timestamps, timestamps[1:])
                        ):
                            raise ValueError(f"Nonmonotonic timestamps in {member}")
                        previous = timestamps[-1]
                        first = timestamps[0] if first is None else first
                for column, values in zip(selected, batch.columns):
                    if series and column != "time" and pc.any(pc.invert(pc.is_finite(values))).as_py():
                        raise ValueError(f"Nonfinite value in {member}: {column}")
                    nulls[column] += values.null_count
                metadata = [pa.repeat(value, batch.num_rows) for value in labels.values()]
                writer.write_batch(pa.RecordBatch.from_arrays([*batch.columns, *metadata], schema=schema))
                total += batch.num_rows
    with archive.open(member) as stream:
        if filename == "logs.csv":
            source_rows = sum(bool(row) for row in csv.reader(io.TextIOWrapper(stream, encoding="utf-8", errors="replace", newline=""))) - 1
        else:
            source_rows = sum(bool(line.strip()) for line in stream) - 1
    with pq.ParquetFile(temporary) as parquet:
        if total != source_rows or parquet.metadata.num_rows != total:
            raise ValueError(f"Row count mismatch in {member}: CSV={source_rows}, parsed={total}, parquet={parquet.metadata.num_rows}")
        if total and series:
            sample = next(parquet.iter_batches(batch_size=1, columns=["time"]))
            if sample.column(0)[0].as_py() != source_first:
                raise ValueError(f"Sample timestamp mismatch in {member}")
    temporary.replace(destination)
    return {"rows": total, "first": first, "last": previous,
            "columns": columns, "parquet_columns": selected,
            "nulls": {name: count for name, count in nulls.items() if count}}


def convert(zip_path, output):
    subset = zip_path.stem
    dataset, system = subset.split("-")
    before, _ = check_resources(output)
    with zip_path.open("rb") as stream:
        md5 = hashlib.file_digest(stream, "md5").hexdigest()
        stream.seek(0)
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if md5 != SOURCE_MD5[subset]:
        raise ValueError(f"{subset} v2 MD5 mismatch: {md5}")
    staging = output.with_name(output.name + ".partial")
    if output.exists():
        raise FileExistsError(output)
    staging.mkdir(parents=True, exist_ok=True)
    cases = []
    with ZipFile(zip_path) as archive:
        members = Counter(PurePosixPath(i.filename).name for i in archive.infolist() if not i.is_dir())
        names = set(archive.namelist())
        metric_name = "data.csv" if dataset == "RE1" else "metrics.csv"
        for member in sorted(names):
            match = re.fullmatch(rf"{subset}/([\w-]+?)_([a-z]+(?:\d+(?:_\d+)?)?)/(\d+)/inject_time\.txt", member)
            if not match:
                continue
            service, source_fault, repetition = match.groups()
            fault = source_fault.split("_", 1)[0]
            if fault not in (CODE_FAULTS if dataset == "RE3" else RESOURCE_FAULTS):
                raise ValueError(f"Unknown benchmark fault in {member}: {fault}")
            case_id = f"{dataset.lower()}{system.lower()}_{service}_{source_fault}_{repetition}"
            labels = dict(dataset=dataset, system=system, case_id=case_id, fault_type=fault,
                          root_service=service, root_indicator=source_fault, label_source="benchmark-injection")
            part = staging / f"dataset={dataset}" / f"system={system}" / f"case_id={case_id}"
            part.mkdir(parents=True, exist_ok=True)
            prefix = member.rsplit("/", 1)[0]
            injection = int(archive.read(member).strip())
            selected = [metric_name, "logts.csv", "traces.csv"]
            if dataset == "RE3":
                selected.append("logs.csv")
            tables = {name: convert_member(archive, f"{prefix}/{name}", part / Path(name).with_suffix(".parquet"), labels)
                      for name in selected if name == metric_name or f"{prefix}/{name}" in names}
            metrics = tables[metric_name]
            in_metric_range = metrics["first"] is not None and metrics["first"] < injection <= metrics["last"]
            case = {**labels, "source_fault_type": source_fault, "inject_time_unix_s": injection,
                    "in_metric_range": in_metric_range, "tables": tables}
            indicator_member = f"{prefix}/root_cause.txt"
            if indicator_member in names:
                with archive.open(indicator_member) as evidence:
                    sample = evidence.read(8193)
                case["root_indicator_evidence"] = {
                    "member": indicator_member,
                    "sample": sample[:8192].decode("utf-8", errors="replace"),
                    "truncated": len(sample) > 8192,
                }
            cases.append(case)
            print(f"{subset} {len(cases)}/{CASE_COUNTS[dataset]} {case_id}", flush=True)
    if len(cases) != CASE_COUNTS[dataset]:
        raise ValueError(f"Unexpected {subset} inventory: {len(cases)} cases, {members}")
    (staging / "validation.json").write_text(
        json.dumps({"members": members, "cases": cases}, indent=2), encoding="utf-8")
    size = sum(file.stat().st_size for file in staging.rglob("*.parquet"))
    after, _ = check_resources(output)
    with (staging / "MANIFEST.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["zip", "md5", "sha256", "cases", "zip_bytes", "parquet_bytes",
                         "validated_at_utc_plus_7", "disk_free_before", "disk_free_after"])
        writer.writerow([zip_path.name, md5, sha256, len(cases), zip_path.stat().st_size, size,
                         datetime.now(timezone(timedelta(hours=7))).isoformat(), before, after])
    staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.zip_path, args.output)
