"""Inventory requested raw and processed artifacts without opening either holdout."""

import json
import sqlite3
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"group_id", "collection_group_id", "incident_id", "entity_id", "target_entity_id",
        "source_entity_id", "source_case_id", "capture_id", "relation_id", "split", "application_family"}
LABELS = {"label_source", "target_type", "verification_status", "entity_class", "class_name", "phase",
          "label_basis", "event_label", "relation_type", "edge_status"}


def inventory(path):
    record = {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size}
    if path.suffix == ".parquet":
        parquet = pq.ParquetFile(path)
        record.update(rows=parquet.metadata.num_rows, schema={f.name: str(f.type) for f in parquet.schema_arrow})
        record["key_columns"] = sorted(KEYS & set(parquet.schema_arrow.names))
        record["label_columns"] = sorted(LABELS & set(parquet.schema_arrow.names))
        if record["key_columns"] or record["label_columns"]:
            cols = record["key_columns"] + record["label_columns"]
            table = parquet.read(columns=cols)
            record["distinct_keys"] = {name: pc.count_distinct(table[name]).as_py() for name in record["key_columns"]}
            record["label_counts"] = {name: pc.value_counts(table[name]).to_pylist() for name in record["label_columns"]}
            if {"source_entity_id", "target_entity_id"} <= set(cols):
                record["edges"] = parquet.metadata.num_rows
    elif path.suffix == ".arrow":
        with pa.memory_map(str(path), "r") as source:
            try:
                reader = pa.ipc.open_file(source)
            except pa.ArrowInvalid:
                source.seek(0)
                reader = pa.ipc.open_stream(source)
            record["schema"] = {field.name: str(field.type) for field in reader.schema}
    elif path.suffix == ".sqlite":
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            record["schema"] = dict(db.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name"
            ))
    elif path.suffix in {".json", ".jsonl"}:
        try:
            with path.open(encoding="utf-8-sig") as source:
                obj = json.loads(source.readline()) if path.suffix == ".jsonl" else json.load(source)
            sample = obj if isinstance(obj, dict) else (obj[0] if obj and isinstance(obj[0], dict) else {})
            record["schema"] = {key: type(value).__name__ for key, value in sample.items()}
        except (UnicodeError, ValueError, TypeError):
            record["schema"] = "unreadable JSON"
    return record


def main():
    processed = ROOT / "data/processed"
    roots = [processed / f"unified-v{i}" for i in range(3, 9)]
    roots += [processed / f"gnn0-dev-tensors-v{i}" for i in range(5, 9)]
    roots += [processed / "gnn12-full-cohort-v1", ROOT / "data/raw"]
    result = {}
    for folder in roots:
        files = [inventory(file) for file in sorted(folder.rglob("*")) if file.is_file()]
        result[folder.relative_to(ROOT).as_posix()] = {
            "files": files, "file_count": len(files), "total_bytes": sum(f["bytes"] for f in files),
            "files_by_suffix": Counter(Path(f["path"]).suffix for f in files),
        }
    out = ROOT / "runs/rebuild/PHASE3D_INVENTORY.json"
    out.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print("Inventoried", sum(r["file_count"] for r in result.values()), "files")


if __name__ == "__main__":
    main()
