"""Extract additional evidence views without changing any frozen split."""

from datetime import datetime
import hashlib
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from logrca.preprocessing.gnn0_graph import dump, rows

MEASUREMENT = {
    "status",
    "status_code",
    "elapsed_ns",
    "requests",
    "connections",
    "response_bytes",
    "healthy_status",
    "latency_ms",
    "duration_ms",
    "total",
    "count",
    "bytes",
    "size",
    "event_elapsed_seconds",
    "boolean_ratio",
}


def evidence(root, data, out):
    nodes = rows(
        data,
        "nodes",
        ["entity_id", "split", "target", "group_id", "feature_available", "representation"],
    )
    by_id = {r["entity_id"]: i for i, r in enumerate(nodes)}
    unified = root / "data/processed/unified-v3"
    captures = {
        r["entity_id"]: r
        for r in rows(unified, "entities", ["entity_id", "provenance", "representation"])
        if r["entity_id"] in by_id and r["entity_id"].startswith("local-runtime-captures:")
    }
    sums = np.zeros((len(nodes), len(MEASUREMENT)), dtype=np.float32)
    counts = np.zeros_like(sums)
    fields = {key: i for i, key in enumerate(sorted(MEASUREMENT))}
    examples = []
    for batch in pq.ParquetFile(unified / "observations.parquet").iter_batches(
        columns=["entity_id", "values", "observation_mask", "provenance", "payload"],
        batch_size=10000,
        use_threads=False,
    ):
        selected = pc.is_in(batch[0], value_set=pa.array(list(captures)))
        for r in batch.filter(selected).to_pylist():
            key = r["entity_id"]
            i = by_id[key]
            masks = dict(r["observation_mask"] or [])
            allowed = {"observed", "observed_no_error"}
            measurements = [
                (name.split(".")[-1], value, name)
                for name, value in r["values"] or []
                if masks.get(name, masks.get("runtime_event")) in allowed
            ]
            if masks.get("runtime_event") in allowed and r["payload"]:
                obj = json.loads(r["payload"])
                values = obj if isinstance(obj, list) else [obj]
                stamps, switches = [], []
                for entry in values:
                    if not isinstance(entry, dict):
                        continue
                    stamp = entry.get("timestamp")
                    if isinstance(stamp, str):
                        parsed = datetime.fromisoformat(stamp)
                        if parsed.tzinfo is not None:
                            stamps.append(parsed.timestamp())
                    if isinstance(entry.get("value"), bool):
                        switches.append(entry["value"])
                if len(stamps) > 1:
                    measurements.append(
                        ("event_elapsed_seconds", max(stamps) - min(stamps), "timestamp")
                    )
                if switches:
                    measurements.append(
                        ("boolean_ratio", sum(switches) / len(switches), "boolean value")
                    )
            for term, value, name in measurements:
                if term in fields and value is not None and math.isfinite(value):
                    col = fields[term]
                    sums[i, col] += math.copysign(math.log1p(abs(value)), value)
                    counts[i, col] += 1
                    examples.append(
                        dict(
                            entity_id=key, field=term, source_field=name, provenance=r["provenance"]
                        )
                    )
    np.savez(
        out / "measurement-view.npz",
        values=sums / np.maximum(counts, 1),
        observed=counts > 0,
        entity_ids=np.asarray([r["entity_id"] for r in nodes]),
    )
    pq.write_table(pa.Table.from_pylist(examples), out / "measurement-evidence.parquet")
    supported = defaultdict(set)
    newly = Counter()
    for i, r in enumerate(nodes):
        present = r["feature_available"] or bool(counts[i].any())
        if present:
            supported[r["target"], r["split"]].add(r["group_id"])
        if not r["feature_available"] and present:
            newly[r["target"], r["split"]] += 1
    categories = sorted({r["target"] for r in nodes})
    dump(
        out / "feature-support.json",
        dict(
            fields=list(fields),
            derived_evidence_rows=len(examples),
            classes=[
                dict(
                    class_name=k,
                    train_groups=len(supported[k, "train"]),
                    validation_groups=len(supported[k, "validation"]),
                    newly_featured_train=newly[k, "train"],
                    newly_featured_validation=newly[k, "validation"],
                )
                for k in categories
            ],
        ),
    )
    dependencies(root, data, by_id, nodes, out)
    recoveries = [
        r
        for r in rows(unified, "incidents")
        if r["recovery_status"] == "verified" and r["incident_id"] in by_id
    ]
    literal = set()
    matched = []
    for p in sorted((root / "data/raw/local-runtime-captures").glob("*/runtime.json")):
        obj = json.loads(p.read_text(encoding="utf-8-sig"))
        queue = [obj]
        while queue:
            value = queue.pop()
            if isinstance(value, dict):
                for k, v in value.items():
                    if re.fullmatch(
                        r"(?:executed_)?(?:remediation|remedial|recovery)(?:_\w+)?|action_type|executed_actions",
                        k,
                        re.I,
                    ):
                        literal.add(k)
                        matched.append(p.parent.name)
                    if isinstance(v, (list, dict)):
                        queue.append(v)
            elif isinstance(value, list):
                queue.extend(i for i in value if isinstance(i, (list, dict)))
    n_actions = pq.ParquetFile(unified / "actions.parquet").metadata.num_rows
    dump(
        out / "action-evidence.json",
        dict(
            actions=n_actions,
            verified_recoveries=recoveries,
            raw_explicit_action_keys=sorted(literal),
            matched_captures=sorted(set(matched)),
            status="unavailable_without_observed_action",
        ),
    )


def dependencies(root, data, by_id, nodes, out):
    raw = root / "data/raw/rcaeval-re2-traces-v1"
    trace = root / "data/processed/gnn0-multiclass-v2/rcaeval-re2"
    members = {
        r["entity_id"] for r in rows(trace, "entities", ["entity_id"]) if r["entity_id"] in by_id
    }
    found = []
    for p in sorted(raw.glob("*.parquet")):
        spans = {}
        case = p.stem
        with p.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        index = 0
        for batch in pq.ParquetFile(p).iter_batches(
            columns=["traceID", "spanID", "parentSpanID", "serviceName", "startTimeMillis"],
            batch_size=20000,
            use_threads=False,
        ):
            for r in batch.to_pylist():
                key = f"re2:{case}:{r['traceID']}:{r['spanID']}"
                if key in members:
                    spans[r["traceID"], r["spanID"]] = (key, r, index)
                index += 1
        for key, r, line in spans.values():
            pspan = spans.get((r["traceID"], r["parentSpanID"]))
            if (
                not pspan
                or not r["serviceName"]
                or not pspan[1]["serviceName"]
                or r["serviceName"] == pspan[1]["serviceName"]
            ):
                continue
            a, b = nodes[by_id[pspan[0]]], nodes[by_id[key]]
            if a["split"] != b["split"] or r["startTimeMillis"] is None:
                continue
            found.append(
                dict(
                    case=case,
                    trace_id=r["traceID"],
                    split=b["split"],
                    from_service=pspan[1]["serviceName"],
                    to_service=r["serviceName"],
                    time_ms=r["startTimeMillis"],
                    from_span=pspan[0],
                    to_span=key,
                    evidence_rows=[pspan[2], line],
                    sha256=digest,
                )
            )
    pq.write_table(pa.Table.from_pylist(found), out / "service-dependencies.parquet")
    dump(
        out / "dependency-summary.json",
        dict(
            edges=len(found),
            scopes=sorted({r["case"] for r in found}),
            re1_candidate_graph_edges=0,
            comparison_status="unavailable: RE2 trace and RE1 labeled incident identities do not share capture or deployment",
        ),
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    root = Path.cwd()
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    evidence(root, root / "data/processed/gnn0-frozen71-v2", out)
