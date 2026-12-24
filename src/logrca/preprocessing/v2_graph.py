"""Evidence-scoped RE2 trace replay and conservative impact inspection."""

from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

from logrca.training.v2_entity import digest

ROOT = Path(__file__).resolve().parents[3]
TRACE_ROOT = ROOT / "data/raw/rcaeval-re2-pilot-v22"
FROZEN_REL = ROOT / "results/logrca-frozen-evidence-v2/service-dependencies.parquet"
FROZEN_SPANS = ROOT / "data/processed/gnn0-multiclass-v2/rcaeval-re2/entities.parquet"


@lru_cache(maxsize=1)
def catalog():
    evidence = pq.read_table(FROZEN_REL, use_threads=False).to_pylist()
    scopes = defaultdict(int)
    for r in evidence:
        scopes[r["case"], r["trace_id"]] += 1
    return tuple(
        dict(case=k[0], trace_id=k[1], observations=v)
        for k, v in sorted(scopes.items(), key=lambda item: (-item[1], item[0]))
    )


@lru_cache(maxsize=12)
def timeline(case, trace_id):
    if not any(r["case"] == case and r["trace_id"] == trace_id for r in catalog()):
        raise ValueError("trace outside evidence catalog")
    if not FROZEN_SPANS.is_file():
        raise FileNotFoundError(
            f"Legacy trace replay requires the retired normalized span bundle: {FROZEN_SPANS}"
        )
    archive = TRACE_ROOT / case / "traces.parquet"
    original = pq.read_table(
        FROZEN_REL, filters=[("case", "=", case), ("trace_id", "=", trace_id)], use_threads=False
    ).to_pylist()
    hashes = {r["sha256"] for r in original}
    if hashes != {digest(archive)}:
        raise ValueError("raw trace checksum mismatch")
    scope = f"re2:{case}:{trace_id}:"
    indexed = pq.read_table(
        FROZEN_SPANS,
        columns=["entity_id"],
        filters=[("source_case_id", "=", f"re2:{case}:")],
        use_threads=False,
    )["entity_id"].to_pylist()
    allowed = {key[len(scope) :] for key in indexed if key.startswith(scope)}
    # Include only span identities admitted by the frozen normalized source.
    raw = pq.read_table(
        archive,
        columns=[
            "traceID",
            "spanID",
            "parentSpanID",
            "serviceName",
            "operationName",
            "startTime",
            "duration",
            "statusCode",
        ],
        filters=[("traceID", "=", trace_id)],
        use_threads=False,
    ).to_pylist()
    spans = {}
    conflicts = set()
    for r in raw:
        key = r["spanID"]
        if (
            key not in allowed
            or r["startTime"] is None
            or r["duration"] is None
            or r["duration"] < 0
        ):
            continue
        old = spans.get(key)
        if old is not None and old != r:
            conflicts.add(key)
        spans[key] = r
    for key in conflicts:
        spans.pop(key, None)
    nodes = [
        dict(
            span_id=key,
            entity_id=scope + key,
            parent_span_id=r["parentSpanID"],
            service=r["serviceName"],
            operation=r["operationName"],
            start_us=r["startTime"],
            end_us=r["startTime"] + r["duration"],
            duration_us=r["duration"],
            status_code=r["statusCode"],
            provenance=dict(
                raw_sha256=next(iter(hashes)), selector=dict(traceID=trace_id, spanID=key)
            ),
        )
        for key, r in sorted(spans.items(), key=lambda item: (item[1]["startTime"], item[0]))
    ]
    by_id = {r["entity_id"]: r for r in nodes}
    relations = []
    for r in original:
        a, b = by_id.get(r["from_span"]), by_id.get(r["to_span"])
        if a is None or b is None or b["parent_span_id"] != a["span_id"]:
            continue
        relations.append(
            dict(
                source=a["service"],
                target=b["service"],
                type="CALLS",
                observed_at_us=max(a["end_us"], b["end_us"]),
                child_start_us=b["start_us"],
                coverage="observed relation; end of dependence unspecified",
                provenance=dict(
                    raw_sha256=r["sha256"],
                    evidence_rows=r["evidence_rows"],
                    from_span=a["entity_id"],
                    to_span=b["entity_id"],
                ),
            )
        )
    return dict(
        scope=dict(case=case, trace_id=trace_id),
        spans=nodes,
        relations=relations,
        conflicting_spans_excluded=len(conflicts),
    )


def snapshot(case, trace_id, at_us=None):
    data = timeline(case, trace_id)
    last = max((r["end_us"] for r in data["spans"]), default=0)
    first = min((r["start_us"] for r in data["spans"]), default=0)
    clock = last if at_us is None else at_us
    spans = [r for r in data["spans"] if r["end_us"] <= clock]
    seen = defaultdict(list)
    for r in spans:
        seen[r["service"]].append(r["end_us"])
    graph = [r for r in data["relations"] if r["observed_at_us"] <= clock]
    return dict(
        scope=data["scope"],
        at_us=clock,
        first_us=first,
        last_us=last,
        spans=spans,
        edges=graph,
        nodes=[
            dict(
                service=k,
                first_observed_end_us=min(v),
                last_observed_end_us=max(v),
                observation_age_us=clock - max(v),
                observed_spans=len(v),
            )
            for k, v in seen.items()
        ],
        policy="completed spans only; trace-scoped observation, no causal verification",
    )


def paths(edges, root, incoming=False):
    adjacency = defaultdict(set)
    for r in edges:
        a, b = (r["target"], r["source"]) if incoming else (r["source"], r["target"])
        adjacency[a].add(b)
    reached = {root: [root]}
    queue = deque([root])
    while queue:
        a = queue.popleft()
        for b in sorted(adjacency[a]):
            if b not in reached:
                reached[b] = reached[a] + [b]
                queue.append(b)
    reached.pop(root)
    return reached


def impact(snapshot_, service):
    if service not in {r["service"] for r in snapshot_["nodes"]}:
        raise ValueError("service not yet observed at requested time")
    # CALLS goes from caller toward dependency; upstream callers may depend on the selected service.
    return dict(
        service=service,
        potential_upstream_callers=paths(snapshot_["edges"], service, True),
        observed_downstream_dependencies=paths(snapshot_["edges"], service),
        blast_radius_kind="reachability in observed call graph; potential impact only",
        verified_fault_propagation=False,
    )
