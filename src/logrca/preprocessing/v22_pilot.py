"""Normalize same-capture RE2 dependency evidence without joining deployments."""

from pathlib import Path

import numpy as np
import pandas as pd

from logrca.preprocessing.gnn0_graph import dump
from logrca.training.v2_entity import digest, read

SPAN = [
    "traceID",
    "spanID",
    "parentSpanID",
    "serviceName",
    "operationName",
    "startTime",
    "duration",
    "statusCode",
]


def parent_edges(spans):
    parents = spans[["traceID", "spanID", "serviceName", "startTime", "end_us"]]
    joined = spans[spans.parentSpanID.notna()].merge(
        parents,
        left_on=["traceID", "parentSpanID"],
        right_on=["traceID", "spanID"],
        suffixes=("_child", "_parent"),
        validate="many_to_one",
    )
    valid = (joined.spanID_child != joined.spanID_parent) & (
        joined.startTime_parent <= joined.startTime_child
    )
    return joined.loc[valid].assign(
        observed_us=lambda frame: frame[["end_us_child", "end_us_parent"]].max(axis=1)
    )


def snapshot(spans, edges, metrics, trace_id, at):
    trace = spans[(spans.traceID == trace_id) & (spans.end_us <= at)]
    causal = edges[(edges.traceID == trace_id) & (edges.observed_us <= at)]
    measurements = metrics[metrics.time <= at // 1_000_000].tail(1)
    calls = causal[causal.serviceName_parent != causal.serviceName_child]
    return dict(
        at_us=int(at),
        trace_id=trace_id if len(trace) else None,
        services=sorted(trace.serviceName.unique()),
        spans=trace.astype(object).where(trace.notna(), None).to_dict("records"),
        parent_child=causal[["spanID_parent", "spanID_child", "observed_us"]].to_dict("records"),
        calls=calls[["serviceName_parent", "serviceName_child", "observed_us"]].to_dict("records"),
        metrics=measurements.astype(object).where(measurements.notna(), None).to_dict("records"),
    )


def run(root, raw, output):
    raw = Path(raw)
    manifest = read(raw / "manifest.json")
    if manifest["split"] != "development_only" or len(manifest["cases"]) > 2:
        raise ValueError("Unexpected pilot scope")
    hashes = {item["path"]: item["sha256"] for item in manifest["files"]}
    if any(digest(raw / name) != sha for name, sha in hashes.items()):
        raise ValueError("Raw checksum mismatch")
    coverage = {}
    replay = {}
    for case in manifest["cases"]:
        members = raw / case
        path = output / case
        path.mkdir()
        metrics = pd.read_parquet(members / "metrics.parquet").sort_values("time")
        if metrics.time.duplicated().any():
            raise ValueError("Ambiguous metric sample times")
        spans = pd.read_parquet(members / "traces.parquet", columns=SPAN)
        original = len(spans)
        spans = spans.dropna(subset=["traceID", "spanID", "serviceName", "startTime", "duration"])
        spans = spans[spans.duration >= 0].drop_duplicates()
        spans = spans[~spans.duplicated(["traceID", "spanID"], keep=False)].copy()
        spans["end_us"] = spans.startTime + spans.duration
        edges = parent_edges(spans)
        calls = edges[edges.serviceName_child != edges.serviceName_parent]
        start = int(metrics.time.min())
        end = int(metrics.time.max())
        aligned = spans.end_us.between(start * 1_000_000, end * 1_000_000)
        metric_services = {key.rsplit("_", 1)[0] for key in metrics.columns if "_" in key}
        trace_services = set(spans.loc[aligned, "serviceName"])
        shared = sorted(metric_services & trace_services)
        services = trace_services | metric_services
        support = {
            "Service": int(len(shared)),
            "Span": int(len(spans)),
            "Trace": int(spans.traceID.nunique()),
            "MetricSeries": int(len(metrics.columns) - 1),
        }
        edges[
            [
                "traceID",
                "spanID_parent",
                "spanID_child",
                "serviceName_parent",
                "serviceName_child",
                "observed_us",
            ]
        ].to_parquet(path / "span-parent-child.parquet", index=False)
        summary = calls.groupby(["serviceName_parent", "serviceName_child"], as_index=False)[
            "observed_us"
        ].agg(["min", "max", "count"])
        summary.to_parquet(path / "observed-service-dependencies.parquet", index=False)
        best_trace = calls.traceID.value_counts().index[0]
        trace_spans = spans[spans.traceID == best_trace]
        at = int(trace_spans.end_us.max())
        fault = case.split("_")[1]
        injection = int((members / "inject_time.txt").read_text().strip())
        details = dict(
            scope=case,
            deployment_evidence="Publisher case directory plus Unix timestamp overlap and exact service matches",
            physical_deployment_id=None,
            source_sha256={
                key: value for key, value in hashes.items() if key.startswith(case + "/")
            },
            injected_target=fault,
            injected_target_verified_as_cause=False,
            injection_s=injection,
            metric_window_seconds=[start, end],
            span_window_seconds=[int(spans.startTime.min() // 1e6), int(spans.end_us.max() // 1e6)],
            matching_services=shared,
            service_count=len(services),
            input_spans=original,
            usable_spans=len(spans),
            spans_in_metric_time=int(aligned.sum()),
            metric_observations=int(metrics.drop(columns="time").count().sum()),
            parent_child_relations=len(edges),
            calls_observations=len(calls),
            directed_service_pairs=len(summary),
            connected_services=len(set(calls.serviceName_parent) | set(calls.serviceName_child)),
            isolated_services=len(
                services - (set(calls.serviceName_parent) | set(calls.serviceName_child))
            ),
            feature_support=support,
            action_labels=0,
        )
        coverage[case] = details
        replay[case] = dict(
            evidence=details,
            frames=[
                snapshot(spans, edges, metrics, best_trace, int(point))
                for point in np.linspace(
                    int(trace_spans.startTime.min()) - 1, at, 5, dtype=np.int64
                )
            ],
            dependencies=summary.to_dict("records"),
        )
    dump(output / "coverage.json", coverage)
    dump(output / "replay.json", replay)
