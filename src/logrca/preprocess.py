"""Versioned feature preparation shared by training and inference."""

from collections import Counter, defaultdict
import json
from math import isfinite
from functools import lru_cache
from pathlib import Path
from statistics import fmean, pstdev
from jsonschema import Draft202012Validator, FormatChecker

from logrca.e2e import instant, prepare_graph

VERSION = "logrca-preprocess-v1"
# Values, identifiers and arbitrary map keys (e.g. labels/env/config data) never
# enter this projection. The vocabulary is public schema structure only.
KEYS = (
    "replicas",
    "template",
    "containers",
    "volumes",
    "resources",
    "ports",
    "selector",
    "strategy",
    "rules",
    "backend",
    "scaleTargetRef",
    "volumeClaimTemplates",
)
BRANCHES = {"template", "spec", "containers", "resources", "volumes", "rules", "backend"}


def structure(value, counts, depth=0):
    if depth >= 12:
        return
    if isinstance(value, list):
        for child in value:
            structure(child, counts, depth + 1)
    elif isinstance(value, dict):
        for key, child in value.items():
            if key in KEYS:
                counts[key] += 1
            if key in BRANCHES:
                structure(child, counts, depth + 1)


def metric_features(document, graph):
    if not graph["available"]["metrics"]:
        return {}
    block = document["metrics"]
    cutoff = instant(document["cutoff_time"], "cutoff_time")
    ids = {n["uid"] for n in graph["nodes"]}
    series = defaultdict(list)
    for row in block.get("items", []):
        if row.get("uid") not in ids:
            continue
        available = instant(row.get("available_at", block["available_at"]), "metric availability")
        t = instant(
            row.get("observed_at", row.get("available_at", block["available_at"])),
            "metric observation",
        )
        name, value = row.get("metric"), row.get("value")
        if (
            available < cutoff
            and name in {"cpu_usage", "memory_bytes", "error_rate", "latency_ms", "readiness"}
            and type(value) in (int, float)
            and isfinite(value)
        ):
            series[row["uid"], name].append((t, value))
    result = defaultdict(dict)
    for (uid, name), observations in sorted(series.items()):
        samples = sorted(observations)
        y = [value for _, value in samples]
        prior = y[:-1]
        sigma = pstdev(prior) if len(prior) > 1 else 0.0
        result[uid][name] = {
            "window_values": y,
            "last_delta": y[-1] - y[-2] if len(y) > 1 else None,
            "baseline_z": (y[-1] - fmean(prior)) / sigma if sigma else None,
        }
    return dict(result)


@lru_cache(maxsize=1)
def validator():
    model = Path(__file__).resolve().parents[2] / "docs/e2e/INPUT_SCHEMA.json"
    return Draft202012Validator(json.loads(model.read_bytes()), format_checker=FormatChecker())


def prepare(document):
    error = next(validator().iter_errors(document), None)
    if error is not None:
        field = "/".join(map(str, error.absolute_path)) or "input"
        raise ValueError(f"{field}: schema check failed ({error.validator})")
    graph = prepare_graph(document)
    src = document["cluster_snapshot"]
    src = src["items"] if isinstance(src, dict) else src
    by_uid = {r["metadata"]["uid"]: r for r in src}
    incoming = Counter(e["target"] for e in graph["edges"])
    outgoing = Counter(e["source"] for e in graph["edges"])
    types, rank, spread = {}, {}, {}
    # Observation onset supervision is intentionally absent from serving features.
    for n in graph["nodes"]:
        uid = n["uid"]
        counts = Counter()
        structure(by_uid[uid].get("spec"), counts)
        degree = {"in_degree": incoming[uid], "out_degree": outgoing[uid]}
        types[uid] = {"spec_key_counts": [counts[k] for k in KEYS], **degree}
        rank[uid] = {**degree}
        spread[uid] = {**degree}
    metrics = metric_features(document, graph)
    for uid in rank:
        rank[uid]["raw_deviation"] = {k: v["baseline_z"] for k, v in metrics.get(uid, {}).items()}
    return {
        "version": VERSION,
        "graph": graph,
        "gnn0": types,
        "gnn1": metrics,
        "gnn2": rank,
        "propagation": spread,
        "gnn3": spread,
        "modality_mask": graph["available"],
    }


def for_training(document):
    return prepare(document)
