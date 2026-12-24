"""Narrow adapter for service-node and cutoff-proven RCAEval metric metadata."""

from hashlib import sha256


def service_metrics(family, services, observations, cutoff, salt):
    # A benchmark service identifier does not establish a Kubernetes kind.
    aliases = {name: "b-" + sha256(salt + name.encode()).hexdigest()[:20] for name in services}
    items = [{"metadata": {"uid": uid}} for uid in aliases.values()]
    allowed = {"cpu_usage", "memory_bytes", "error_rate", "latency_ms", "readiness"}
    rows = [
        {
            "uid": aliases[row["service"]],
            "metric": row["metric"],
            "value": row["value"],
            "observed_at": row["observed_at"],
            "available_at": row["available_at"],
        }
        for row in observations
        if row["service"] in aliases and row["metric"] in allowed
    ]
    # The caller supplies a cutoff strictly after the maximum available timestamp.
    from logrca.e2e import instant

    boundary = instant(cutoff, "benchmark cutoff")
    rows = [r for r in rows if instant(r["available_at"], "benchmark availability") < boundary]
    result = {
        "source_id": "rcaeval",
        "schema_version": "logrca-e2e-v1",
        "cluster_snapshot": items,
        "cutoff_time": cutoff,
    }
    result["metrics"] = {"available": bool(rows), "items": rows}
    if rows:
        result["metrics"]["available_at"] = max(
            (r["available_at"] for r in rows), key=lambda x: instant(x, "availability")
        )
    return result
