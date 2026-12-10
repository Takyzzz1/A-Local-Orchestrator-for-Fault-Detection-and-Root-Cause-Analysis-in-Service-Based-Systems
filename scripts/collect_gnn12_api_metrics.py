"""Measure API read latency against the exact sandbox resource."""
from __future__ import annotations

import json
import time

from collect_gnn1_deployment_sandbox import kube


def resource_timings(namespace, resource, name, uid, volume_name=None, *, count=3):
    scope = ("-n", namespace) if namespace else ()
    measurements = []
    for _ in range(count):
        observed = time.time()
        watch = time.perf_counter()
        payload = kube(*scope, "get", resource, name, "-o", "json")
        elapsed = time.perf_counter() - watch
        available = time.time()
        item = json.loads(payload)
        if item["metadata"]["uid"] != uid:
            raise ValueError("Resource identity changed during API measurement")
        if volume_name is not None and not any(
            volume["name"] == volume_name for volume in item["spec"]["volumes"]
        ):
            raise ValueError("Requested source volume no longer exists")
        measurements.append({
            "observed_at": observed, "available_at": available,
            "feature_values": {"kubectl_read_seconds": elapsed},
        })
    return measurements

def append_timings(outcome, targets, enabled):
    if not enabled:
        return outcome
    measurements = {
        entity: resource_timings(*arguments)
        for entity, arguments in targets.items()
    }
    cutoff = time.time()
    while cutoff <= max(samples[-1]["available_at"] for samples in measurements.values()):
        cutoff = time.time()
    return {**outcome, "prediction_time": cutoff, "api_metrics_by_entity": measurements}
