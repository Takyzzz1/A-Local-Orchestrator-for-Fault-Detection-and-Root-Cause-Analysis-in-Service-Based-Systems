# Trace QC preregistration amendment 5 — Prometheus cAdvisor node path

Status: preregistered before applying the telemetry configuration repair; SHA-256 is stored beside this file and in `experiments/campaign-v2/LOG.md`.

## Read-only finding

During the no-load preflight on 2026-12-12, Jaeger listed all eight Hotel application services and Loki returned `ready`, but Prometheus had zero `container_cpu_usage_seconds_total` and `container_memory_working_set_bytes` samples for `hotel-pilot`. Its only cAdvisor target was down with HTTP 403. The active scrape URL contained the literal path `/api/v1/nodes/%7Bnode_name%7D/proxy/metrics/cadvisor`; the renderer's `prometheus()` function had not interpolated the `node_name` placeholder. No pilot request or fault was run before this finding.

## Registered repair and acceptance check

- Change `render_pilot_manifest.py` so it formats the configured `node_name` into `prometheus.yml`; update the active campaign rendered manifest to use `/api/v1/nodes/logrca-hotel-campaign-control-plane/proxy/metrics/cadvisor`. Retain the existing bearer token, CA, `nodes/proxy` role, namespace relabel filter, sampling interval, retention, and resource limits.
- Apply only the Prometheus ConfigMap, reload the Prometheus process, and confirm the cAdvisor target becomes `up`, the 403 disappears, and CPU and memory series appear for the eight app services plus the backing pods. Do not send synthetic load as part of this repair.
- Record source, active-manifest, and preregistration hashes. If the target remains down or metrics are absent, stop before pilots; do not alter the scrape scope or substitute another signal without a new preregistration.
- This is a telemetry collection repair only. It does not change the registered 20 rps workload, fault parameters, windows, labels, model, evaluation, or FREEZE v1.
