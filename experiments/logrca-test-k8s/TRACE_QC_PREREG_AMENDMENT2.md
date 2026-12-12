# Trace QC preregistration amendment 2 — low-memory rebuild

Status: recorded before applying the rebuilt Hotel cluster. This amendment preserves the existing time windows, workloads, QC thresholds, labels, and FREEZE v1.

- Source inspected at DeathStarBench commit `6ecb09706140f8730b5385c08f1386c654c3c526`. Its Hotel README and `tracing/tracer.go` say the Jaeger sampling default is 0.01; the source Kubernetes YAML omitted the variable. The campaign-rendered manifest sets `JAEGER_SAMPLE_RATIO=1` on each application Deployment before apply.
- The source `config.json` sets `jaegerAddress` to `jaeger:6831`; the same-namespace Jaeger Service declares UDP 6831. Keep the digest-pinned Jaeger `1.65.0` image.
- For low-memory operation, Jaeger is capped with `--memory.max-traces=20000`; Mongo uses `--wiredTigerCacheSizeGB 0.25`; Memcached uses `-m 64`; Prometheus retention is two hours with the previously registered 384 MiB memory limit. No new log collector is added; application logs are collected with `kubectl logs`.
- Rebuild as a separate kind cluster `logrca-hotel-campaign` to preserve the stopped `logrca-hotel-pilot` container and its volume. Keep one cluster active at a time. Apply resources with all Deployments at zero replicas, then scale one Deployment at a time and check RAM after each rollout.
- Use the already registered one-node Kubernetes `v1.32.2` and locally verified image digests from `PILOT_IMAGES.csv`. The new cluster and all campaign data remain separate from RCAEval and FREEZE v1.
- Continue only while Windows available RAM is at least 3 GiB and C: has at least 15 GiB free. If either threshold is crossed, stop workload and preserve the current state.

This is an operational trace-configuration amendment. It does not add a scoring method or change any evaluation definition. Pilot data remain excluded from DEV and TEST.
