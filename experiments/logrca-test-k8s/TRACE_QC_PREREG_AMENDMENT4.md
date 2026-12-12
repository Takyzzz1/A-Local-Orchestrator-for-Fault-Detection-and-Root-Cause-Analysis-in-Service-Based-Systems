# Trace QC preregistration amendment 4 — Vector to Loki log collection

Status: registered before deploying the additional log pipeline. SHA-256 is recorded in `LOG.md` before image pull/apply. This amendment adds log collection infrastructure; it does not change the registered fault workload, time windows, trace QC criteria, scoring, labels, or FREEZE v1.

## Locked log pipeline

- Vector runs as a one-node DaemonSet and reads container log files from `/var/log/pods` through the Kubernetes `kubernetes_logs` source. It receives node/pod identity through the downward API.
- Loki runs as one single-binary Deployment, stores chunks and indexes on the kind `standard` filesystem-backed PVC, and retains data for 24 hours. Loki is limited to 384 MiB with `GOMEMLIMIT=320MiB`; its embedded query cache is 32 MiB.
- Exact image versions and platform-specific `linux/amd64` digests are in `VERSIONS.lock`; manifests use digests, never floating tags.
- Memory limits: Loki 384 MiB, Vector 128 MiB. Loki filesystem PVC request: 1 GiB. Vector memory buffer: at most 20,000 events with backpressure when full; Vector's `data_dir` remains an `emptyDir`. Prometheus remains limited to 384 MiB with two-hour retention.
- Log export happens after each episode by paginating Loki `query_range` in `forward` direction for the episode's exact start/end and each service. The next page starts at the last returned timestamp plus 1 ns. `logs.csv` columns are exactly `timestamp,service,pod,message`; counts per service are recorded in `meta.json`.

## Pilot checks

- Bring up Loki, Vector and Prometheus before sending workload. Check Windows available RAM >=2 GiB and Docker VM available RAM >=1 GiB after each observability workload is enabled. Any violation blocks the pilot; report per-pod/container memory and do not continue.
- For each pilot, compare the number of `logs.csv` rows per service with `kubectl logs` for the same pod and time interval. The permitted difference is <=1%. Require every target service to have records spanning the full episode interval; report any inability to prove completeness as a QC failure.
- Existing trace QC criteria and 2–3 pilot episode policy remain unchanged. No official cases are collected until trace QC passes and user approval is obtained.

## Reason for amendment

The earlier amendment used `kubectl logs` only. User direction now requires Vector DaemonSet -> Loki single-binary and per-episode `query_range` export. This is a collection-pipeline change made before pilot workload; prior pilot results remain unchanged.

## Pre-pilot implementation correction

The first Vector pod validation rejected an unnecessary VRL fallback for `service`; the required pod label is guaranteed by the source label selector, so the fallback was removed. Vector also reported that the Kubernetes log source does not support sink acknowledgements; the unsupported acknowledgement setting was removed. These are configuration compatibility fixes only. No pilot load or case ran before the correction; refresh and record the amendment/manifest hashes before re-applying.

## Pre-pilot event timestamp correction

Loki queries confirmed Vector JSON contains `service`, `pod`, and `message`; attempts to serialize the Vector timestamp metadata into the JSON yielded `null` under this source/schema. The exporter therefore takes the canonical event timestamp from Loki's query result tuple (nanoseconds) and takes only `service`, `pod`, and `message` from the Vector JSON. It restricts export and comparison to pods present for the episode, so stale streams from a prior pod are not compared with the current pod's `kubectl logs`. `logs.csv` still contains exactly `timestamp,service,pod,message`. This preserves the registered CSV schema and page protocol; it does not change workload, windows, labels, or scoring. Validate the exporter and recheck RAM before pilot.
