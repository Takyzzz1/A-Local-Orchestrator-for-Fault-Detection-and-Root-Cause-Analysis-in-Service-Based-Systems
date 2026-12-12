# Pilot protocol amendment — three fault modes

Status: preregistered before any new pilot workload. This amendment supersedes the old two-case CPU-only pilot plan for the next three technical pilots only. The older pilot artifacts and results remain unchanged. Pilot data are not part of the official test set and are not scored by FREEZE v1.

## Fixed pilot episodes

| Order | Fault | Target | Injection | Effect check |
|---|---|---|---|---|
| 1 | CPU | `search` | One bounded busy-loop worker inside the target container, stopped after 210 s | Target CPU rate must rise to at least 0.8 core and at least 3× its baseline median for a continuous 30 s interval. |
| 2 | DELAY | `geo` | `tc netem delay 200ms 20ms` on the target pod network namespace egress | Target span-duration p50 must rise by at least 100 ms over its baseline p50; qdisc must report the configured delay. |
| 3 | LOSS | `reservation` | `tc netem loss 20%` on the target pod network namespace egress | qdisc must report the configured loss and at least one dropped packet during the fault window; report application/span errors without requiring them as a success condition. |

Each episode uses 20 requests/s mixed traffic, seed 1305, exactly 210 s of normal baseline, 210 s of fault, then adaptive recovery. Record `inject_time.txt` at the first verified effective-fault observation, not when the command is merely issued. Remove the qdisc immediately at the end of the fault interval. CPU injection is terminated by a hard timeout and explicitly checked as exited.

Recovery lasts at least 60 s and at most 240 s. End early only after, for every application service, CPU and memory robust-z are below 2 and the target span-duration p50 is within 2 baseline MADs for 30 continuous seconds. For a zero baseline MAD, use an absolute tolerance of max(0.05 CPU core, 10% of baseline CPU) for CPU, max(16 MiB, 10% of baseline memory) for memory, and the baseline span-duration p95 for duration; report each use of a fallback. If recovery has not met the condition at 240 s, mark the pilot as failed recovery, stop further episodes, and report. Do not restart or reset the cluster during an episode.

## Common QC and stop rules

- Before each episode, require Windows available RAM >=3 GiB, Docker VM available RAM >=1 GiB, C: free space >=15 GiB, all target deployments Ready, Jaeger `/api/services` listing all eight application services, Prometheus targets healthy, Loki `/ready`, and Vector DaemonSet Ready.
- Continuously monitor the same resource gates. Stop the fault and workload immediately if a gate is crossed or a foreign training/CPU-heavy process appears.
- Export one case directory with `metrics.csv`, `traces.csv`, `logs.csv`, `inject_time.txt`, and `meta.json`; record request counts/statuses and raw injection/effect/removal timestamps. Do not overwrite prior pilot artifacts.
- QC: metrics must cover baseline, fault, and recovery; traces must include every application service in every 30 s bin with at least one request represented; logs must span the episode and differ from `kubectl logs` by <=1% per service. The fault effect must pass its row-specific check. Report measurements and reset cleanliness after each case.
- Any QC failure stops the sequence; do not substitute documented edges, change fault parameters, or retry with a changed method based on observed outcomes. Any technical correction requires a separately hashed amendment before another pilot.
- No model inference, scoring, training, holdout access, or label decoding during the pilots or official collection.
- Runner implementation: `run_hotel_pilot_v2.py`, SHA-256 `65c93d90ec4f0d16389785033f45fff7256c351cced59c7aaa5f5f6f012e4b72` (syntax-compiled before registration). Do not edit this runner after the first episode begins.

## Official Hotel campaign remains separate

After all three pilots pass, preregister a separate official campaign amendment before collecting official cases. It will use the already approved five target groups and seed-1305 selection (`frontend`, `recommendation`, `rate`, `mongodb-recommendation`, `memcached-rate`), 5 fault modes x 5 targets x 2 repeats, run-order shuffle seed 1306, and deterministic same-group fallback order. Pilot episodes are excluded. The official amendment must specify and hash the exact injection implementation, fault magnitudes, traffic, windows, validity/QC, sealing procedure, output schema, resource gates, and case order before the first official case.

