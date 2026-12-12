# Trace pipeline quality gate — preregistration amendment

Status: registered for the next safe technical pilot; no new pilot or official collection has run. This amendment supplements, and does not overwrite, the existing pilot protocol.

## Scope and order

Apply the Hotel Reservation troubleshooting sequence exactly in order: (1) set `JAEGER_SAMPLE_RATIO=1` on each Hotel app Deployment and roll out; (2) verify each client exporter target and the same-namespace `jaeger` Service's UDP 6831 port; (3) retain the digest-pinned Jaeger 1.x image or configure a Collector only if the selected Jaeger version requires it; (4) inspect application and Jaeger logs for send/receive errors; (5) wait 10–15 seconds after the capture window, call `/api/services`, then export `/api/traces` with service, start/end Unix timestamps in microseconds and `limit=10000`, recording the configured maximum trace count. Do not proceed to the next step if an earlier step fails or if available RAM or free C: disk is below 3 GiB.

Once the Hotel setup is corrected, run 2–3 new technical pilot episodes only. These are not official evaluation data. No labels are decoded, no model is trained or scored, and no official collection starts without separate user approval.

## Acceptance criteria (all required)

1. During the normal window, each minute contains at least one span from every target application service.
2. Cross-service parent-child span pairs cover at least 80% of the edges in that system's documented edge inventory. Count only parent-child relationships observed in exported traces; documented edges themselves do not count as observed.
3. Exported `traces.csv` has exactly the required semantic fields: `traceID`, `spanID`, `parentSpanID`, `serviceName`, `operationName`, `startTime`, `duration`. Record types, timestamp unit, duration unit, null-parent handling and row count. Confirm trace/span IDs are non-empty.
4. Preserve raw API responses and a machine-readable export manifest with requested time bounds, sample ratio, collector/Jaeger image digests, max-traces setting, and export time.

If any criterion fails after the ordered troubleshooting sequence, stop and report the failure. Do not substitute documented edges for observed spans, and do not begin Robot Shop or TeaStore pilots until the Hotel trace path is accepted and the user approves their pilot plan.

## Current blocker

On 2026-12-11, restarting the existing Hotel cluster reduced available RAM to 2.95 GiB. It was stopped at that point; the last post-stop reading was 3.07 GiB, too little safety margin to restart. The application sampling configuration, live logs and required bounded trace export remain unverified. The next action is a resource precheck, not a cluster restart.
