# Architecture

LogRCA processes a supplied incident snapshot locally. It does not execute remediation actions.

```mermaid
flowchart LR
  I[Incident snapshot] --> T0[T0: validate and normalize]
  T0 --> T1[T1: fault detection]
  T1 --> T2[T2: root-cause ranking]
  T2 --> TP[TP: impact estimation]
  TP --> T4[T4: evidence explanation and checks]
  T4 --> T3[T3: Workbench response]
```

The response state is `ok` when required inputs are available, `degraded` when some evidence is missing, `missing_telemetry` when required telemetry is absent, and `abstain` when the system cannot support a reliable ranking. Recommendations are advisory and require human review.

See the input examples in `demo/` and the implementation under `src/logrca/`.
