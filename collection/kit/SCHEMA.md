# Collection kit schema v1

Every system file is YAML with exactly these required keys:
- `name`, `namespace`
- `deploy`: `kind` (`manifest|helm|command`), `path` or `command`
- `ready_check`: list of explicit kubectl arguments; no shell string evaluation
- `services`: list of `{name, pod_selector, container, injectable_faults}`
- `load`: `{tool, endpoint, rps, duration_seconds}`
- `metrics`: seven keys `traffic, errors, latency, cpu, memory, disk, network`; each is a PromQL string or YAML null. Missing channel is emitted as zero values with mask 0, never synthesized.
- optional `traces`: `{kind, endpoint, service_field}`
- optional `logs`: `{kind, endpoint}` (evidence only; model does not consume logs)

`cases.csv` columns: `case_id,service,fault,order`. Before collection, freeze sorted rows and record SHA-256. Names and identifiers must not disclose sealed target labels.
