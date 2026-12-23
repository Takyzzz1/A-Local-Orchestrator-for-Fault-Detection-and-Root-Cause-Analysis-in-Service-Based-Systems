# Generic collection workflow - prototype status

N1-N6 describe a designed workflow with components installed as a prototype in `collection/kit/`. They have not been used to collect official data. The prototype contains schemas, Hotel Reservation and Online Boutique configurations, a shared fault registry, method documentation, an exporter contract, and a resumable campaign skeleton. Six contract tests cover those prototype interfaces; they are not evidence of a completed campaign.

**Important implementation limitation:** the current `export_snapshot.py` does not implement a raw telemetry → FREEZE v1 feature-vector transformation. It requires precomputed `fault/root/old_root/max_z` vectors and rejects a raw-only input. `run_campaign.py` intentionally refuses live collection without a registered system adapter. Therefore the kit is not yet a complete generic collection/export/runner implementation and cannot yet demonstrate the end-to-end path or be used for the registered partial Hotel campaign. No fake success is claimed.

Docker Desktop is now reachable: Docker Engine 28.5.2, Linux, 6,214,668,288 bytes memory assigned. The registered local preflight requires at least 16 GiB RAM assigned for Docker; this fails. Kind v0.33.0 was downloaded to `C:\work\tools\kind.exe`; official sidecar SHA-256 and local file hash both `4B22ADAA135368C5A465D56BBD8E520CBEA87272A06CA00B6078E7B81515C9FC`. No cluster or workload was started. Vast credit last observed about $1.5527; required estimate ×1.3 + $0.40 is not met/validated for six valid cases, so no VM.

**Partial Hotel amendment/collection not started:** the prototype exporter and runner are incomplete, local memory is below its gate, and the Vast balance is $0. Existing v4.3 protocol remains unchanged; no labels opened, no data collected, no scoring.

Next: implement and test true raw telemetry feature exporter against the known Hotel v4.1 data contract, implement injected runner adapter with persistent tmux/state/resume and archive-sync verification, validate config/quality gates; only then preregister partial campaign and re-evaluate budget/preflight. No A2/A10 was run.
