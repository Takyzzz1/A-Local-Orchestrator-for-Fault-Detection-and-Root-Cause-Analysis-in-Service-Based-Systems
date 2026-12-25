[![CI](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml/badge.svg)](https://github.com/Takyzzz1/A-Local-Orchestrator-for-Fault-Detection-and-Root-Cause-Analysis-in-Service-Based-Systems/actions/workflows/ci.yml)

# Collection tools

The Compose collection kit was piloted once across 12 slots. The run produced 8 gate-valid slots, 3 gate-invalid slots, and 1 fail-stop. It is a descriptive pilot, not an official benchmark or a general-purpose validated collector. See the [method](protocol/METHOD.md), [preregistration](protocol/PREREG_pilot_n1n6.md), and [pilot report](pilot-n1n6/PILOT_REPORT_N1_N6.md).

Before another campaign, address and validate these findings:

1. Bootstrap must install and check `age` before collection starts; the pilot's first slot stopped before label creation when `age` was missing.
2. DELAY/LOSS injection must be verified with `tc qdisc show` in the target container network namespace. Save the target container ID and sidecar stdout/stderr with the case archive. The pilot could not establish why the DELAY command had no target effect.
3. Implement and preregister unknown-onset frame replay before reporting N3 detection rate, latency, or false alarms. The current file is only an interface placeholder.

The v1.2.0 kit contains fixes and interfaces for these findings. They have **not been verified on a real campaign**. Pilot telemetry, archives, and labels are not distributed; the public hash inventory contains integrity hashes only.
