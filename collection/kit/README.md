# Collection kit ? prototype

This directory contains a prototype contract and runner skeleton for a system-configurable collection workflow. It is not a completed general-purpose collection system and has not been used to collect official data.

The prototype documents the proposed N1?N6 workflow: preregistration and sealed labels, measurable effect gates, continuous capture with randomized onset, sham controls, trace-derived impact labels, and chained archive hashes. These are design goals and prototype interfaces, not claims that a campaign has been run.

The current exporter expects precomputed FREEZE v1 feature vectors; raw telemetry conversion is not implemented. The campaign runner requires a system-specific adapter and refuses live execution without one. No official Hotel or second-system data were collected with this kit.

Run the prototype contract tests from the repository root:

```powershell
$env:PYTHONPATH = "."
python -m pytest collection/kit/tests -q
```
