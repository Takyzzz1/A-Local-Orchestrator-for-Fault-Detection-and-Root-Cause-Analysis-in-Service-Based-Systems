# Collection kit

This Compose-based research kit was used for one descriptive N1?N6 pilot. The published pilot contained 12 slots: 8 effect-gate valid, 3 invalid, and 1 fail-stop. It is not a production collector or a general accuracy evaluation.

## Components

- System and fault definitions under `systems/` and `faults.yaml`.
- Compose adapter, telemetry export, and measurable effect gates.
- Age-sealed labels and one-way hash-chained case archives.
- Detached runner and archive verification tools.
- Unit tests under `tests/`.

## Local setup

A Linux host with Docker Compose, `git`, and shell tools is required. `bootstrap_vast.sh` checks or installs `age` before it clones or starts the stack. The Pumba stress helper builds stress-ng 0.22.02 from its hash-locked source archive; the large compiled binary is not stored in this repository.

Run kit tests from the repository root:

```powershell
$env:PYTHONPATH = "."
python -m pytest collection/kit/tests -q -p no:cacheprovider
```

## Known limits

- The pilot exposed a missing-`age` startup check and a DELAY case whose effect on its target could not be verified from retained logs.
- Netem is now checked in the target network namespace and its diagnostic output is archived, but this fix has not been verified on a real campaign.
- Unknown-onset replay remains an unimplemented interface; no N3 detection result is reported.
- Public release files contain protocol and aggregate summaries only, not telemetry, archives, or labels.
