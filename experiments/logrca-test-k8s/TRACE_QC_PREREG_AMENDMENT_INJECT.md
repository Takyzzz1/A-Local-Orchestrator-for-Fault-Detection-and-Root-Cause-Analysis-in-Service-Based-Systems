# TRACE QC injection amendment — calibration stopped

Status: **BLOCKED — not authorization to run a Hotel pilot or campaign.** This record incorporates the requested injection definitions and reports the incomplete calibration. SHA-256 is stored beside this file. No model, label, FREEZE v1, or original data was accessed.

## Prior invalid pilot

The CPU-search pilot on 2026-12-12 is invalid. At the registered effect check, CPU use rose only 0.2662 core against the required 0.8 core (baseline 0.04726 core). The old runner also left its remote bounded loop after local kubectl stopped. The exact remaining processes were terminated and checked. That pilot is excluded from results and is not used to change thresholds.

## Resource and image inventory

The 17 application, datastore, and cache Deployments recorded in INJECTION_RESOURCE_INVENTORY.csv each request 100m CPU and limit CPU to 1 core; none has a memory request or memory limit. The kind node has 12 CPUs and 6,069,012 Ki memory capacity (about 5.79 GiB). The search image contains sh and tar and does not contain stress-ng. The full inventory SHA-256 is a89a19da703e5805342f30d955a3a960fba382e057ea642b05467f6260a98fe9.

The stress binary is static stress-ng 0.22.02, source SHA-256 860004ce7484311b3296fc52796fbbc34dfb7f644a769bbd4e03935b7a1b0ccb, binary SHA-256 3323dec98d22bbf94814e484c23ea1755bad0454d9edcf6ded1d21bc90662460. The pinned source/build record is in VERSIONS.lock (SHA-256 573ca808f0bff600787dffa51eae6bd84aadc318f493aadb73cc498d4d78359f). It is copied into a target container using kubectl cp; the checked target has tar.

## Fixed injection and effect definitions

- No memory limits are added or changed.
- CPU: stress-ng CPU worker count N is ceil(target CPU limit), or 1 when there is no CPU limit. Command: stress-ng --cpu N --cpu-load 100 --timeout (hold + 10 seconds). For the current 1-core limit, N=1. Effect threshold: CPU rate increase >= 0.5 × min(limit, 1 core); without a limit, >=0.5 core.
- MEM: immediately before injection, measure Docker VM available RAM. If it is below 1 GiB, postpone the case and wait; do not reduce B below 128 MiB. Otherwise B=min(512 MiB, 25% of available VM RAM), recorded in meta.json. Command: stress-ng --vm 1 --vm-bytes B --vm-keep --timeout (hold + 10 seconds). Effect threshold: target container working set increase >=50% of B.
- DISK: stress-ng --hdd 1 --hdd-bytes 256M --timeout (hold + 10 seconds). Effect threshold: container write rate >=5× baseline and >=10 MB/s.
- DELAY and LOSS: apply tc netem in the target pod network namespace; always remove it in finally and verify the qdisc has no netem. Effect thresholds remain RTT p50 >= baseline + 80% of injected delay, and observed packet/gRPC loss >=50% of configured loss.
- For all five effect checks, compare the median baseline from the 60 seconds before injection with two 15-second measurement windows, +30..+45 and +45..+60 seconds. CPU and disk rates use cAdvisor counter differences; memory uses container working set. A failed effect gate invalidates that case; thresholds are not changed.
- Record every process PID created by the runner. In finally, terminate the recorded PIDs, verify no stress-ng process remains, verify qdisc cleanup, and write cleanup status to meta.json. Any cleanup failure stops campaign activity.

## Separate-pod calibration outcome

Calibration plan SHA-256: 04e1da0f4b79f110257b58e67e7c001e41809d80c33413fc395130f99b51a544. Input hashes were recorded in injection-calibration/CALIBRATION_INPUTS.sha256 before execution. Two runner preflights stopped before any stressor because of unsupported free -b and Windows absolute-path parsing by kubectl cp; both were corrected and the inputs rehashed.

The subsequent separate-pod CPU calibration launched stress-ng 0.22.02 with one CPU worker and a 70-second timeout. The stress-ng log reports successful completion after 64.18 seconds, but runner cleanup then found PID 85 still listed as a zombie adopted by PID 1. The cAdvisor samples were not persisted, so the CPU effect threshold was not verified. The calibration namespace was deleted to clear that process state; its pods are gone. Hotel deployments were not modified.

**Stop gate:** cleanup did not satisfy the registered “no process remains” check. MEM, DISK, DELAY, and LOSS calibrations were not run. No three-case Hotel pilot was rerun, and no official Hotel collection began. A corrected runner and a new preregistration/hash are required before any additional calibration or pilot.

## Calibration runner inputs at stop

See injection-calibration/CALIBRATION_INPUTS.sha256 for SHA-256 values of calibration.yaml, calibrate_injections.py, stress-ng binary, and VERSIONS.lock. Calibration preregistration SHA-256: 04e1da0f4b79f110257b58e67e7c001e41809d80c33413fc395130f99b51a544.
