# Trace QC preregistration amendment 3 — RAM accounting

Status: SHA-256 recorded before any application under this amendment. This changes only the operational stop gate; it does not alter sampling, workloads, windows, QC acceptance criteria, models, labels, or FREEZE v1.

Stop before creating a pod or workload, and stop scale-up immediately, if either condition holds:

- Windows available physical RAM is **below 2 GiB**, or
- Docker VM available RAM is **below 1 GiB**.

Measure Windows RAM with `Get-CimInstance Win32_OperatingSystem` (`FreePhysicalMemory`). Measure Docker VM RAM with `docker run --rm alpine free -m` when that image is present, or use Docker VM/container statistics where applicable. Record both measurements before cluster start and after each deployment scale/rollout. Do not infer Docker VM free RAM from the Windows `vmmem` working set.

Reason: the previous G0 attempt crossed the old Windows-only 3 GiB threshold during scale-up while memory was concentrated in `vmmem`; a VM-specific measurement provides a second view of the resource actually used by kind. This is a safety-gate amendment made after the earlier resource incident; report results under this amendment and retain the earlier measurements as history.
