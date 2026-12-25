# N1?N6 collection method

This method describes the Compose pilot kit and its evidence boundaries. One pilot ran 12 preregistered slots. Its results are descriptive; the pilot is not a general accuracy estimate.

## Collection sequence

1. Freeze the protocol, source files, configuration, and image pins before official slots.
2. Start the Compose system, health checks, Prometheus/cAdvisor metrics, Jaeger traces, and fixed background load.
3. For each slot, use its preregistered target and fault type. Use a randomized planned onset within the registered interval and retain a 600-second continuous capture.
4. Measure the registered target dose/effect gate. An invalid slot consumes its position; do not lower thresholds or replace it based on observed outcomes.
5. Save the continuous metric and span data, case manifest, injection audit, and archive. Append the manifest to the SHA-256 chain.
6. Export every archive, compare local and remote hashes, and verify the local chain before the next slot.
7. Generate all label-blind predictions and freeze their hashes before the one permitted local label decryption.

## Controls

- **N1 ? sealed labels:** the collection process receives an age public recipient only. The scorer verifies ciphertext SHA-256 before a single local decryption. The private identity stays outside the public repository.
- **N2 ? measurable effects:** CPU, memory, disk, delay, and loss use preregistered dose/effect gates. Failed gates are reported invalid.
- **N3 ? randomized onset:** onset is stored in the encrypted label. An online detector must process frames without access to onset. The pilot scorer did not implement this replay, so no detection rate, latency, or false-alarm result is available.
- **N4 ? sham control:** sham slots follow the same load and telemetry path without fault injection; the gate requires telemetry and no registered threshold crossing.
- **N5 ? trace impact:** compare per-service baseline and post-onset trace error rates and p95 latency using the preregistered windows. The public pilot report identifies its additional raw-trace recomputation as post-hoc and records the missing paired metric-label comparison.
- **N6 ? integrity:** SHA-256 each case manifest and archive, link manifests in order, verify after each export, and reject a byte-modified archive. The public repository contains hashes, not archives.

## Pilot outcome and limits

The pilot had 8 valid, 3 invalid, and 1 fail-stop slot. N1 was marked FAIL because the fail-stop slot did not produce a sealed label. N2 and N3 were PARTIAL; N4 and N6 were PASS; N5 was PARTIAL. See `../pilot-n1n6/PILOT_REPORT_N1_N6.md` for the per-slot descriptive record and `../pilot-n1n6/ARCHIVE_SHA256.txt` for public integrity hashes.

The v1.2.0 changes add fail-early age checking, target-namespace qdisc verification, injection diagnostics, and an N3 replay interface. These changes have not been verified on a real campaign.
