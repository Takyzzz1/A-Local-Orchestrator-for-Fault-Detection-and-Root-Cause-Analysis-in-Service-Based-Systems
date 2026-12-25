# N1–N6 pilot report

## Scope, integrity, and scoring boundary

This is a process pilot on one Vast instance with a **dedicated 20/20 effective-vCPU allocation**, 31,962 MB RAM, and 40 GB disk. It used the preregistered order of 8 primary slots plus 4 reserve slots, with 600-second capture windows. No slot was rerun. Results are descriptive and do not support a general accuracy claim.

All 12 archives were downloaded before destroy. Local `verify_chain.py` returned `ok: true`, `count: 12`, final manifest SHA-256 `d0dcc12bc1150a8483886a2089aeb1cec8b0fba6a890f570a0e8a4ef09b4b4ec`; each local ZIP SHA-256 matched direct `sha256sum` output from the instance. The instance was then destroyed.

The one-pass score output SHA-256 is `681e503bff4b3543081eb16b5a4376280e56f1d830a2777576c3b0c7004150b2`. Its prediction manifest SHA-256 is `141990f9da62994d10a97d0995b0c58239b2c093434e782879f81af3421376c9`; FREEZE v1 SHA-256 is `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`. The scorer made 12 predictions and decrypted 11 labels once; `pilot-05` had no label. No later step opened or decrypted labels.

## N1–N6 by slot

Onset is shown as seconds after the first metric row, as recorded by the existing score output. `N3` refers to the requested unknown-onset online replay, which the scorer did not perform. N5’s supplemental trace recomputation below is explicitly post-hoc.

| Slot | Onset (s) | N1 | N2 | N3 | N4 | N5 | N6 |
|---|---:|---|---|---|---|---|---|
| pilot-05 | unavailable | FAIL — fail-stop before label encryption | FAIL — no completed gate record | PARTIAL — no encrypted onset; online replay absent | N/A | N/A — no score/label | PASS — fail-stop archive chained |
| reserve-04 | 238.314 | PASS | PASS — CPU +0.981 cores | PARTIAL — offset recorded; no online replay | N/A | PARTIAL — trace set `{geo}` | PASS |
| pilot-07 | 343.134 | PASS | PASS — sham gate | PARTIAL — offset recorded; no online replay | PASS — no P1 alert; trace set `{}` | PARTIAL — trace set `{}` | PASS |
| pilot-08 | 216.803 | PASS | PASS — sham gate | PARTIAL — offset recorded; no online replay | PASS — no P1 alert; trace set `{}` | PARTIAL — trace set `{}` | PASS |
| pilot-02 | 274.465 | PASS | PASS — LOSS gate; target p95 delta +200.757 ms | PARTIAL — offset recorded; no online replay | N/A | PARTIAL — trace set `{}` | PASS |
| reserve-03 | 275.164 | PASS | PASS — LOSS gate; target p95 delta +200.234 ms | PARTIAL — offset recorded; no online replay | N/A | PARTIAL — trace set `{}` | PASS |
| reserve-02 | 300.412 | PASS | FAIL — DELAY gate; target p95 delta −0.005 ms | PARTIAL — offset recorded; no online replay | N/A | PARTIAL — label/output set `{frontend, search}`; see investigation | PASS |
| pilot-06 | 357.398 | PASS | FAIL — memory +268,310,528 B, below 268,435,456 B | PARTIAL — offset recorded; no online replay | N/A | PARTIAL — trace set `{}` | PASS |
| pilot-03 | 336.181 | PASS | PASS — CPU +0.930 cores | PARTIAL — offset recorded; no online replay | N/A | PARTIAL — trace set `{}` | PASS |
| pilot-04 | 282.552 | PASS | PASS — memory +270,675,968 B | PARTIAL — offset recorded; no online replay | N/A | PARTIAL — trace set `{}` | PASS |
| pilot-01 | 335.502 | PASS | PASS — CPU gate | PARTIAL — offset recorded; no online replay | N/A | PARTIAL — trace set `{}` | PASS |
| reserve-01 | 205.847 | PASS | FAIL — memory +183,285,760 B, below threshold | PARTIAL — offset recorded; no online replay | N/A | PARTIAL — trace set `{}` | PASS |

`pilot-05` raised `FileNotFoundError` while producing its label; post-run inspection found no `age` executable on the VM. The exception did not name the missing executable, so that remains the most likely cause rather than a proven one. The other 11 labels were encrypted, hash-checked, and decrypted once by the local scorer. Their onset offsets were distinct and within the preregistered 180–360 second interval.

## N3 unknown-onset detection deviation

The scorer did **not** replay a stream frame by frame, did not score T1 at each frame, and did not produce first-alert times or pre-onset false-alarm counts. It constructed each FREEZE v1 snapshot using `tc = first metrics timestamp + preregistered planned onset offset`; this is not an online detector operating without onset information. Therefore detection rate in `[onset, onset+60 s]`, detection latency, and false alarms before onset are **not available**. This is a deviation from the requested unknown-onset evaluation; no values are inferred from P1 rankings.

## N5 trace evidence (post-hoc recomputation)

The committed preregistration defines a trace-affected service as one whose error-rate increase is at least 5 percentage points or whose post-onset p95 is at least 1.5× baseline p95. The one-pass score output’s `trace_affected_services` field came from the one-time label read. To audit that field without opening labels again, the existing continuous trace CSVs were recomputed using onset offsets already present in the score output, the preregistered windows (baseline `[onset−180,onset−60)`, post `[onset,onset+120]`), and the adapter’s percentile rule. This is a **post-hoc** calculation, not a newly registered score.

The evidence does **not** support “empty for every valid case”: `reserve-04` has `{geo}` in both the one-pass output and the recomputation, with 0.000 pp span-error change but p95 0.052→0.084 ms (1.615×), crossing the registered 1.5× rule. The other seven gate-valid cases have empty sets. Error-rate deltas are 0.000 pp in all eight cases, below the 5 pp threshold.

| Valid slot | Target | Trace set (score output / recomputed) | Span error delta (pp) | Target p95 baseline→post (ms) | Ratio vs 1.5× |
|---|---|---|---:|---:|---|
| reserve-04 | geo | `{geo}` / `{geo}` | 0.000 | 0.052→0.084 | 1.615× — crosses |
| pilot-07 | rate | `{}` / `{}` | 0.000 | 5.082→5.075 | 0.999× |
| pilot-08 | reservation | `{}` / `{}` | 0.000 | 3.107→3.042 | 0.979× |
| pilot-02 | reservation | `{}` / `{}` | 0.000 | 3.159→3.588 | 1.136× |
| reserve-03 | reservation | `{}` / `{}` | 0.000 | 3.070→3.657 | 1.191× |
| pilot-03 | rate | `{}` / `{}` | 0.000 | 5.014→4.236 | 0.845× |
| pilot-04 | search | `{}` / `{}` | 0.000 | 8.245→7.543 | 0.915× |
| pilot-01 | profile | `{}` / `{}` | 0.000 | 2.683→2.381 | 0.887× |

A separate metric-derived affected-service label paired against the trace label is not present in the one-pass output or the committed N5 preregistration; comparing those labels is therefore a deviation. N5 is **PARTIAL**: the trace calculation agrees with the stored trace label in the eight valid cases, but the planned paired trace-vs-metric label comparison was not produced during the registered scoring pass.

## reserve-02 DELAY investigation

The preregistered plan targeted Compose service `geo`. The committed adapter resolves the target using `docker compose ps -q geo`, then constructs a Pumba sidecar named `logrca-reserve-02-fault` with `netem --duration 60s delay --time 120 --jitter 10 <target-container-id>` and the pinned nettools image. The retained case manifest shows target gate deltas of CPU −0.0041 cores, memory +2,048 B, span error 0.000 pp, and target p95 −0.005 ms, so the DELAY gate correctly marked the slot invalid.

The adapter only marks `netem_confirmed` when the sidecar stays running; it does not query `tc qdisc show` or otherwise prove that the qdisc was installed. No per-case Pumba stdout/stderr or resolved container ID was retained in the local archive. The available traces show the recalculated affected set `{frontend, search}` (matching the one-pass output), while `geo` itself had 0.000 pp error change and p95 0.118→0.127 ms (1.076×). Thus the measured root cause is “no effect on target `geo`”; whether Pumba failed to install netem or installed it on an ineffective path cannot be distinguished from retained logs. This diagnostic gap is recorded; the slot was not rerun.

## P1 and max_z descriptive ranks

The six gate-valid non-sham cases are the descriptive `n=6` subset. P1 target ranks come from `PILOT_SCORE.json`. The existing scoring snapshots also contain a `max_z` value per entity; the table ranks those existing values descending, without rerunning inference. `max_z` was not registered as a separate comparator, so these extracted ranks are post-hoc descriptive only.

| Slot | Target | P1 target rank | max_z target rank |
|---|---|---:|---:|
| reserve-04 | geo | 1 | 1 |
| pilot-02 | reservation | 3 | 2 |
| reserve-03 | reservation | 1 | 2 |
| pilot-03 | rate | 1 | 1 |
| pilot-04 | search | 1 | 1 |
| pilot-01 | profile | 1 | 1 |

| Method | Hit@1 | Hit@3 | n |
|---|---:|---:|---:|
| FREEZE v1 P1 | 5/6 | 6/6 | 6 |
| Existing snapshot max_z (post-hoc rank extraction) | 4/6 | 6/6 | 6 |

These are descriptive counts for this pilot only, not estimates of general performance.

## Amendment chronology

Commit times are local time (Asia/Saigon). “Before slot” describes the next official slot the amendment could affect. Amendments 09 and 10 were committed after slot 12 and before the first label decrypt audit event at 2026-12-25 01:23:49.840 +07:00.

| Amendment | Commit | Committed at (+07:00) | Position |
|---|---|---|---|
| 01 — Vast order/images | `4eb51a4` | 2026-12-24 15:07:06 | Before slot 1 |
| 02 — detached runner | `0674055` | 2026-12-24 21:21:24 | Before slot 1 |
| 03 — all-in budget | `6230a98` | 2026-12-24 21:28:44 | Before slot 1 |
| 04 — prereg load route hash | `ddabceb` | 2026-12-24 22:44:56 | Before slot 1 |
| 05 — deployed input hashes | `7c6abf2` | 2026-12-24 22:49:42 | Before slot 1 |
| 06 — age prerequisite/fail-stop archive | `6764e6f` | 2026-12-24 23:06:28 | After slot 1 fail-stop; before slot 2 |
| 07 — runtime hashes | `10164dc` | 2026-12-24 23:07:55 | Before slot 2 |
| 08 — age recipient compatibility | `3dfde0e` | 2026-12-24 23:10:12 | Before slot 2 |
| 09 — one-pass scoring procedure | `9eea94d` | 2026-12-25 01:22:28 | After slot 12; before label decryption |
| 10 — scoring import correction | `752bc00` | 2026-12-25 01:23:08 | After slot 12; before label decryption |

The first decryption audit event is later than both commits, proving amendments 09 and 10 preceded all label decryption. Amendment 09’s first scorer invocation failed at import before writing predictions or opening labels; amendment 10 corrected the import path. The successful one-pass scoring followed.

## Campaign summary

| Item | Status | Evidence |
|---|---|---|
| N1 | FAIL | 11 labels sealed; pilot-05 fail-stopped before label creation |
| N2 | PARTIAL | 8 valid gates, 3 invalid gates, 1 fail-stop |
| N3 | PARTIAL | 11 onset offsets remained within the registered interval; unknown-onset online replay, latency, and false-alarm counts were not computed |
| N4 | PASS | Both sham cases had no P1 alert and empty trace sets |
| N5 | PARTIAL | Post-hoc trace recomputation matches stored trace sets for 8 valid cases; separate metric-derived label comparison is absent |
| N6 | PASS | 12/12 local archives and chain verified; all local hashes matched remote; byte-tamper verification was covered by the DEV kit test |

For the six valid non-sham cases, P1 had Hit@1 5/6 and Hit@3 6/6; existing `max_z` values ranked Hit@1 4/6 and Hit@3 6/6. Both comparisons are descriptive, `n=6`.

## Cost and limitations

Credit was USD 1.5526928381 at the initial baseline, USD 1.2749131086 after destroying the earlier DEV-only instance, and USD 0.23613414131 in the latest post-destroy balance read (Vast listed no active instances). The balance reduction since the post-DEV checkpoint was USD 1.03877896729; total credit reduction from the initial baseline was USD 1.31655869679. No credit was added. The exact billable wall-clock duration is not recoverable from the post-destroy record.

The campaign used one dedicated CPU allocation (20 allocated / 20 effective vCPU) and one compact Hotel Reservation deployment. One slot fail-stopped and three did not pass the registered effect gate. No thresholds were lowered and no failed slot was rerun. Results remain descriptive and do not support a general accuracy claim.
