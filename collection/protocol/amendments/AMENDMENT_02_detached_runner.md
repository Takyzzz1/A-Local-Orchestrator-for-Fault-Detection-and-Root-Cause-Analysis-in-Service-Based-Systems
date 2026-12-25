# Amendment 02 ? detached runner and reconnect/export protocol

Date: 2026-12-24. This amendment records the detached execution and recovery requirements for the N1?N6 pilot.

## Execution and resume

1. Run bootstrap, smoke checks, DEV cases, and official cases in a detached session (`tmux` preferred; `nohup` with redirected output as fallback). A dropped SSH session must not terminate the active process.
2. Persist state atomically under `case-status/`. Never restart completed cases. A case left in `running` state requires explicit recovery/invalid handling before another case starts.
3. Poll state and export each completed case archive, manifest, and chain entry. Compare local and remote SHA-256 and verify the local chain before starting the next official slot.
4. Use `ServerAliveInterval=30` and `ServerAliveCountMax=6`. Reconnect and resume polling; do not rerun a completed slot.
5. If connectivity is unavailable continuously for more than 45 minutes, stop the instance and record the last confirmed case/archive and state.

## Budget and destructive actions

The initial connection amendment used a USD 0.50 reserve floor and USD 0.85 remaining-cost ceiling. Amendment 03 superseded those budget values with a USD 0.20 no-new-slot floor. Keep per-case exports and chain checks. Destroy an instance containing official data only after every completed archive is local and verified.

## Implementation evidence

The detached launcher and poller were smoke-tested before official collection. Their campaign hashes are in the preregistration and amendments.
