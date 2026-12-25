# PREREG — Local N1–N6 pilot, Vast phase

Registered: 2026-12-24, after DEV readiness commit `cc3e1b2`.
Mode: local pilot, not holdout; no accuracy claims. Data are exploratory and limited to this pilot.

## Campaign plan and stop rule

The fixed seed is `20261224`. The plan is the output of `collection.kit.pilot_runner.make_plan(seed=20261224, case_ids=[pilot-01 … pilot-08], reserve_slots=4)`. Its shuffled order below is binding. Each case records 600 seconds, has a planned onset in seconds from recording start as listed, and applies a fault for 60 seconds. No case is added, dropped, reordered, or rerun based on observed effects. Invalid or failed slots consume their position; a fail-stop case is not relaunched automatically.

| Order | Slot | Type | Target | Planned onset (s) |
|---:|---|---|---|---:|
| 1 | pilot-05 | CPU | geo | 194.858099 |
| 2 | reserve-04 | CPU | geo | 237.070018 |
| 3 | pilot-07 | SHAM | rate | 342.713397 |
| 4 | pilot-08 | SHAM | reservation | 216.654979 |
| 5 | pilot-02 | LOSS | reservation | 272.929940 |
| 6 | reserve-03 | LOSS | reservation | 273.762520 |
| 7 | reserve-02 | DELAY | geo | 298.671675 |
| 8 | pilot-06 | MEM | user | 356.090582 |
| 9 | pilot-03 | CPU | rate | 334.468319 |
| 10 | pilot-04 | MEM | search | 281.165703 |
| 11 | pilot-01 | CPU | profile | 334.148821 |
| 12 | reserve-01 | MEM | user | 204.250722 |

Run one slot at a time in this order. After each completed slot, download its archive and manifest, compare local SHA-256 with both remote `sha256sum` and remote state, and run local `verify_chain.py` before starting the next slot. Stop at the first of: all 12 slots completed; current Vast credit < USD 0.20 (do not start another slot); or SSH loss for 45 continuous minutes (stop the instance and report). No top-up. Official record windows stay at 600 seconds; do not shorten them. The initial budget baseline was USD 1.5526928381; the latest read before preregistration was USD 1.0004234013. Credit is reread before every slot.

## Effect gates

Thresholds are those implemented by the pre-registered `effect_gate.py`, without adjustment after observing DEV:

- CPU: target container CPU delta ≥ 0.8 core.
- MEM: target container working-set delta ≥ 268,435,456 bytes.
- DELAY: target-service span p95 delta ≥ 100 ms.
- LOSS: error-rate increase ≥ 5 percentage points, or Pumba netem is confirmed and target-service span p95 delta ≥ 10 ms.
- SHAM: telemetry is present and none of the CPU, memory, disk, delay, or error thresholds is crossed.

The runner uses a baseline from planned onset −180 to −60 seconds and an observation window from actual onset through onset +60 seconds. Actual onset and the derived affected-service set are written only into the age-encrypted label. Runner state, manifest and archive names do not store actual onset. The planned offset remains public in this preregistration.

## N1–N6 procedure

1. **N1:** runner receives only the age public recipient, seals the label as soon as it is written, and does not read or decrypt it. After transfer, local scorer checks ciphertext hash before the one allowed local decryption. The age identity is local-only; only its public recipient is uploaded.
2. **N2:** collect target container CPU/memory and Jaeger span telemetry; record observed dose, gate inputs and validity. Gate failure marks the slot invalid; it does not change thresholds or slot order.
3. **N3:** actual onset is stored in the encrypted label only. Public preregistration has planned offsets, not actual onset timestamps.
4. **N4:** SHAM runs the same 600-second load and telemetry path without injection; it is valid only if telemetry exists and no registered effect threshold is crossed.
5. **N5:** affected services are calculated from Jaeger spans using per-service error-rate and p95 latency comparisons between baseline and post-onset windows. The calculation is sealed in the encrypted label.
6. **N6:** each case archive and case manifest are SHA-256 hashed and appended to `manifest_chain.jsonl`. Export and verify every archive before the next slot. A one-byte edit must be rejected by the chain verifier (covered by passing DEV kit test).

DEV results are not official, are not scored, and are not included in the pilot report’s official case totals.

## Locked inputs

SHA-256 values below are the exact files used by the runner and local transfer/scoring workflow. Any change requires a new amendment committed before the next slot.

| Path | SHA-256 |
|---|---|
| `collection/kit/tools/detached_runner.sh` | `a3f698316b513a71242673e4f3c1385774a73d23fac9b556179c56db97860861` |
| `collection/kit/tools/detached_case.py` | `18dee0cabdd5f9279349660ef5c11df3a15106d7b9a5da66c73f4243036def60` |
| `collection/kit/pilot_runner.py` | `7c94e5729b5ef3df148d00d45dcd5a1134e2b385b179354f51cde1978f83ccf8` |
| `collection/kit/adapters/compose_adapter.py` | `15f211c60c98b31e2737b44590db4757ecdb4f239b3c99b85345bd13e5b10d6c` |
| `collection/kit/effect_gate.py` | `e86e5168f5668c79aa52b31f60b2a1a3fee1d80b7a0d57d506e97ea70b04e487` |
| `collection/kit/label_seal.py` | `6cf875f291e0fc7e088c6ca674c63b7bc539fb9b7e57c9ffb20fa78fe4d0e041` |
| `collection/kit/manifest_chain.py` | `bc0a1a58a1362179ee26188cbd954634af797a62702738a3003a630cd1b85fce` |
| `collection/kit/verify_chain.py` | `8d9cbdc65438156f1a7c49027806bd30d84b543a2d341161640c3f5066a5f738` |
| `collection/kit/tools/poll_export_case.ps1` | `352db33d33829b54ea2df3c116bc230df0c5c5acfcd06c81c581993e919a0e9e` |
| `collection/kit/tools/launch_export_case.ps1` | `fb584115941db38e2e2cb7b009686a04b455cebdcbc04654fece560b1ab8bbc4` |
| `collection/kit/tools/detached_bootstrap.sh` | `9677d2dca563e6c033a0ff45a0b9b916d5346ac39eedd637d92ed05d4445bc21` |
| `collection/kit/bootstrap_vast.sh` | `823d76e47918dbf7eac76653ef88bbb127d60cdbae09411cad05d7b915420197` |
| `collection/kit/faults.yaml` | `cd1302b48467f584b75085b93f889f4e676c179438cd852faaca53b741a160d2` |
| `collection/kit/systems/hotel-reservation-compose.yaml` | `6f34c4f205147dc76c35f474507036b401360ac4ae7e5caeb122d60fa0ac1f21` |
| `collection/kit/compose/observability.compose.yaml` | `ae1d21e10241b49cd9bafd7bc3c619897fb4e249c6208adce16cdb9112106317` |
| `collection/kit/compose/prometheus.yml` | `9353655bf4f333983e2328962848a92425809ed5ad546810b132ce817c70e498` |
| `references/hotelReservation/docker-compose.yml` | `5d947dce73ef23b5e71c3d6c061350f9b741ad2b71bd93291bd35fe7fbfb376a` |
| `references/hotelReservation/prometheus.yml` | `9353655bf4f333983e2328962848a92425809ed5ad546810b132ce817c70e498` |
| `references/hotelReservation/wrk2/LogRCA.Dockerfile` | `092227b11cf4554c319b8b6165be37f580e589eb63fef4ef6dc8713c72d628aa` |
| `references/hotelReservation/wrk2/hotel_routes.lua` | `092227b11cf4554c319b8b6165be37f580e589eb63fef4ef6dc8713c72d628aa` |
| `collection/kit/tools/pumba-stress/Dockerfile` | `e637a73ad258a939e90f6328c7dc8e7684f8686349a849f47f0de20c08560e8c` |
| `collection/kit/tools/netem/Dockerfile` | `8998cd16b0f26e873ba22c0874222241c7fe32db3f4e22bbc7b73ade3b872617` |
| `collection/kit/tools/wrk2/Dockerfile` | `6088d87021a21bae0d909fd224a1cd168da9a72967e365e623e9f8496355b110` |
| `collection/kit/tools/stress-ng-V0.22.02-linux-amd64-static` | `3323dec98d22bbf94814e484c23ea1755bad0454d9edcf6ded1d21bc90662460` |
| `IMAGES.lock` | `eefaa4700e8d935859f86540c293801c08fa7433cb5240846350e96409eb2818` |
| `VERSIONS.lock` | `c9422b119e0a6aed731e434ed1f7869fc2a55886f39feb790e58bc1444236328` |
| `references/freeze-v1-hotel/convert_hotel_snapshot.py` | `b5c261ed32e2ab2384509e91710ac911466b36f1a8cb6909f3a7018c570a862d` |
| `collection/kit/scorer.py` | `99eb1d2616d843214da6079c2523e2f6cf96879e1db204da300d19e76c1fcf28` |
| `dev/age-recipient.pub` | `f7ad0b815427b5468e50358073252f1d6d0edd6ef1737a6442cb24de5b83a456` |

Image identity is pinned in `IMAGES.lock`: Pumba manifest digest `sha256:11ed15538c7ec688628e2f53917d949e8c16418c146742731c3030ef276b6057`; Pumba stress helper local image ID `sha256:ca16fcd7be5a8a25b72b0f0fe66cae1924080972715e02d4a9b03b6440cb04db`; netem helper digest `sha256:02a82ce2d64796dbf08fd1277c223eae5b9c9610337ddcb8417da01038cb43a6`; stress-ng 0.22.02 binary hash as above. The Hotel image is built from the source revision pinned in `VERSIONS.lock` and its built image ID is recorded on the rented host before execution.

## Data handling and scoring

The remote host receives only the plan JSON, runner source, and age public recipient. It never receives the age identity/private key. Labels are encrypted with age on the remote host. The local host verifies the ciphertext hash and the prediction hash before the one permitted decryption/scoring pass. No holdout labels are involved. Do not push this pilot branch.
