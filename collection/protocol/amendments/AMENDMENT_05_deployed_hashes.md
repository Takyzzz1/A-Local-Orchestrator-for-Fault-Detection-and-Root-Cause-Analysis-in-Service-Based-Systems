# Amendment 05 — hash the exact source bytes deployed on Vast

Committed 2026-12-24 before any official slot. No case has started. This amendment supersedes the corresponding locked-input SHA-256 values in `collection/PREREG_pilot_n1n6.md` and amendment 04 for files transferred in the source tar.

The Windows checkout uses `core.autocrlf=true`; the committed source tar and Linux extraction have different line-ending bytes from several Windows working files. The first verification caught this before launch. The values below were recomputed from the exact tar member bytes, then checked against the extracted files on the Vast VM. Local Windows launch/poll scripts and local scoring files retain the preregistered working-tree hashes. The actual wrk2 route is `collection/kit/tools/wrk2/hotel_routes.lua` as corrected by amendment 04.

| Remote input | SHA-256 of deployed bytes |
|---|---|
| `collection/kit/tools/detached_runner.sh` | `a3f698316b513a71242673e4f3c1385774a73d23fac9b556179c56db97860861` |
| `collection/kit/tools/detached_case.py` | `9d8df99b5f57b336f342e39c7ab912cb0e4545125dea9b6b7bb206ca1cbad624` |
| `collection/kit/pilot_runner.py` | `62b27c4958c06708d24bc95b6377ed247eff325cbf4a19a79e66941cfc688472` |
| `collection/kit/adapters/compose_adapter.py` | `0fd3a005b0f69c7c2b2b6825ca9751a785822f9036f8941bfb0cfe881b5463f4` |
| `collection/kit/effect_gate.py` | `4b77233f1021a30ff86279d111f2d2f58b41f684d749b773928130d8a4ccf512` |
| `collection/kit/label_seal.py` | `3708d231f92be90476adb087fbe86ae4a5427d6546bc1fd7949c4ad34ce19433` |
| `collection/kit/manifest_chain.py` | `1afecc1999e3a66d2a57391f197bfa101333b22f4ca17e2808a9a05a140d743e` |
| `collection/kit/verify_chain.py` | `20d426d4826f4affa2acd049bd161f2742309974e3d9912b30604800cb3336a8` |
| `collection/kit/faults.yaml` | `25715e06ed7791953106b6a004dfa263110c01fda454babf5b5616fbbca4d80c` |
| `collection/kit/systems/hotel-reservation-compose.yaml` | `4b527cc7759d62c384b5b56bb6cd54b841398bb10df63fc435e8d816ff3b69fa` |
| `collection/kit/compose/observability.compose.yaml` | `5822cc2d908a0a42d1c6b7eb03629ca58feb79a214769424491dece3f3baad47` |
| `collection/kit/compose/prometheus.yml` | `6caf651f1ee39379282e82b25599138679c2cabb05b2cfc3a2dd467089739dd1` |
| `references/hotelReservation/docker-compose.yml` | `f1692042d538ebcc1ac634ee449c5b14af5a9b8af545182c077ad3b7b586fe10` |
| `references/hotelReservation/prometheus.yml` | `6caf651f1ee39379282e82b25599138679c2cabb05b2cfc3a2dd467089739dd1` |
| `references/hotelReservation/wrk2/LogRCA.Dockerfile` | `9b462819e540fb4473530350f9493158c4e29af850b7a6a46b11356e1f6c448d` |
| `collection/kit/tools/pumba-stress/Dockerfile` | `2aa01e3ab060c07d165be0f30d54af79d35128bd62dbfbe3b75af04bfe0aa186` |
| `collection/kit/tools/netem/Dockerfile` | `0ea2b385770559e064d741e4f2639e82085b28830c472941fafffc50729ec5d1` |
| `collection/kit/tools/wrk2/Dockerfile` | `27be7d4eda0b5714050c89bb96040a53056054d56c4d1efd30570d7b9fd60e28` |
| `collection/kit/tools/wrk2/hotel_routes.lua` | `631dfe2354705c14a4e0c34064691644b86e32389cf9f3101fcf7ebe7ec2a6bf` |
| `collection/kit/tools/stress-ng-V0.22.02-linux-amd64-static` | `3323dec98d22bbf94814e484c23ea1755bad0454d9edcf6ded1d21bc90662460` |
| `IMAGES.lock` | `eefaa4700e8d935859f86540c293801c08fa7433cb5240846350e96409eb2818` |
| `VERSIONS.lock` | `28cb4f9fd76b21d076b9b625e365d7a03c79bef1883057baaaa2e257f9af2330` |

The deployed-input check must pass for every row above before any official slot starts. No runner source, gate, or slot plan changed.
