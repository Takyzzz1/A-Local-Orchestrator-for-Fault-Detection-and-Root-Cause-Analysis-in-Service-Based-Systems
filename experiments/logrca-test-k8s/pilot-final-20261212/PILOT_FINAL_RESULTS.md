# Hotel pilot run — stopped at case 1

Status: **STOPPED; no valid pilot completed and no official Hotel case was collected.** This folder is separate from the official test set.

## Preregistered run

The three-case protocol was registered in `../PILOT_PROTOCOL_FINAL_AMENDMENT.md` (SHA-256 `7f96d580d4554eeed0ab8d029441a2569b4fc19ab175f7519045822a2e1591a1`) with runner `../run_hotel_pilot_v2.py` (SHA-256 `65c93d90ec4f0d16389785033f45fff7256c351cced59c7aaa5f5f6f012e4b72`). Pilot order was CPU on search, delay on geo, and loss on reservation. Each began with 210 s of normal mixed workload at 20 requests/s.

## Case 1: CPU on search

- Baseline completed: 4,200 requests in 210 s (hotels 2,525; recommendations 833; user 444; reservation 398), all HTTP 200.
- The bounded CPU command started at epoch `1797045706.545490`. After the registered 30 s effect-check interval, observed target CPU was `0.2662` core; baseline median was `0.04726` core. This exceeded 3× baseline but failed the preregistered minimum `0.8` core. The case therefore failed the effect gate and is **not a valid pilot**.
- Only the first 30 s of fault workload ran (600 requests: hotels 366, recommendations 108, user 61, reservation 65; all HTTP 200). No metric/trace/log export or model inference was performed for this partial case.
- The runner terminated its local `kubectl exec` client but did not stop the remote shell loop. To prevent residual CPU load, the two exact remote PIDs created by this case (`timeout` PID 27 and its loop PID 33 in the search container) were terminated. A follow-up process listing showed only the Hotel service and the diagnostic `ps`; the pod network qdisc remained `noqueue`. This is a runner cleanup defect requiring a separately preregistered correction before any future pilot.
- Resource readings after cleanup: Windows RAM available 4.77 GiB; Docker VM available 3,566 MiB; C: free 64.21 GiB. No training process was detected.

## Stopping decision

The preregistered rule says any pilot effect/QC failure stops the sequence. Pilots 2 and 3 were **not run**; no official collection started. No labels were decoded, no model was run, and no RCAEval/FREEZE v1 file changed. The campaign cluster remains present; Prompt X was not run because Hotel collection is incomplete and the cluster has not been deleted.

