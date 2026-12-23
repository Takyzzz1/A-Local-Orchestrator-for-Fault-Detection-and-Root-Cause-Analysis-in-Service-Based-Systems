# Amendment: verbatim v4.1 quality gate carried into v4.3

Source files:
- experiments/logrca-test-k8s/freeze-v1-hotel/PREREG_hotel_v4_1_freeze_v1_scoring.md, SHA-256 FC89460EED03988DD71053E3FB2F628545B9D8F090C118EEB36493A628335448 (scoring protocol/source context).
- experiments/logrca-test-k8s/dev/hotel/AMENDMENT_vast_v4_1_hotel.md, SHA-256 $sha (contains the exact CPU threshold and effect-gate definitions below).

Verbatim CPU gate from the v4.1 amendment:

> Pinned stress-ng 0.22.02: stress-ng --cpu 1 --cpu-load 85 --timeout 210s in the selected target application container. Query rate(container_cpu_usage_seconds_total[30s]) for the exact target pod and application container; exclude pod/root/POD pause series. Require ≥0.8 core and ≥3× target baseline median continuously for 30 seconds during the 210-second fault interval. Evaluate at the registered 10-second cadence; a missing sample or dip breaks continuity.

This amendment preserves v4.3 protocol/gates and only records source provenance. Other non-CPU fault gates remain those in the complete v4.1 amendment; do not infer them from the scoring preregistration alone.
