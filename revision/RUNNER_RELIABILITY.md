# Runner reliability amendment (pre-VM proposal)

Observed failures to prevent:
- Hotel v4.2 case 08 stopped after SSH `BrokenPipeError`; remote execution was coupled to the SSH session.
- Hotel v4.3 case 08 read the v4.2 readiness path which did not exist. Subsequent reset checks failed because Prometheus port-forward was not active / helper called port-forward without target/port. Campaign stopped before case 09.

Proposed correction before any paid run:
1. Resolve readiness path from explicit v4.3 campaign root and assert the file exists before runner starts; never fall back to v4.2.
2. Prefer Prometheus ClusterIP from inside the cluster. If port-forward is retained, a supervisor owns it, verifies its local socket and restarts it on exit; health check precedes every reset query.
3. Launch the campaign under `tmux` on VM, with persisted logs/heartbeat and per-case state. SSH only monitors/syncs and cannot signal/own the worker.
4. Dry-run all 25 case state transitions and injected connection-loss/reset failures using a local mock; no official labels or fault injection.

Local feasibility: Docker/WSL and `.kind-linux-amd64` presence are prerequisites. A kind dry run also needs a runnable Docker daemon, Linux/WSL integration, image availability and enough disk. No Docker/WSL/kind dry run was performed in this audit, so feasibility is unconfirmed. Do not use the `.kind-linux-amd64` binary or create cluster until separately approved and environment-checked.
