# Amendment 08 — use a compatible age public recipient

Committed 2026-12-24 before the next official slot. `pilot-05` remains a consumed invalid fail-stop and will not be rerun.

The age identity first generated with the local age 1.4 default was a post-quantum hybrid recipient (1,959-byte recipient file). The VM package age 1.0.0 rejects that public-recipient file as malformed. It was never used to create an official label. A separate classic X25519 age identity was generated locally using `age-keygen -pq=false`; its private identity remains local only. Only this public recipient was uploaded to the VM.

- Public recipient file: local `dev/age-recipient.pub`, 62 bytes, SHA-256 `fa7b76de8f2e2ab0f6c750e93c6a2d9e6cb042d30065c24c098547198624758d`.
- DEV compatibility smoke: remote age 1.0.0 encrypted a test payload with the public recipient; the local age 1.4 CLI decrypted it with the local-only identity. Result: PASS. The DEV ciphertext is under `dev/` and is not campaign data.
- No private age identity was uploaded. Before every remaining slot, verify the remote public file has this hash and that the remote age binary matches `AGE.lock`.

This supersedes the public-recipient hash in the preregistration. No script, case order, window, or effect threshold changed. The previously committed fail-stop packaging procedure remains in effect.
