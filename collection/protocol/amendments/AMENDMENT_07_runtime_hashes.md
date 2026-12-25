# Amendment 07 — correct binary and deployed helper hashes

Committed 2026-12-24 before any recovery packaging or next slot. No official slot has started after `pilot-05`.

Amendment 06 copied two hashes incorrectly from console output. This amendment supersedes those two entries:

- Active VM `/usr/bin/age` SHA-256 is `c5cc613335f0dede26fc501ca1154b28a00df81e0113ff2c2d62c81ee717040a` (not a string beginning with `n`). Package remains `age 1.0.0-1ubuntu0.1`, CLI version `1.0.0`.
- The Linux deployed-byte SHA-256 for `collection/kit/tools/archive_failstop.py` is `53b8a95a8e6c175645c24b0b15e81811a7bd2177243fad16d5ef6000b3a083d5`; the earlier `0ab1…` value was the Windows working-tree byte hash.

The exact committed source tar currently on the VM has SHA-256 `49e26439cbc1c7efd6b125a2db3001448a6c2b4f5ecda90a73eca4ac87817215`. No script semantics changed. Before any next official slot: verify age binary hash, run only the post-run archive helper for `pilot-05`, export/hash/verify that invalid archive and chain locally, then continue with preregistered slot `reserve-04`.
