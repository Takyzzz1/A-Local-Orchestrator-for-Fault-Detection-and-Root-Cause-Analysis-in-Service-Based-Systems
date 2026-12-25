# Amendment 09 — one-pass local scoring procedure

Committed 2026-12-25 after all 12 preregistered slots were closed, all 12 archives were exported, and local chain verification returned `ok: true, count: 12`. Every local archive SHA-256 matched the direct remote SHA-256. No label has been decrypted yet.

The local scorer `collection/kit/tools/score_pilot_once.py` is committed at SHA-256 `aa7b89300437c606d58eb430f239791f5c55a0e4d5e83b746af89edad433508f`. Its one-pass policy is:

1. Read only the preregistered plan JSON and each case's continuous metrics/traces. Build all 12 snapshots and `prompt_d.analyze(method='p1')` predictions using `tc = first metrics timestamp + preregistered onset offset`.
2. Write every prediction file and a `PREDICTIONS_MANIFEST.json` with SHA-256 values before reading any label path. The script refuses to run if that manifest already exists.
3. For each case with an encrypted label, compare/decrypt through `scorer_decrypt`, which verifies the ciphertext SHA-256 before its single decrypt. It writes an audit event. The fail-stop slot `pilot-05` has no label and is not scored.
4. Record per-case target rank, gate validity, SHAM alert, onset offset, and affected-service list. These are descriptive pilot outputs, not an accuracy claim; gate-invalid cases remain marked invalid.

Scoring inputs: FREEZE v1 `FREEZE.json` SHA-256 `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`; `prompt_d.py` working-file SHA-256 `fdf3352fc63ed15b27da2e6c64ee442eb2e083b8212b87ef7a741e2574d4c07b`; the checked-in converter is the preregistered `references/freeze-v1-hotel/convert_hotel_snapshot.py`. No FREEZE file is changed. The local-only classic age identity remains in `dev/`; only its public recipient went to Vast.

No additional campaign slot or threshold change is made by this amendment.
