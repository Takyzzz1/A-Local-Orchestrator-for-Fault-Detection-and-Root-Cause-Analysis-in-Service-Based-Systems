# Amendment 10 — scoring import path correction

Committed 2026-12-25 before any label decryption. The first invocation of the amendment 09 scorer stopped at import with `ModuleNotFoundError: collection`. It created no prediction manifest, snapshot, prediction, or score file and did not open any label path. No label was decrypted.

The worktree root is now explicitly added to `sys.path` for the committed scorer. This supersedes the scorer hash in amendment 09:

- `collection/kit/tools/score_pilot_once.py` SHA-256: `42610a336f468f7b9e40780b292265a008fa2c1eb6f3d4cb6c2f78414758fb46`.
- The local output directory has no `PREDICTIONS_MANIFEST.json`; one scoring pass remains available.
- No runner, plan, threshold, or collected data changed.
