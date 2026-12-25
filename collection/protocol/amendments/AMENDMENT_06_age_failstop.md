# Amendment 06 — age prerequisite and fail-stop archive

Committed 2026-12-24 before slot 2. Slot `pilot-05` is consumed as a fail-stop and will not be rerun. It completed the 600-second telemetry window, then the runner raised `FileNotFoundError` while producing the label. The case directory contains its metrics and trace export, while `labels/` is empty. Post-run inspection confirmed that the VM had no `age` executable. This is the most likely cause; the stored exception does not name the missing executable, so the report will preserve that uncertainty.

## Environment correction

The active VM now has the Ubuntu package `age` version `1.0.0-1ubuntu0.1` (`age --version`: `1.0.0`), binary `/usr/bin/age`, SHA-256 `nc5cc613335f0dede26fc501ca1154b28a00df81e0113ff2c2d62c81ee717040a`. The VM has only the age public recipient; the private identity remains local under `dev/`. Before each remaining slot, confirm `age` exists and the locked binary hash matches.

`AGE.lock` records this dependency; SHA-256 `75ae5a002c101760a246ff579a784a0fd76ac852e9a2951a44cf9d861e8829eb`.

## Fail-stop closure

The committed `collection/kit/tools/archive_failstop.py` packages the already collected `pilot-05` files plus a fail-stop record as an invalid case archive and links its manifest into the existing hash chain. It does not inject or rerun the case, create a label, or add an actual onset timestamp. This post-run packaging preserves N6 auditability while the case remains invalid and unscored. Script SHA-256: `0ab1bbe0808ef470e6648b0b8397ff62bcd8e70ad19163ee4d01583435831191`.

After packaging, export the archive and chain to local storage; compare remote and local archive SHA-256 and run local `verify_chain.py` before starting slot 2 (`reserve-04`). Subsequent slot order and all pre-registered gates remain unchanged. No thresholds or case windows changed.
