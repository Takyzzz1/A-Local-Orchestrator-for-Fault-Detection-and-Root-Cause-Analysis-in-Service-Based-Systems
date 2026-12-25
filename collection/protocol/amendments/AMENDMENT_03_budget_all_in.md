# Amendment 03 ? all-in credit and budget stop

Date: 2026-12-24. This amendment supersedes earlier forecast ceilings and reserve floors.

## Budget and stop rule

- Record actual Vast credit immediately before rental; do not add credit.
- Do not start a new slot when credit is below USD 0.20. Preserve remaining credit for final archive transfer and verification.
- Run the preregistered 8 primary slots followed by up to 4 reserve slots in their fixed order. Stop when all 12 finish or credit falls below USD 0.20, whichever occurs first. Slot count is determined by budget, not observed results.
- Use one instance at a time. Each official capture remains 600 seconds.

## Machine selection

At rental time, verify dedicated CPU allocation and the required hardware/reliability criteria. The selected offer had 20 allocated / 20 effective vCPU, reliability about 0.991, and a rate near USD 0.27/hour. Do not use an offer without evidence of dedicated CPU allocation.

## DEV and official sequence

- Run one DEV-only case each for CPU, MEM, DELAY, and LOSS, with a 240-second capture and 30-second fault. DEV labels are plaintext, remain under `dev/`, and are never scored or reported as official results.
- Keep the detached runner/resume protocol: background execution, atomic `case-status/`, SSH keepalives, reconnect polling, and stop after 45 continuous minutes without connectivity.
- Commit the final official preregistration after the four DEV checks are stable and before the first official slot. Include the fixed slot order and hashes of all scripts, configuration, and images.
- Export and verify each completed archive before the next slot. Do not rerun a completed slot.
- Destroy the official-data instance only after all completed archives are local and both chain and archive hashes verify.

## Reporting

Report actual credit change, completed slots, and the stop condition. DEV cases are separate from official slot counts and are not scored.
