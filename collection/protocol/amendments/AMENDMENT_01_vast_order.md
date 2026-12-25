# Amendment 01 ? Vast order and preflight sequence

This amendment registered 8 primary slots and up to 4 reserve slots. No official slot could start until preflight completed.

## Required order

1. Recheck account credit and the selected offer immediately before rental. The original planning ceiling was USD 1.10, with the later budget amendment superseding this limit.
2. Run the committed `collection/kit/bootstrap_vast.sh`; record machine facts and cost in a local operational record without credentials or private keys.
3. Check the Compose stack, all 26 services, observed application spans, and cAdvisor metrics. Do not score labels during smoke testing.
4. Run one DEV-only, plaintext, unscored case for each of CPU, MEM, DELAY, and LOSS. Keep DEV output separate from official results. Check dose, effect gate, rollback, traces, metrics, and residual faults.
5. Commit any required kit/configuration changes before official collection.
6. Build the Pumba stress helper from the pinned stress-ng 0.22.02 input and the `cg-inject` helper from the pinned Pumba image. Record the resulting image digest before preregistration.
7. Commit the final preregistration with the exact 8+4 order and hashes of every executable/configuration input. Any later change requires a committed amendment before the next slot.
8. Start the first official slot on the same instance only after all prior steps pass.

## Image pins

Pumba runtime and network-tools images, the stress-ng version/hash, and the derived helper image record are in `IMAGES.lock` and `VERSIONS.lock`. The helper built from the source archive in v1.2.0 is not validated on a later real campaign.

## Budget and stop rule

The original budget limits were superseded by Amendment 03. Official windows remain 600 seconds. Export each completed archive, verify local/remote SHA-256, and validate the local chain before starting another slot. Destroy an instance only after all completed archives are local and verified.
