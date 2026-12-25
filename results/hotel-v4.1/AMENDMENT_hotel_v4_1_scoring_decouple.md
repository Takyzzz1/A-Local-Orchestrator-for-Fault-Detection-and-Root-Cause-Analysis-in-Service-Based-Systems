# Amendment: decouple Hotel v4.1 FREEZE scoring from GAIA

Status: PRE-SCORING. This amendment applies to the existing Hotel v4.1 predictions only. It does not revise collection, faults, targets, case order, validity gates, FREEZE model, ranking metrics, or bootstrap settings. No Hotel result had been emitted when this amendment was prepared.

## Independent holdout boundary

Hotel v4.1 is an independent holdout. Hotel scoring must not open or hash the GAIA result file. The report may cite only the previously published text value “GAIA Hit@1: 19.63%”; it must not derive any GAIA value from a file. The registered and current GAIA file hashes differ, and that discrepancy is under separate investigation; the file is ignored/untracked and absent from the registration commit, so no GAIA repair is authorized by this amendment.

## Locked Hotel scoring inputs

- FREEZE v1 artifact: `experiments/logrca-product-freeze-20261209/FREEZE.json`, SHA-256 `83105469ace4b8325c0bab8afb8393abc4b985440e68d042207c47a94529c2f5`; verify its sidecar and the checkpoint hashes referenced by this frozen artifact.
- Hotel scoring preregistration: `PREREG_hotel_v4_1_freeze_v1_scoring.md`, SHA-256 `fc89460eed03988dd71053e3fb2f628545b9d8f090c118eeb36493a628335448`.
- Label-free prediction: `PREDICTIONS_hotel_v4_1_freeze_v1.json`, SHA-256 `2fa6768cde5c63ade6bfafb18b3c0b2da5ca3413a44aae7d81f502e538bec236`. It was generated and locked before label access; do not regenerate it.
- Hotel labels: validate the SHA-256 recorded in each collection status file for every label file present, including the invalid case 08 label. Hash label files as opaque bytes during preflight; do not JSON-decode any label until every lock and every prediction/snapshot/input/status hash has passed.
- Decoupled scorer SHA-256: `0ab65f387c419d93e055f3947542a6eb5449b0d91b8671cb8184089ad687b5ab`.
- Preflight unit test SHA-256: `94dbf8cb8b03feae7be94fcac7ec94efe668013b2978e283f2075c542e3073de`.

Any mismatch in these registered Hotel inputs must stop before decoding any label. Do not read, hash, parse, or otherwise access the GAIA result file during Hotel scoring.

## Scoring procedure

After this amendment is committed, perform one score invocation over the seven cases marked VALID. Keep FREEZE v1, P1, early max_z, and the registered random comparator unchanged. Report Hit@1, Hit@3, full MRR and the registered 10,000 case-bootstrap 95% intervals with seed 1305, paired differences, and a case table with fault, target, P1 rank, and max_z rank. State “n = 7, descriptive”; the cohort contains 7 VALID, 1 invalid STOP_RESET_FAIL (case 08), and 17 NOT RUN. Do not replace cases or make inferential claims from this partial cohort.

Record the earlier failed scorer invocation in `DEVIATIONS_hotel_v4_1.md`: the seven VALID label JSON files were loaded into process memory, no result was exported, and no person viewed the label content. Do not use any intermediate in-memory scores. This amended run is the one authorized score invocation under the decoupled protocol.