"""T0 fault operating-point calibration on the locked 26R development folds."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_cohort_26r import sha, splits, threshold
from evaluate_cohort_gatv2 import FAR, SEEDS, fit_predict, read_26r, save
from initialize_cohort_26r import RUN, row_key

OUT = RUN / "phase4x/t0-calibration"
BASE = RUN / "phase3c/26r-lofo"


def main():
    torch.set_num_threads(2)
    histories, _, _, fault, families, keys, rows = read_26r()
    old = json.loads((BASE / "metrics.json").read_text())
    if sha((BASE / "oof.csv").read_bytes()) != old["oof_sha256"]:
        raise ValueError("P0 OOF checksum mismatch")
    with (BASE / "oof.csv").open(newline="") as stream:
        baseline = {row_key(row): row for row in csv.DictReader(stream)}
    records = []
    fold_audit = []
    output = {}
    for mode in ("graph", "edge_free", "shuffled"):
        baseline_decisions = np.zeros((len(rows), len(FAR)), dtype=bool)
        decisions = baseline_decisions.copy()
        for i, (fit, test, _) in enumerate(splits(families, keys)):
            fit_frames = [histories[r] for r in fit]
            scores = np.mean([fit_predict(fit_frames, fault[fit], fit_frames + [histories[r] for r in test],
                                          "fault", 1, seed, mode)[:, 0] for seed in SEEDS], axis=0)
            train, held = scores[:len(fit)], scores[len(fit):]
            frozen = np.array([float(baseline[row_key(rows[r])][f"{mode}_fault_logit"]) for r in test])
            if not np.allclose(held, frozen, rtol=0, atol=1e-6):
                raise ValueError("Refit changes outer scores; cannot isolate calibration change")
            old_limits = np.asarray(old["folds"][i]["thresholds"][mode])
            new_limits = np.asarray([threshold(train, fault[fit], far) for far in FAR])
            baseline_decisions[test] = held[:, None] > old_limits
            decisions[test] = held[:, None] > new_limits
            fold_audit.append({"family": str(families[test[0]]), "mode": mode,
                               "negative_train_rows": int((fault[fit] == 0).sum()),
                               "old_thresholds": old_limits.tolist(), "new_thresholds": new_limits.tolist(),
                               "nominal_target_far": FAR,
                               "train_realized_far": np.mean(train[fault[fit] == 0, None] > new_limits, axis=0).tolist()})
        output[mode] = {
            str(far): {"nominal_far": far, "old_far": float(np.mean(baseline_decisions[fault == 0, j])),
                       "old_recall": float(np.mean(baseline_decisions[fault == 1, j])),
                       "new_far": float(np.mean(decisions[fault == 0, j])),
                       "new_recall": float(np.mean(decisions[fault == 1, j]))}
            for j, far in enumerate(FAR)}
        records.append((mode, decisions))
    OUT.mkdir(parents=True)
    save(OUT / "metrics.json", {"graph_provenance": "tier-derived-from-verified-file", "scope": "dev LOFO only",
         "change": "Rank negatives from the same outer train model instead of pooled inner OOF model scores.",
         "warning": "In-sample calibration estimates can be optimistic. Outer families remain excluded from calibration.",
         "p0_oof_sha256": old["oof_sha256"], "metrics": output, "folds": fold_audit,
         "disposition": "Diagnostic only. Threshold changes leave registered ranking AUC unchanged."})
    with (OUT / "decisions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split","group_id","target_entity_id","prediction_time","family","fault",
                         *(f"{mode}_at_{far}" for mode, _ in records for far in FAR)])
        for i, row in enumerate(rows):
            writer.writerow([*row_key(row),families[i],fault[i],*(int(x) for _, a in records for x in a[i])])
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
