"""Nested temperature and risk-coverage diagnostic for frozen 26R GATv2 heads."""

import json

import numpy as np
import torch
from scipy.special import expit, softmax

from evaluate_cohort_26r import AMBIGUOUS, splits
from evaluate_cohort_gatv2 import SEEDS, fit_predict, read_26r, save
from initialize_cohort_26r import RUN

OUT = RUN / "phase4x/temperature"
GRID = np.geomspace(.25, 8, 25)
COVERAGES = (.25, .5, .75, .9)


def nll(probabilities):
    return float(-np.log(np.clip(probabilities, 1e-12, 1)).mean())


def main():
    torch.set_num_threads(2)
    if OUT.exists():
        raise FileExistsError(OUT)
    graphs, classes, kind, fault, families, keys, rows = read_26r()
    n = len(classes)
    fault_raw = np.empty(len(rows))
    fault_cal = fault_raw.copy()
    kind_raw = np.empty((len(rows), n))
    kind_cal = kind_raw.copy()
    decisions = {coverage: np.full(len(rows), -1) for coverage in COVERAGES}
    evidence = []

    def estimate(fit, evaluate, task, truth, width):
        return np.mean([fit_predict([graphs[i] for i in fit], truth[fit], [graphs[i] for i in evaluate],
                                    task, width, seed, "graph") for seed in SEEDS], axis=0)

    for fit, held, inner in splits(families, keys):
        kind_oof = np.full((len(rows), n), np.nan)
        fault_oof = np.full(len(rows), np.nan)
        for inner_fit, valid in inner:
            kind_oof[valid] = estimate(inner_fit, valid, "kind", kind, n)
            fault_oof[valid] = estimate(inner_fit, valid, "fault", fault, 1)[:, 0]
        ktemp = float(min(GRID, key=lambda t: nll(softmax(kind_oof[fit]/t, axis=1)[np.arange(len(fit)), kind[fit]])))
        ftemp = float(min(GRID, key=lambda t: nll(np.where(fault[fit], expit(fault_oof[fit]/t),
                                                               expit(-fault_oof[fit]/t)))))
        scores = estimate(fit, held, "kind", kind, n)
        binary = estimate(fit, held, "fault", fault, 1)[:, 0]
        kind_raw[held], kind_cal[held] = softmax(scores, axis=1), softmax(scores/ktemp, axis=1)
        fault_raw[held], fault_cal[held] = expit(binary), expit(binary/ftemp)
        train_confidence = softmax(kind_oof[fit]/ktemp, axis=1).max(1)
        confidence = kind_cal[held].max(1)
        predicted = kind_cal[held].argmax(1)
        for c in COVERAGES:
            limit = np.quantile(train_confidence, 1-c)
            decisions[c][held] = np.where((confidence >= limit) &
                  np.array([classes[k] not in AMBIGUOUS for k in predicted]), predicted, -1)
        evidence.append({"held_family": str(families[held[0]]), "kind_temperature": ktemp, "fault_temperature": ftemp})
        print("temperature", families[held[0]], flush=True)
    OUT.mkdir(parents=True)
    risk = []
    for coverage, pred in decisions.items():
        covered = pred >= 0
        risk.append({"nominal_coverage": coverage, "realized_coverage": float(covered.mean()),
                     "covered_error": float(np.mean(pred[covered] != kind[covered])) if covered.any() else None,
                     "accuracy_abstain_is_wrong": float(np.mean(pred == kind))})
    save(OUT/"metrics.json", {"graph_provenance": "tier-derived-from-verified-file", "folds": evidence,
        "seeds": SEEDS, "kind_nll": {"raw": nll(kind_raw[np.arange(len(rows)), kind]),
                                  "temperature": nll(kind_cal[np.arange(len(rows)), kind])},
        "fault_nll": {"raw": nll(np.where(fault, fault_raw, 1-fault_raw)),
                      "temperature": nll(np.where(fault, fault_cal, 1-fault_cal))},
        "risk_coverage": risk, "scope": "Diagnostics. Resolver unavailable. No temperatures or gate selected for P0."})


if __name__ == "__main__":
    main()
