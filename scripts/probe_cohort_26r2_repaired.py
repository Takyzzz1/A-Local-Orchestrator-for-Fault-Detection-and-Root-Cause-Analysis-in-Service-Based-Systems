"""Train-set probe and supplemental group-held diagnostics for repaired tier-C nodes."""

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from evaluate_cohort_26r import interval, sha
from evaluate_cohort_gatv2 import DIAGNOSTIC, SEEDS, fit_predict, save
from initialize_cohort_26r import RUN
from repair_cohort_26r2_features import PATCH, read_repaired_26r2

OUT = RUN / "phase3d-repaired"
MODES = ("graph", "edge_free", "shuffled")


def main():
    torch.set_num_threads(2)
    if OUT.exists():
        raise FileExistsError(OUT)
    records, classes = read_repaired_26r2()
    selected = sorted(records, key=lambda row: sha(("1305:" + row[0]).encode()))[:12]
    histories = [frames for _, frames, _ in selected]
    kind = np.concatenate([y.numpy() for _, _, y in selected])
    scores = {}
    for normalized in (False, True):
        logits = fit_predict(histories, kind, histories, "kind", len(classes), 1305, "graph",
                             epochs=120, normalized=normalized, config=DIAGNOSTIC)
        scores["normalized" if normalized else "raw"] = float(np.mean(logits.argmax(1) == kind))
    OUT.mkdir()
    save(OUT / "overfit.json", {"graph_provenance": "tier-C", "amendment_sha256": sha(PATCH.read_bytes()),
                              "repositories": len(selected), "rows": len(kind), "edges": sum(
                                  h[0].edge_index.shape[1] for h in histories), "accuracy": scores,
                              "fault": "NOT RUN: no incident graph with fault targets on tier-C nodes"})
    print("repaired overfit", scores, flush=True)
    groups = np.array([group for group, _, _ in records])
    labels = [y.numpy() for _, _, y in records]
    predictions = {mode: [None] * len(records) for mode in MODES}
    for fit, test in GroupKFold(3).split(groups, groups=groups):
        fitting = [records[i][1] for i in fit]
        evaluate = [records[i][1] for i in test]
        y = np.concatenate([labels[i] for i in fit])
        cut = np.cumsum([len(labels[i]) for i in test])[:-1]
        for mode in MODES:
            logits = np.mean([fit_predict(fitting, y, evaluate, "kind", len(classes), seed, mode)
                              for seed in SEEDS], axis=0)
            for i, row in zip(test, np.split(logits.argmax(1), cut)):
                predictions[mode][i] = row
        print("repaired grouped fold completed", flush=True)
    point = {}
    actual = np.concatenate(labels)
    for mode, pred in predictions.items():
        outcome = np.concatenate(pred)
        point[mode] = {"accuracy": float(np.mean(actual == outcome)),
                       "macro_f1": float(f1_score(actual, outcome, labels=range(len(classes)),
                                                  average="macro", zero_division=0))}
    counts = np.array([len(y) for y in labels])
    rng = np.random.default_rng(1305)
    draws = rng.integers(len(labels), size=(2000, len(labels)))
    paired = {}
    for mode in MODES[1:]:
        delta = np.array([np.sum(y == a) - np.sum(y == b) for y, a, b in
                          zip(labels, predictions["graph"], predictions[mode])])
        paired[mode] = interval(delta[draws].sum(1) / counts[draws].sum(1))
    save(OUT / "grouped-diagnostic.json", {"graph_provenance": "tier-C", "scope": "Supplemental grouped 3-fold",
         "rows": len(actual), "families": len(groups), "seeds": SEEDS, "metrics": point,
         "paired_family_accuracy_delta_ci": paired, "amendment_sha256": sha(PATCH.read_bytes())})
    print(point, flush=True)


if __name__ == "__main__":
    main()
