"""Select GNN1 operating thresholds on Train group-OOF under false-alarm caps."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/gnn012-common-dkg-26-v1/runs/gnn1-direct-evaluation-v2"
OUT = ROOT / "results/gnn012-common-dkg-26-v1/runs/gnn1-operating-frontier-v1"
CAPS = (0.01, 0.025, 0.05, 0.10, 0.20)


def read_predictions():
    with (RUN / "predictions.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {split: (np.asarray([int(r["label"]) for r in rows if r["split"] == split]),
                    np.asarray([float(r["probability"]) for r in rows if r["split"] == split]))
            for split in ("train", "validation")}


def evaluate(y, p, threshold):
    pred = p >= threshold
    tn = int(np.sum((y == 0) & ~pred))
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    tp = int(np.sum((y == 1) & pred))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"threshold": float(threshold), "accuracy": (tp + tn) / max(len(y), 1),
            "precision": precision, "recall": recall,
            "fault_f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "false_alarm_rate": fp / max(fp + tn, 1),
            "false_positives": fp, "missed_faults": fn}


def main():
    if OUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUT}")
    splits = read_predictions()
    y_train, p_train = splits["train"]
    y_val, p_val = splits["validation"]
    thresholds = np.unique(np.r_[0.0, p_train, 1.0])
    train_candidates = [(evaluate(y_train, p_train, t), float(t)) for t in thresholds]
    frontier = []
    for cap in CAPS:
        candidates = [(m["recall"], m["fault_f1"], t, m)
                      for m, t in train_candidates if m["false_alarm_rate"] <= cap]
        # Prefer higher recall, then F1; among ties use the more conservative threshold.
        _, _, threshold, train_metrics = max(candidates, key=lambda x: (x[0], x[1], x[2]))
        frontier.append({"train_oof_false_alarm_cap": cap,
                         "train_group_oof": train_metrics,
                         "validation_applied_unchanged": evaluate(y_val, p_val, threshold)})
    OUT.mkdir(parents=True)
    result = {"artifact": "GNN1 Train-group-OOF threshold operating frontier",
              "status": "development_proxy_only", "labels_independently_reviewed": False,
              "policy": "Choose the highest-recall threshold satisfying each false-alarm cap on Train group-OOF; tie-break on fault F1 and then the higher threshold; apply unchanged to frozen Validation.",
              "caps": frontier,
              "limitation": "Validation is previously inspected and all labels are pending independent review; frontier is exploratory and cannot establish operational performance."}
    (OUT / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT / "report.json"),
                      "validation": [{"cap": x["train_oof_false_alarm_cap"],
                                     **x["validation_applied_unchanged"]} for x in frontier]}, indent=2))


if __name__ == "__main__":
    main()
