"""Export per-class Validation metrics for the saved GNN0 loss ablation protocol."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support

from compare_gnn0_loss_functions import fit_predict
from train_gnn0_dkg_structural_adapter import load_shapes
from train_gnn0_dkg_telemetry_adapter import row_features

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "results/gnn012-common-dkg-26-v1"
OUT = DATASET / "runs/gnn0-loss-per-class-audit-v1"


def main():
    if OUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUT}")
    rows, source = load_shapes(DATASET)
    train_rows = [r for r in rows if r["split"] == "train"]
    vocab = sorted({p for r in train_rows for p in r["structural_paths"]})
    x = torch.tensor([
        [float(p in set(r["structural_paths"])) for p in vocab]
        + [r["structural_observed_windows"] / 3.0, *r["structural_counts"]]
        + row_features(r) for r in rows
    ], dtype=torch.float32)
    classes = sorted(source["classes"])
    to_id = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([to_id[r["target_entity_class"]] for r in rows], dtype=torch.long)
    train = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "train"])
    val = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "validation"])
    labels = np.arange(len(classes))
    output = {}
    for mode in ("uniform_ce", "inverse_sqrt_ce", "effective_number_ce", "focal"):
        runs = []
        for seed in (1305, 1306, 1307):
            logits = fit_predict(x, y, train, val, len(classes), seed * 100 + 99, mode)
            pred = logits.argmax(1).numpy()
            precision, recall, f1, support = precision_recall_fscore_support(
                y[val].numpy(), pred, labels=labels, zero_division=0)
            runs.append({"seed": seed, "per_class": {
                c: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i])}
                for i, c in enumerate(classes)}})
        output[mode] = runs
    summary = {}
    for mode, runs in output.items():
        summary[mode] = {}
        for cls in classes:
            values = [run["per_class"][cls]["f1"] for run in runs]
            summary[mode][cls] = {"mean_f1": float(np.mean(values)), "sd_f1_across_3_seeds": float(np.std(values, ddof=1)),
                                  "support": runs[0]["per_class"][cls]["support"]}
    OUT.mkdir(parents=True)
    report = {"artifact": "GNN0 loss ablation per-class Validation audit",
              "status": "development_proxy_only", "history_sha256": source["history_sha256"],
              "class_names": classes, "rows": {"train": len(train), "validation": len(val)},
              "fit_policy": "Same 3-seed Train-only fit and 60-epoch loss definitions as gnn0-loss-ablation-v1; class metrics use all 26 labels.",
              "per_seed": output, "mean_and_seed_sd_by_class": summary,
              "limitations": ["Validation has been inspected, labels are source class proxies, and classes may share normalized group keys across nominal splits.",
                              "Seed SD over three fits is descriptive and not a confidence interval."],
              "test_materialized": False}
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT / "report.json"),
                      "classes_with_zero_f1_all_seeds": {mode: [c for c in classes
                          if all(run["per_class"][c]["f1"] == 0 for run in output[mode])]
                          for mode in output}}, indent=2))


if __name__ == "__main__":
    main()
