"""Exact repository-LOFO tier-C GNN0 P0; inert without a locked 26R2 development manifest."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from evaluate_cohort_26r import interval, sha
from evaluate_cohort_gatv2 import SEEDS, fit_predict, save
from repair_cohort_26r2_features import PATCH, read_repaired_26r2
from initialize_cohort_26r import RUN

OUT = RUN / "phase3d-repaired-kind-lofo"
MODES = ("graph", "edge_free", "shuffled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("Shard must be within the configured shard count")
    torch.set_num_threads(1 if args.shards > 1 else 2)
    records, classes = read_repaired_26r2()
    OUT.mkdir(exist_ok=True)
    folds = OUT / "folds"
    folds.mkdir(exist_ok=True)
    protocol_hash = sha((RUN / "preregistered-v2.json").read_bytes())
    amendment_hash = sha(PATCH.read_bytes())
    code_hash = sha(Path(__file__).read_bytes())
    runner_hash = sha(Path(__file__).with_name("evaluate_cohort_gatv2.py").read_bytes())
    resume_path = OUT / "PREVIOUS_RUNNER_SHA256.txt"
    previous_code = resume_path.read_text().strip() if resume_path.exists() else None
    for i, (group, test, actual) in enumerate(records):
        if args.aggregate_only or i % args.shards != args.shard:
            continue
        path = folds / f"{i:03}.json"
        if path.exists():
            previous = json.loads(path.read_text())
            if previous["code_sha256"] not in {code_hash, previous_code} or (
                previous["family"], previous["runner_sha256"],
                previous["preregistered_v2_sha256"], previous["feature_amendment_sha256"]
            ) != (group, runner_hash, protocol_hash, amendment_hash):
                raise ValueError("Refusing to resume a different run")
            continue
        fit = records[:i] + records[i + 1:]
        train = [item[1] for item in fit]
        kind = torch.cat([item[2] for item in fit]).numpy()
        outcomes = {}
        for mode in MODES:
            scores = np.mean([fit_predict(train, kind, [test], "kind", len(classes), seed, mode) for seed in SEEDS], axis=0)
            outcomes[mode] = scores.argmax(1).tolist()
        temp = path.with_suffix(".tmp")
        save(temp, {"family": group, "truth": actual.tolist(), "predictions": outcomes, "code_sha256": code_hash,
                    "runner_sha256": runner_hash, "preregistered_v2_sha256": protocol_hash,
                    "feature_amendment_sha256": amendment_hash})
        temp.replace(path)
        if (i // args.shards + 1) % 12 == 0:
            print(f"Shard {args.shard}: processed up to repository {i + 1}/{len(records)}", flush=True)
    if args.shards > 1 and not args.aggregate_only:
        return
    paths = sorted(folds.glob("*.json"))
    if len(paths) != len(records):
        raise ValueError(f"Only {len(paths)} of {len(records)} repository folds are complete")
    results = [json.loads(file.read_text()) for file in paths]
    for item, (group, _, labels) in zip(results, records):
        if (item["family"], item["runner_sha256"], item["preregistered_v2_sha256"],
                item["feature_amendment_sha256"], item["truth"]) != (
                group, runner_hash, protocol_hash, amendment_hash, labels.tolist()
        ) or item["code_sha256"] not in {code_hash, previous_code}:
            raise ValueError(f"Fold identity or experiment lineage mismatch: {group}")
    truth = np.concatenate([fold["truth"] for fold in results])
    by_mode = {mode: np.concatenate([fold["predictions"][mode] for fold in results]) for mode in MODES}
    paired = {}
    rng = np.random.default_rng(1305)
    draws = rng.integers(len(results), size=(2000, len(results)))
    denom = np.asarray([len(fold["truth"]) for fold in results])
    for mode in MODES[1:]:
        numerator = np.array([np.sum(np.asarray(fold["predictions"]["graph"]) == fold["truth"])
                              - np.sum(np.asarray(fold["predictions"][mode]) == fold["truth"])
                              for fold in results])
        paired[mode] = interval(numerator[draws].sum(axis=1) / denom[draws].sum(axis=1))
    output = {"graph_provenance": "tier-C", "repository_folds": len(results), "rows": len(truth),
              "fixed_config_no_asha_or_inner_selection": True, "seeds": SEEDS,
              "metrics": {mode: {"raw_kind_accuracy": float(np.mean(pred == truth)),
                                 "macro_f1": float(f1_score(truth, pred, labels=range(len(classes)),
                                                           average="macro", zero_division=0))}
                          for mode, pred in by_mode.items()},
              "graph_minus_control_family_bootstrap_accuracy_ci": paired,
              "preregistered_v2_sha256": protocol_hash, "feature_amendment_sha256": amendment_hash,
              "fold_runner_sha256s": sorted({item["code_sha256"] for item in results}),
              "fault": "NOT RUN: no processed fault graph with lineage"}
    save(OUT / "metrics.json", output)
    print(output)


if __name__ == "__main__":
    main()
