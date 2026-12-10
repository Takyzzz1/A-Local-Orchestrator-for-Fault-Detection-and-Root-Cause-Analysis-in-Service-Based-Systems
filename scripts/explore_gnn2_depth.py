"""Exploratory A4 GNN2 depth ablation on development rows only.

This script reuses A4's locked feature builder and scoring functions, but writes
only to experiments/model-improvement-20261205. It never loads sealed rows.
Results are exploratory because these development families were used in A4
selection and all current holdouts have already been opened.
"""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
from sklearn.metrics import accuracy_score

import train_a4 as a4
from collect_t2_v2 import OUT
from logrca.training.cohort_gatv2 import GATv2Config, GATv2SnapshotHead


DEST = ROOT / "experiments" / "model-improvement-20261205"
DEPTHS = (2, 3, 4, 6)
MODES = ("graph", "edge_free", "shuffled")
SEEDS = (1305, 1306, 1307)
EPOCHS = 55


def model(depth):
    cfg = GATv2Config(hidden=12, heads=2, layers=depth, dropout=0)
    return GATv2SnapshotHead(5, 1, cfg)


def fit(packed, y, depth, seed):
    a4.prior.check_resources()
    torch.manual_seed(seed)
    net = model(depth)
    opt = torch.optim.AdamW(net.parameters(), lr=.012)
    frames, slots, removed = packed
    target = y["root"]
    for _ in range(EPOCHS):
        opt.zero_grad()
        logits = net(frames, allow_isolated_batch=removed)[slots][:, 1, :3, 0]
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def infer(net, packed):
    frames, slots, removed = packed
    return net(frames, allow_isolated_batch=removed)[slots][:, 1, :3, 0].cpu().numpy()


def grouped_ci(family_values, seed=1305, draws_n=10000):
    fam = sorted(family_values)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(fam), size=(draws_n, len(fam)))
    values = np.asarray([family_values[f] for f in fam], dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    per_family = values.mean(axis=1)
    deltas = per_family[sampled].mean(axis=1)
    return [float(x) for x in np.quantile(deltas, [.025, .975])]


def main():
    torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    p, policy_digest = a4.policy()
    rows = a4.development(p)
    if any(r["split"] != "dev" for r in rows):
        raise RuntimeError("Non-development row detected")
    families = sorted({r["family"] for r in rows})
    y_all = a4.frame(rows, "graph")[1]["root"].cpu().numpy()
    pred = {depth: {mode: np.full((len(rows), 3), np.nan) for mode in MODES}
            for depth in DEPTHS}
    completed = []
    for family in families:
        test_ids = np.flatnonzero(np.asarray([r["family"] == family for r in rows]))
        train_rows = [r for r in rows if r["family"] != family]
        test_rows = [rows[i] for i in test_ids]
        for mode in MODES:
            train_pack, train_y = a4.frame(train_rows, mode)
            test_pack, _ = a4.frame(test_rows, mode)
            for depth in DEPTHS:
                seeded = []
                for seed in SEEDS:
                    net = fit(train_pack, train_y, depth, seed)
                    seeded.append(infer(net, test_pack))
                    del net
                pred[depth][mode][test_ids] = np.mean(seeded, axis=0)
        completed.append({"family": family, "rows": int(len(test_ids))})
        partial = {"status": "running", "completed_families": completed,
                   "depths": DEPTHS, "modes": MODES, "seeds": SEEDS}
        (DEST / "gnn2_depth_progress.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")
        print(f"LOFO complete: {family} ({len(test_ids)} rows)", flush=True)

    target = y_all
    point = {}
    family_correct = {}
    for depth in DEPTHS:
        for mode in MODES:
            scores = pred[depth][mode]
            correct = (a4.top(scores) == target).astype(float)
            name = f"L{depth}.{mode}"
            point[name] = {"Hit@1": float(correct.mean()),
                           "family_weighted_Hit@1": float(np.mean([correct[np.asarray([r["family"] == f for r in rows])].mean() for f in families])),
                           "n": int(len(correct)),
                           "rows_by_family": {f: int(sum(r["family"] == f for r in rows)) for f in families}}
            family_correct[name] = {f: correct[np.asarray([r["family"] == f for r in rows])]
                                    for f in families}
    comparisons = {}
    for depth in DEPTHS:
        base = f"L{depth}.graph"
        for control in ("edge_free", "shuffled"):
            alt = f"L{depth}.{control}"
            deltas = {f: family_correct[base][f].mean() - family_correct[alt][f].mean()
                      for f in families}
            comparisons[f"{base} minus {alt}"] = {
                "mean_delta_family_weighted": float(np.mean(list(deltas.values()))),
                "family_bootstrap_ci95": grouped_ci(deltas),
            }
    for depth in DEPTHS[1:]:
        base, alt = f"L{depth}.graph", "L2.graph"
        deltas = {f: family_correct[base][f].mean() - family_correct[alt][f].mean()
                  for f in families}
        comparisons[f"{base} minus {alt}"] = {
            "mean_delta_family_weighted": float(np.mean(list(deltas.values()))),
            "family_bootstrap_ci95": grouped_ci(deltas),
        }

    result = {
        "status": "completed_exploratory_development_only",
        "data_scope": {"split": "dev", "rows": len(rows), "families": families,
                       "cohorts": {c: sum(r["cohort"] == c for r in rows) for c in ("v4", "v5")}},
        "selection_caveat": "Development data informed A4 selection; all current holdouts have already been opened. No confirmatory claim.",
        "provenance": {"a4_policy_sha256": policy_digest,
                       "a4_evaluator_sha256": a4.prior.digest(Path(a4.__file__)),
                       "a4_refit_sha256": a4.prior.digest(OUT / "A4" / "refit.json"),
                       "a4_graph_checkpoint_sha256": a4.prior.digest(OUT / "A4" / "all-dev-graph.pt")},
        "protocol": {"architecture": "GATv2", "feature_builder": "scripts/train_a4.py::frame",
                     "depths": DEPTHS, "modes": MODES, "seeds": SEEDS,
                     "epochs": EPOCHS, "optimizer": "AdamW", "learning_rate": 0.012,
                     "family_holdout": "LOFO", "metric": "root Hit@1",
                     "ci": "family-cluster bootstrap, 10000 draws"},
        "point": point,
        "paired_comparisons": comparisons,
        "completed_families": completed,
        "completed_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "not_run": ["GNN0", "GNN1", "GNN-P", "P0/P2/P3 re-selection", "GNN3"],
    }
    target_file = DEST / "gnn2_depth_results_reviewed.json"
    with target_file.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps({"saved": str(target_file), "point": point,
                      "paired_comparisons": comparisons}, indent=2), flush=True)


if __name__ == "__main__":
    main()
