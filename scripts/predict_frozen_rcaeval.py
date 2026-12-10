"""Inference for already-built anonymous RCAEval dev/holdout features.

This module does not read data, folds, or evaluation targets.
"""
from pathlib import Path

import joblib
import numpy as np
import torch

import run_rcaeval_phase_a_followup as a
from run_rcaeval_phase_b import shuffle


def detect(path, features):
    """Return positive-class RF probabilities for fixed GNN1 feature vectors."""
    model = joblib.load(Path(path) / "gnn1-rf.joblib")
    x = np.asarray(features)
    if x.ndim != 2 or x.shape[1] != model.n_features_in_:
        raise ValueError("GNN1 feature order or width differs from the freeze")
    return model.predict_proba(x)[:, 1]


def rank(path, method, *, case, edges, anchor, frames, static=None, uncapped=None):
    """Return one score per candidate in the supplied node order."""
    n = len(anchor)
    if not n or np.shape(anchor) != (n, 7) or np.shape(frames) != (n, 2, 7):
        raise ValueError("Invalid registered anchor/frame dimensions")
    if method == "random_expected":
        return np.zeros(n)
    if method == "max_robust_z_uncapped":
        if np.shape(uncapped) != (n, 2, 7):
            raise ValueError("The max-z baseline requires uncapped frames")
        return np.max(np.where(np.isfinite(uncapped), uncapped, -1), axis=(1, 2))
    path = Path(path)
    # Placeholder target only satisfies the pre-existing tensor container.
    # Neither transformation nor inference consumes its value.
    record = (case, 0, edges, anchor, frames, None)
    if method in ("RF_full", "MLP_edge_free"):
        base = a.pilot.diagnostic_features(record, "GNN2")[0]
        dynamic = np.column_stack((base[:, :21], base[:, -1]))
        if method == "MLP_edge_free":
            model = joblib.load(path / "gnn2-mlp-edge-free.joblib")
            return model.predict_proba(dynamic)[:, 1]
        if np.shape(static) != (n, len(a.STATIC)):
            raise ValueError("RF requires the locked static feature columns")
        model = joblib.load(path / "gnn2-rf-full.joblib")
        return model.predict_proba(np.column_stack((dynamic, static)))[:, 1]
    if method not in ("GATv2_real", "GATv2_shuffled"):
        raise ValueError("Unknown frozen method")
    condition = "real" if method == "GATv2_real" else "shuffled"
    if condition == "shuffled":
        record = (case, 0, shuffle(edges, a.SEED + int(case[:8], 16))[0], anchor, frames, None)
    tensors = a.full.assemble([record], "graph", a.SEED, "GNN2")
    batch = next(a.full.minibatches(tensors, range(1)))
    config = a.full.GRID[0]
    model = a.full.ResidualRanker("GNN2", "flat", 2, 2, config[1], config[2])
    state = torch.load(path / f"gnn2-gatv2-{condition}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    torch.set_num_threads(1)
    with torch.no_grad():
        return model(batch).numpy()
