"""Workbench development replay, verified against the published fold artifacts."""

from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math

import numpy as np
from scipy.special import expit, softmax
from logrca.prompt_d import ROOT, FREEZE, config, impact_rows, paths, engine, roles


RUN = FREEZE.parent
FUSION = ROOT / "experiments/logrca-fusion-dense-20261209"
BASE = ROOT / "experiments/logrca-base-dense-20261209"
FIXTURES = ROOT / "web/logrca-v3/prompt-d-fixtures"
SPLITS = ROOT / "runs/rcaeval-v2/gnn12-phaseA/SPLITS.json"
MODELS = ("P1", "P3", "P0", "G2")


@lru_cache(maxsize=48)
def verified(path):
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    expected = path.with_suffix(".sha256").read_text(encoding="utf-8-sig").split()[0]
    if actual.lower() != expected.lower():
        raise ValueError(f"Invalid SHA-256 for {path.name}")
    return json.loads(raw)


def folds():
    return json.loads(SPLITS.read_bytes())["folds"]


def triplet(task, fold, seed):
    suffix = f"rcaeval-{task}-{fold['axis']}-{fold['outer']}-{seed}.json"
    cal = verified(RUN / f"CAL-{suffix}")
    fusion_path = FUSION / f"FUSION-{suffix}"
    base_path = BASE / f"BASE-{suffix}"
    f = verified(fusion_path)
    b = verified(base_path)
    for path, expected in [(fusion_path, cal["fusion_sha256"]), (base_path, cal["base_sha256"])]:
        if (
            path.with_suffix(".sha256").read_text(encoding="utf-8-sig").split()[0].lower()
            != expected.lower()
        ):
            raise ValueError("Calibration source hash differs")
    if (
        set(b["fit"]) != set(fold["fit"])
        or set(b["val"]) != set(fold["val"])
        or b["keys"] != f["keys"]
    ):
        raise ValueError("Stored prediction split differs")
    return cal, f, b


def threshold_accept(c, confidence):
    return c["threshold"] is not None and confidence >= c["threshold"]


def confidence_by_case(task, c, f):
    res = defaultdict(list)
    for key, logit in zip(f["keys"], f["logits"]["P1/real"], strict=True):
        if task == "fault":
            p = float(expit(logit / c["T"]))
            res[key[0]].append(max(p, 1 - p))
        else:
            res[key].append(float(softmax(np.asarray(logit) / c["T"]).max()))
    return {key: min(x) for key, x in res.items()}


def selfcheck():
    """Recompute CAL probabilities and aggregate against published CAL rows."""
    verified_config = config()
    rows = []
    unique = defaultdict(set)
    for fold in folds():
        for seed in (1305, 1306, 1307):
            for task in ("fault", "root"):
                c, f, _ = triplet(task, fold, seed)
                values = confidence_by_case(task, c, f)
                locked = c["val_cases"]
                if set(locked) != set(values) or set(values) & set(fold["fit"]):
                    raise ValueError("Development predictions are not held out")
                if not all(math.isclose(p, locked[k][0], abs_tol=1e-10) for k, p in values.items()):
                    raise ValueError("Stored calibration differs")
                accepted = [k for k, p in values.items() if threshold_accept(c, p)]
                correct = sum(locked[k][1] for k in accepted)
                if (len(values), len(accepted), correct) != (
                    c["val"]["n"],
                    c["val"]["accepted"],
                    c["val"]["correct"],
                ):
                    raise ValueError("Published counts differ")
                unique[task].update(values)
                rows.append(
                    dict(
                        task=task,
                        axis=fold["axis"],
                        fold=fold["outer"],
                        seed=seed,
                        n=len(values),
                        accepted=len(accepted),
                        correct=correct,
                    )
                )
    totals = {}
    for task in ("fault", "root"):
        totals[task] = {}
        for axis in ("fault_type", "system"):
            vals = []
            for seed in (1305, 1306, 1307):
                z = [
                    r for r in rows if r["axis"] == axis and r["task"] == task and r["seed"] == seed
                ]
                vals.append(
                    [
                        sum(r["correct"] for r in z) / sum(r["accepted"] for r in z),
                        sum(r["accepted"] for r in z) / sum(r["n"] for r in z),
                    ]
                )
            totals[task][axis] = np.mean(vals, axis=0).tolist()
    return dict(
        rows=rows,
        unique={k: len(v) for k, v in unique.items()},
        totals=totals,
        method="verified outer-fold logits; no refit",
    )


def sample(model="P1", edge="normal"):
    if model not in MODELS or edge not in ("normal", "removed", "shuffled"):
        raise ValueError("Invalid model or edge selection")
    doc = json.loads((FIXTURES / "g2-answer.json").read_bytes())
    case = doc["case"]
    eligible = [f for f in folds() if case in f["val"] and case not in f["fit"]]
    if not eligible:
        raise ValueError("No outer-fold cross-validation prediction for the selected case")
    fold = next((f for f in eligible if f["axis"] == "system"), eligible[0])
    c, f, b = triplet("root", fold, 1305)
    cf, ff, _ = triplet("fault", fold, 1305)
    idx = f["keys"].index(case)
    variant = {"normal": "real", "removed": "no_edge", "shuffled": "shuffled"}[edge]
    calibrated = model == "P1" and edge == "normal"

    def standardized(name):
        v = np.array(b["logits"][name][idx], dtype=float)
        return (v - v.mean()) / (v.std() if v.std() > 1e-8 else 1.0)

    if model == "G2":
        if edge != "normal":
            raise ValueError("G2 comparison has archived weights for normal edges only")
        gated = verified(
            ROOT
            / f"experiments/logrca-gated-20261209/GATED-rcaeval-root-{fold['axis']}-{fold['outer']}-1305.json"
        )
        j = gated["keys"].index(case)
        weights = np.array(gated["variants"]["real"]["G2"]["weights"][j], dtype=float)
        values = np.sum(
            weights * np.column_stack([standardized("GATv2_FULL"), standardized("RF_full")]), axis=1
        )
    elif model == "P0":
        values = b["logits"]["GATv2_FULL"][idx]
    else:
        values = f["logits"][f"{'P1' if model == 'P1' else 'P3-dense'}/{variant}"][idx]
    raw = np.asarray(values, dtype=float)
    rank = np.argsort(-raw, kind="stable")[:5]
    probability = softmax(raw / c["T"]) if calibrated else None
    confidence = float(probability[rank[0]]) if calibrated else None
    root = (
        int(rank[0])
        if calibrated and threshold_accept(c, confidence) and (raw == raw.max()).sum() == 1
        else None
    )
    root_rows = [
        dict(
            node=int(i),
            score=float(raw[i]),
            confidence=float(probability[i]) if calibrated else None,
        )
        for i in rank
    ]
    if model == "P1":
        weights = f["weights"][f"P1/{variant}"]["values"]
        components = {
            k: standardized(k) * weight for k, weight in weights.items() if k in b["logits"]
        }
        for rr in root_rows:
            rr["contributions"] = {k: float(v[rr["node"]]) for k, v in components.items()}
    score = [
        (key[1], float(expit(v / cf["T"])))
        for key, v in zip(ff["keys"], ff["logits"]["P1/real"], strict=True)
        if key[0] == case
    ]
    score.sort()
    fault_conf = min(max(p, 1 - p) for _, p in score)
    t1 = dict(
        method="P1",
        confidence=fault_conf,
        windows=[p >= 0.5 for _, p in score],
        probabilities=[p for _, p in score],
        abstain=not threshold_accept(cf, fault_conf),
    )
    tp_cfg = next(
        (
            r
            for r in verified(RUN / "IMPACT_PAIR_CALIBRATION.json")["records"]
            if (r["axis"], r["outer"], r["seed"]) == (fold["axis"], fold["outer"], 1305)
        ),
        None,
    )
    z = np.asarray(doc["max_z"])
    impact = {"method": "max_z", "rows": [], "status": "missing_telemetry"}
    if tp_cfg:
        # Use the fold-specific decision offset archived by Prompt C.
        ci, _, _ = triplet("impact", fold, 1305)
        cfg = dict(temperature=tp_cfg["temperature"], threshold=tp_cfg["threshold"])
        impact = dict(
            method="max_z",
            rows=impact_rows(np.repeat((z - ci["offset"])[:, None], 3, axis=1), z, cfg),
        )
    edges = doc["edges"]
    if edge == "removed":
        edges = []
    elif edge == "shuffled":
        # Historical rewired scores did not archive the displayed adjacency.
        edges = []

    engine()
    result = dict(
        case=case,
        names=doc["names"],
        edges=edges,
        edge_source="documented",
        edge_control=edge,
        method="p1" if calibrated else model,
        provenance=dict(
            scope="development",
            axis=fold["axis"],
            fold=fold["outer"],
            seed=1305,
            mode="cross-validation replay",
        ),
        stages=dict(
            role=roles(config(), doc["names"], {}),
            fault=t1,
            impact=impact,
            root=dict(
                method=model,
                root=root,
                abstain=root is None,
                confidence=confidence,
                ranking=root_rows,
            ),
        ),
        paths=paths(edges, root, impact["rows"]),
    )
    from logrca.prompt_g2 import classify_family, recommend_snapshot

    stored = FIXTURES / "d4-telemetry.json"
    if stored.exists():
        trace = json.loads(stored.read_bytes())
        if trace["case"] == case:
            result["telemetry"] = trace["series"]
    result["recommendation"] = recommend_snapshot(result, doc)
    family = classify_family(result, doc)
    if family and family["provenance"] == f"{fold['axis']}/{fold['outer']}, seed 1305":
        result["recommendation"]["fault_family"] = family
        result["recommendation"]["certainty"] = family["certainty"]
    return result
