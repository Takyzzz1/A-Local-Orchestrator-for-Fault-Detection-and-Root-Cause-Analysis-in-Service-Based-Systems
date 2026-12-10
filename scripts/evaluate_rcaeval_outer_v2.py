"""Run one registered RCAEval outer-CV replay, with prediction before scoring."""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import replay_rcaeval_blind_dev as blind
from replay_rcaeval_blind_dev import BASE, OUT, PHASE, SOURCE, frozen, phase
from prepare_rcaeval_phase1 import canonical, opaque


MANIFEST = OUT / "FROZEN_PIPELINE_v2.json"
PROTOCOL = OUT / "PROTOCOL_v2.md"
PRED = OUT / "CV_PREDICTIONS_v2.jsonl"
MARKER = OUT / "CV_STARTED_v2.json"
LABEL_MARKER = OUT / "CV_LABEL_JOIN_v2.json"
METHODS = (*blind.METHODS, "random_expected")


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def fold_members(seal):
    members = defaultdict(set)
    for row in blind.rows(phase.pilot.common.verified(SOURCE, seal, "FOLDS.csv")):
        if row["partition"] == "holdout":
            members[(row["axis"], row["family"])].add(row["case"])
    splits = blind.read(PHASE / "SPLITS.json")["folds"]
    wanted = set.union(*members.values())
    if len(members) != 14 or len(wanted) != 735:
        raise ValueError("Unexpected outer membership")
    for axis in ("system", "fault_type"):
        if sum(len(cases) for (kind, _), cases in members.items() if kind == axis) != len(wanted):
            raise ValueError("Duplicate or missing cases on axis")
        if set.union(*(c for (a, _), c in members.items() if a == axis)) != wanted:
            raise ValueError("Incomplete axis")
    for fold in splits:
        held = members[fold["axis"], fold["outer"]]
        if not held or phase.scope(fold) != wanted - held:
            raise ValueError("Mismatch between frozen fit complement and held cases")
    return members, wanted


def register():
    gate = OUT / "REFIT_DEV_CHECK.json"
    if not blind.read(gate)["passed"]:
        raise ValueError("Dev gate did not pass")
    old = PHASE / "FROZEN_PIPELINE.json"
    if blind.digest(old) != old.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Old manifest checksum mismatch")
    files = blind.read(old)["files"]
    files.update({p.as_posix(): blind.digest(p) for p in (
        old, old.with_suffix(".sha256"), PHASE / "HOLDOUT_PROTOCOL_ADDENDUM.md",
        PHASE / "HOLDOUT_PROTOCOL_ADDENDUM.sha256", gate, OUT / "REFIT_DEV_PREDICTIONS.sha256",
        OUT / "REFIT_DEV_PREDICTIONS.jsonl", PHASE / "GNN2_BASELINES.csv",
        PHASE / "GNN2_PHASEB.csv", PHASE / "GNN1_PLACEBO.csv", PHASE / "RF_RANKINGS.csv",
        BASE / "lofo-registration" / "INPUTS_SHA256.json", PROTOCOL,
        Path("scripts/evaluate_rcaeval_outer_v2.py"), Path("scripts/replay_rcaeval_blind_dev.py"),
        Path("scripts/validate_rcaeval_blind_dev.py"))})
    for name, expected in files.items():
        if blind.digest(Path(name)) != expected:
            raise ValueError(f"Changed dependency: {name}")
    save(MANIFEST, dict(protocol="outer CV, selected on the same data", seed=1305,
                        models="Existing 70 immutable fitted models, one set per outer",
                        fitted_models=70, files=files))
    MANIFEST.with_suffix(".sha256").write_text(blind.digest(MANIFEST) + "\n", encoding="ascii")


def gnn1_inputs(case, observation, pseudonym_key, seal):
    view = blind.read(phase.pilot.common.verified(SOURCE, seal, f"gnn1-inputs/{case}.json"))
    ids = [n["id"] for n in view["nodes"]]
    graph = blind.read(phase.pilot.common.verified(SOURCE, seal, f"graphs/{case}.json"))
    lookup = {node: i for i, node in enumerate(ids)}
    edges = sorted({(lookup[u], lookup[v]) for u, v, *_ in graph["edges"]})
    anchor = np.asarray([node["anchor"] for node in view["nodes"]], dtype=float)

    def vector(frames):
        if not np.isfinite(frames).any(axis=(0, 2)).all():
            return None
        return phase.pilot.diagnostic_features((case, 0, edges, anchor, frames, None), "GNN1")[0][0]

    real = [vector(np.asarray([n["values"]["30"][slot] for n in view["nodes"]], dtype=float))
            for slot in (0, 1)]
    placebo = []
    for start in (-60, 0):
        metric = phase.z_by_channel(observation.metrics, observation.injection - 120,
                                    observation.system, 30, start)
        by_id = {opaque(pseudonym_key, f"{case}:{name}"): frames for name, frames in metric.items()}
        placebo.append(vector(np.minimum([by_id.get(node, np.full((2, 7), np.nan))
                                          for node in ids], 30)))
    return real, placebo


def predict():
    import subprocess

    phase.pilot.check_resources(BASE)
    if blind.digest(MANIFEST) != MANIFEST.with_suffix(".sha256").read_text().strip():
        raise ValueError("V2 manifest checksum mismatch")
    lock = blind.read(MANIFEST)
    for name, expected in lock["files"].items():
        if blind.digest(Path(name)) != expected:
            raise ValueError(f"Changed frozen artifact: {name}")
    for name in (MANIFEST, MANIFEST.with_suffix(".sha256"), PROTOCOL,
                 Path("scripts/evaluate_rcaeval_outer_v2.py")):
        committed = subprocess.check_output(["git", "show", f"HEAD:{name.as_posix()}"])
        if committed != name.read_bytes():
            raise ValueError(f"Registration must be committed before evaluation: {name}")
    seal = phase.pilot.common.manifest(SOURCE)
    members, wanted = fold_members(seal)
    key = phase.pilot.common.verified(SOURCE, seal, "scorer-key").read_bytes()
    observations = blind.observation_index(key, wanted)
    registered = blind.read(BASE / "lofo-registration" / "INPUTS_SHA256.json")
    for observation in observations.values():
        relative = observation.metrics.relative_to(BASE).as_posix()
        if blind.digest(observation.metrics) != registered[relative]:
            raise ValueError(f"Changed metric data: {relative}")
    cutoff = defaultdict(list)
    for row in blind.rows(phase.pilot.common.verified(SOURCE, seal, "CUTOFF_AUDIT.csv")):
        cutoff[row["case"]].append(row)
    if PRED.exists() or LABEL_MARKER.exists():
        raise ValueError("Evaluation output already exists")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    save(MARKER, dict(utc=datetime.now(timezone.utc).isoformat(), commit=commit,
                      manifest_sha256=blind.digest(MANIFEST), axes=["system", "fault_type"], cases=735))
    cache = {}
    with PRED.open("x", encoding="utf-8") as stream:
        for (axis, outer), cases in sorted(members.items()):
            models = PHASE / "frozen-pipeline" / "models" / f"{axis}-{outer}"
            for case in sorted(cases):
                if case not in cache:
                    phase.pilot.check_resources(BASE)
                    ids, features = blind.build_inputs(case, observations[case], key, seal, cutoff[case])
                    real, placebo = gnn1_inputs(case, observations[case], key, seal)
                    cache[case] = ids, features, real, placebo
                ids, features, real, placebo = cache[case]
                scores = {method: frozen.rank(models, method, case=case, **features).tolist()
                          for method in METHODS}

                def detect(pair):
                    return None if any(x is None for x in pair) else frozen.detect(models, pair).tolist()

                stream.write(json.dumps(dict(axis=axis, outer=outer, case=case, ids=ids, scores=scores,
                                             real=detect(real), placebo=detect(placebo)), allow_nan=False) + "\n")
            print(f"{axis}/{outer}: {len(cases)} outer cases", flush=True)
    PRED.with_suffix(".sha256").write_text(blind.digest(PRED) + "\n", encoding="ascii")


def rank_metrics(score, target):
    return np.asarray(phase.ranks(np.asarray(score), target))


def binary_metrics(pairs, weights, placebo):
    keep = np.asarray([p is not None for p in pairs])
    if not keep.any():
        return np.full((len(weights), 2), np.nan)
    scores = np.asarray([p for p in pairs if p is not None])
    w = weights[:, keep]
    distinct = np.unique(scores)
    neg = np.zeros((len(scores), len(distinct)))
    pos = np.zeros_like(neg)
    idx = np.arange(len(scores))
    neg[idx, np.searchsorted(distinct, scores[:, 0])] = 1
    pos[idx, np.searchsorted(distinct, scores[:, 1])] = 1
    a, b = w @ neg, w @ pos
    count = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (b * (a.cumsum(axis=1) - .5 * a)).sum(axis=1) / count**2
        tails = (scores >= .5).mean(axis=1) if placebo else scores[:, 0] >= .5
        far = (w @ tails) / count
    return np.column_stack((auc, far))


def summarize(items):
    groups = sorted({tuple(item["group"]) for item in items})
    group_indices = {g: i for i, g in enumerate(groups)}
    index = [group_indices[tuple(item["group"])] for item in items]
    rng = np.random.default_rng(1305)
    boot = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), 10000)
    weights = np.vstack((np.ones(len(items)), boot[:, index])).astype(float)

    def moments(samples):
        return [dict(value=float(col[0]), ci95=np.nanpercentile(col[1:], [2.5, 97.5]).tolist())
                if np.isfinite(col[0]) else dict(value=None, ci95=None) for col in samples.T]

    valid = np.asarray([item["rank"] is not None for item in items])
    result = dict(cases=len(items), groups=len(groups), ranking_cases=int(valid.sum()),
                  real_cases=sum(x["real"] is not None for x in items),
                  placebo_cases=sum(x["placebo"] is not None for x in items),
                  real=moments(binary_metrics([x["real"] for x in items], weights, False)),
                  placebo=moments(binary_metrics([x["placebo"] for x in items], weights, True)))
    if not valid.any():
        return result
    w = weights[:, valid]
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = {m: (w @ np.asarray([x["rank"][m] for x in items if x["rank"] is not None]))
                / w.sum(axis=1, keepdims=True) for m in METHODS}
    result["ranking"] = {method: moments(values) for method, values in vals.items()}
    result["delta_vs_rf"] = {method: moments(values - vals["RF_full"])
                             for method, values in vals.items() if method != "RF_full"}
    return result


def score():
    import hashlib
    import hmac

    if blind.digest(PRED) != PRED.with_suffix(".sha256").read_text().strip():
        raise ValueError("Prediction lock mismatch")
    seal = phase.pilot.common.manifest(SOURCE)
    members, wanted = fold_members(seal)
    with PRED.open(encoding="utf-8") as stream:
        predictions = [json.loads(line) for line in stream]
    expected = {(a, f, c) for (a, f), cases in members.items() for c in cases}
    actual = {(r["axis"], r["outer"], r["case"]) for r in predictions}
    if actual != expected or len(predictions) != len(expected):
        raise ValueError("Predictions missing or duplicated")
    for row in predictions:
        n = len(row["ids"])
        if not n or len(set(row["ids"])) != n or set(row["scores"]) != set(METHODS):
            raise ValueError("Invalid prediction schema")
        if any(len(scores) != n or not np.isfinite(scores).all() for scores in row["scores"].values()):
            raise ValueError("Invalid candidate score vector")
        if any(pair is not None and (len(pair) != 2 or not np.isfinite(pair).all())
               for pair in (row["real"], row["placebo"])):
            raise ValueError("Invalid detection probabilities")
    started = blind.read(MARKER)
    if started["manifest_sha256"] != blind.digest(MANIFEST):
        raise ValueError("Changed evaluation registration")
    save(LABEL_MARKER, dict(**started, prediction_sha256=blind.digest(PRED),
                            label_join_utc=datetime.now(timezone.utc).isoformat(),
                            label_source="previously used benchmark validation metadata; sealed label files untouched"))
    key = phase.pilot.common.verified(SOURCE, seal, "scorer-key").read_bytes()
    targets = {}
    for path in sorted(BASE.glob("parquet-*/validation.json")):
        for row in blind.read(path)["cases"]:
            case = opaque(key, row["case_id"])
            root = canonical(row["system"], row["root_service"])
            targets[case] = ((row["system"], row["fault_type"], root), opaque(key, f"{case}:{root}"))
    if set(targets) != wanted or any(not all(group) or not root for group, root in targets.values()):
        raise ValueError("Missing benchmark label")
    slices = defaultdict(list)
    for item in predictions:
        case, axis, outer = (item[k] for k in ("case", "axis", "outer"))
        group, root = targets[case]
        target = item["ids"].index(root) if root in item["ids"] else None
        rank = None if target is None else {m: rank_metrics(p, target).tolist() for m, p in item["scores"].items()}
        real = item["real"]
        if real is not None and hmac.digest(key, case.encode(), hashlib.sha256)[0] % 2:
            real = real[::-1]
        record = dict(group=group, rank=rank, real=real, placebo=item["placebo"])
        for key_slice in ((axis, "pooled", "all"), (axis, "pooled", group[0]),
                          (axis, outer, "all"), (axis, outer, group[0])):
            slices[key_slice].append(record)
    result = []
    for (axis, fold, system), items in sorted(slices.items()):
        phase.pilot.check_resources(BASE)
        result.append(dict(axis=axis, fold=fold, system=system, **summarize(items)))
        print(f"Scored {axis}/{fold}/{system}", flush=True)
    save(OUT / "CV_METRICS_v2.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "predict", "score"))
    {"register": register, "predict": predict, "score": score}[parser.parse_args().stage]()
