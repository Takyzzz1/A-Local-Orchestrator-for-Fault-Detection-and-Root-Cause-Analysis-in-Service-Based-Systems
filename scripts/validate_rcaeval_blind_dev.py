"""Refit Phase A estimators on the original fit partitions and replay blind dev."""
import csv
import json
from collections import defaultdict

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import replay_rcaeval_blind_dev as blind
from replay_rcaeval_blind_dev import BASE, OUT, PHASE, SOURCE, phase
from prepare_rcaeval_phase1 import canonical, opaque


def known_roots(key):
    return {opaque(key, entry["case_id"]): canonical(entry["system"], entry["root_service"])
            for file in sorted(BASE.glob("parquet-*/validation.json"))
            for entry in blind.read(file)["cases"]}


def main():
    phase.pilot.check_resources(BASE)
    folds = blind.read(PHASE / "SPLITS.json")["folds"]
    wanted = {case for fold in folds for side in ("fit", "val") for case in fold[side]}
    seal = phase.pilot.common.manifest(SOURCE)
    key = phase.pilot.common.verified(SOURCE, seal, "scorer-key").read_bytes()
    observations = blind.observation_index(key, wanted)
    cutoff = defaultdict(list)
    for row in blind.rows(phase.pilot.common.verified(SOURCE, seal, "CUTOFF_AUDIT.csv")):
        cutoff[row["case"]].append(row)
    roots = known_roots(key)
    cache = {}
    pred = OUT / "REFIT_DEV_PREDICTIONS.jsonl"
    with pred.open("x", encoding="utf-8") as stream:
        for fold in folds:
            fit, val = fold["fit"], fold["val"]
            assert not (set(fit) & set(val))
            for case in fit + val:
                if case not in cache:
                    phase.pilot.check_resources(BASE)
                    ids, inputs = blind.build_inputs(case, observations[case], key, seal, cutoff[case])
                    base = phase.pilot.diagnostic_features(
                        (case, 0, inputs["edges"], inputs["anchor"], inputs["frames"], None), "GNN2")[0]
                    dynamic = np.column_stack((base[:, :21], base[:, -1]))
                    cache[case] = (ids, dynamic, np.column_stack((dynamic, inputs["static"])))
            targets = np.concatenate([np.asarray(cache[c][0]) == opaque(key, f"{c}:{roots[c]}") for c in fit])
            assert targets.sum() == len(fit)
            models = (phase.model(), make_pipeline(StandardScaler(), MLPClassifier(
                      hidden_layer_sizes=(12,), max_iter=200, random_state=phase.SEED)))
            lengths = np.cumsum([len(cache[c][0]) for c in val])[:-1]
            scores = []
            for column, model in enumerate(models, 1):
                # Cache column 2 contains RF features. Cache column 1 contains MLP features.
                index = 3 - column
                model.fit(np.concatenate([cache[c][index] for c in fit]), targets)
                values = model.predict_proba(np.concatenate([cache[c][index] for c in val]))[:, 1]
                scores.append(np.split(values, lengths))
            for case, rf, mlp in zip(val, *scores, strict=True):
                stream.write(json.dumps(dict(axis=fold["axis"], outer=fold["outer"], case=case,
                    ids=cache[case][0], RF_full=rf.tolist(), MLP_edge_free=mlp.tolist())) + "\n")
            print(f'{fold["axis"]}/{fold["outer"]}: fit {len(fit)}, val {len(val)}', flush=True)
    checksum = blind.digest(pred)
    pred.with_suffix(".sha256").write_text(checksum + "\n", encoding="ascii")
    score(pred, checksum)


def score(pred, checksum):
    if blind.digest(pred) != checksum:
        raise ValueError("Prediction checksum changed")
    historic = defaultdict(dict)
    for row in blind.rows(PHASE / "RF_RANKINGS.csv"):
        historic[(row["axis"], row["outer"], row["case"])][int(row["node_index"])] = row
    baseline = {(r["axis"], r["outer"], r["method"]): r for r in blind.rows(PHASE / "GNN2_BASELINES.csv")
                if r["system"] == "all" and r["method"] in ("RF_full", "MLP_edge_free")}
    metrics = defaultdict(list)
    changes = []
    with pred.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            axis, outer, case = (row[k] for k in ("axis", "outer", "case"))
            old = historic.pop((axis, outer, case))
            assert set(old) == set(range(len(row["ids"])))
            target, = (i for i, r in old.items() if r["is_root"] == "1")
            for method in ("RF_full", "MLP_edge_free"):
                values = np.asarray(row[method])
                metrics[(axis, outer, method)].append(phase.ranks(values, target))
            new = np.argsort(-np.asarray(row["RF_full"]), kind="stable").tolist()
            previous = sorted(old, key=lambda i: int(old[i]["rank"]))
            if new != previous:
                changes.append(dict(axis=axis, outer=outer, case=case, old=previous, new=new))
    assert not historic
    folds = []
    for (axis, outer, method), values in sorted(metrics.items()):
        actual = np.mean(values, axis=0)
        expected = [float(baseline[(axis, outer, method)][k]) for k in ("hit_at_1", "hit_at_3", "mrr")]
        folds.append(dict(axis=axis, outer=outer, method=method, cases=len(values), metrics=actual.tolist(),
                          historical=expected, difference=(actual - expected).tolist()))
    hit = float(np.mean([f["metrics"][0] for f in folds if f["method"] == "RF_full"]))
    mlp_ok = all(np.allclose(f["metrics"], f["historical"], rtol=0, atol=1e-12)
                 for f in folds if f["method"] == "MLP_edge_free")
    result = dict(passed=not changes and abs(hit - .8392) <= .001 and mlp_ok, rf_hit1=hit,
                  mlp_all_fold_metrics_match=mlp_ok, rf_ranking_changes=changes, folds=folds)
    with (OUT / "REFIT_DEV_CHECK.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print({k: v for k, v in result.items() if k != "folds"}, flush=True)
    if not result["passed"]:
        raise SystemExit("Dev reproduction gate did not pass")


if __name__ == "__main__":
    main()
