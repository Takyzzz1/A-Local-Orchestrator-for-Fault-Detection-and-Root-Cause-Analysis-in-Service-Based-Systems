"""Controlled Phase 4X GATv2 feature rounds on 26R development."""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from evaluate_cohort_26r import cutoff_row, interval, sha, splits, threshold
from evaluate_cohort_gatv2 import FAR, SEEDS, fit_predict, read_26r, save
from initialize_cohort_26r import RUN, row_key
from logrca.training.gnn1_dynamic_entity import EntityFrame
from train_gnn0_dkg_telemetry_adapter import FEATURES

MODES = ("graph", "edge_free", "shuffled")
BASE = RUN / "phase3c/26r-lofo"
LIVE_CHANNELS = [i for i, name in enumerate(FEATURES) if name not in {"rss_bytes", "cpu_ticks"}]


def features(row, history, change):
    prior = defaultdict(list)
    output = []
    for wi, (window, frame) in enumerate(zip(cutoff_row(row)["windows"], history)):
        values, masks = frame.node_features.chunk(2, dim=1)
        if change == "drop_missing":
            x = torch.cat((values[:, LIVE_CHANNELS], masks[:, LIVE_CHANNELS]), dim=1)
        else:
            extra_values = []
            extra_masks = []
            for index, (uid, entry) in enumerate(window["telemetry_by_entity"].items()):
                v = []
                m = []
                for channel in LIVE_CHANNELS:
                    value, measured = float(values[index, channel]), bool(masks[index, channel])
                    past = prior[uid, channel]
                    stamp = entry["observed_at"]
                    usable = measured and bool(past) and past[-1][0] < stamp
                    earlier = [item[1] for item in past]
                    if change == "causal_center":
                        v.append(value - np.mean(earlier) if usable else 0.)
                        m.append(usable)
                    else:
                        delta = value - past[-1][1] if usable else 0.
                        v.extend((delta, delta / (stamp - past[-1][0]) if usable else 0.,
                                  np.var([*earlier, value]) if usable else 0.))
                        m.extend((usable,) * 3)
                    if measured and (not past or past[-1][0] < stamp):
                        past.append((stamp, value))
                extra_values.append(v)
                extra_masks.append(m)
            v0, m0 = torch.tensor(extra_values, dtype=torch.float32), torch.tensor(extra_masks, dtype=torch.float32)
            x = torch.cat((values, v0, masks, m0), dim=1)
        output.append(EntityFrame(x, frame.edge_index, frame.target_rows))
    return tuple(output)


def acceptance(truth, old, predicted, families, task):
    def metric(values, indexes):
        labels = truth[indexes]
        if task == "kind":
            return float(np.mean(labels == values[indexes]))
        return roc_auc_score(labels, values[indexes]) if len(np.unique(labels)) == 2 else np.nan

    idx = np.arange(len(truth))
    baseline = {mode: metric(old[mode], idx) for mode in MODES}
    score = {mode: metric(predicted[mode], idx) for mode in MODES}
    gain = {mode: score[mode] - baseline[mode] for mode in MODES}
    blocks = [np.flatnonzero(families == name) for name in sorted(set(families))]
    rng = np.random.default_rng(1305)
    draws = []
    for _ in range(2000):
        sample = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        draws.append(metric(predicted["graph"], sample) - metric(old["graph"], sample))
    ci = interval(draws)
    removed = 1 - max(gain["edge_free"], gain["shuffled"], 0) / gain["graph"] if gain["graph"] > 0 else None
    passed = ci["ci95"][0] > 0 and removed is not None and removed >= .5
    return {"baseline": baseline, "candidate": score, "paired_delta": ci, "gain_by_mode": gain,
            "fraction_of_gain_removed_by_both_controls": removed, "diagnostic_gate_passed": passed,
            "accepted": passed and task == "fault",
            "kind_note": "Raw kind accuracy is diagnostic. Hybrid acceptance requires valid resolver coverage." if task == "kind" else None}


def baseline_predictions(rows, classes, path):
    report = json.loads((path / "metrics.json").read_text())
    source = path / "oof.csv"
    if sha(source.read_bytes()) != report["oof_sha256"]:
        raise ValueError("Baseline OOF hash changed")
    with source.open(newline="") as stream:
        table = {row_key(row): row for row in csv.DictReader(stream)}
    return {
        "kind": {mode: np.array([classes.index(table[row_key(row)][f"{mode}_kind"]) for row in rows])
                 for mode in MODES},
        "fault": {mode: np.array([float(table[row_key(row)][f"{mode}_fault_logit"]) for row in rows])
                  for mode in MODES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("change", choices=("drop_missing", "causal_center", "dynamics"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = RUN / "phase4x" / args.change
    if out.exists():
        raise FileExistsError(out)
    histories, classes, kind, fault, families, keys, rows = read_26r()
    history = [features(row, frames, args.change) for row, frames in zip(rows, histories)]
    original = baseline_predictions(rows, classes, BASE)
    pred = {task: {mode: np.empty(len(rows)) for mode in MODES} for task in ("kind", "fault")}
    for fit, test, _ in splits(families, keys):
        for mode in MODES:
            training = [history[i] for i in fit]
            held = [history[i] for i in test]
            for task, label, n in (("kind", kind, len(classes)), ("fault", fault, 1)):
                scores = np.mean([fit_predict(training, label[fit], held, task, n, seed, mode)
                                  for seed in SEEDS], axis=0)
                pred[task][mode][test] = scores.argmax(1) if task == "kind" else scores[:, 0]
        print("completed", families[test[0]], flush=True)
    result = {task: acceptance(label, original[task], pred[task], families, task)
              for task, label in (("kind", kind), ("fault", fault))}
    out.mkdir(parents=True)
    with (out / "oof.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split","group_id","target_entity_id","prediction_time","family",
                         *(f"{mode}_{name}" for mode in MODES for name in ("kind", "fault_logit"))])
        for i, row in enumerate(rows):
            writer.writerow([*row_key(row),families[i],*(e for mode in MODES for e in
                (classes[int(pred["kind"][mode][i])], pred["fault"][mode][i]))])
    save(out / "metrics.json", {"graph_provenance": "tier-derived-from-verified-file", "change": args.change,
         "metrics": result, "oof_sha256": sha((out / "oof.csv").read_bytes()),
         "operating_points": "Not selected by these rounds. Run nested FAR calibration before any accepted configuration is frozen."})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
