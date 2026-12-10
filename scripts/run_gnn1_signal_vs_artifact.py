"""Train matched proxy detector ablations and evaluate frozen Validation slices."""
import argparse
import json
from dataclasses import replace

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from evaluate_gnn1_common_direct_metrics import CASCADE, DATASET, ROOT, sha
from audit_gnn1_missingness_and_fold_agreement import CONTEXT_GROUPS, PRE_FEATURES
from train_gnn2_dkg_26_proxy import build_gnn1_data, load_gnn0_class_scores
from logrca.training.gnn1_dynamic_entity import DynamicEntityAnomalyModel, EntityFrame

SEEDS = (1305, 1306, 1307)
RATES = (0.01, 0.025)


def threshold(y, score, rate):
    normal = np.sort(score[y == 0])[::-1]
    allowed = int(rate * len(normal))
    return float(np.nextafter(normal[allowed], np.inf))


def batch(histories):
    frames = []
    for window in zip(*histories, strict=True):
        offsets = np.cumsum([0] + [len(frame.node_features) for frame in window[:-1]])
        frames.append(EntityFrame(
            torch.cat([frame.node_features for frame in window]),
            torch.cat([frame.edge_index + int(offset) for frame, offset in zip(window, offsets)], dim=1),
            torch.cat([frame.target_rows + int(offset) for frame, offset in zip(window, offsets)]),
        ))
    return frames


def predict(model, histories, ids):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(batch([histories[i] for i in ids[j:j+32]])).sigmoid().numpy()
                               for j in range(0, len(ids), 32)]).astype(float)


def fit(histories, y, ids, seed):
    torch.manual_seed(seed)
    model = DynamicEntityAnomalyModel(histories[0][0].node_features.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = np.random.default_rng(seed)
    for _ in range(4):
        model.train()
        order = rng.permutation(ids)
        for j in range(0, len(order), 16):
            ix = order[j:j+16]
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(batch([histories[i] for i in ix])), torch.tensor(y[ix], dtype=torch.float32))
            loss.backward()
            optimizer.step()
    return model


def features(row):
    windows = row["windows"]
    c = [w["cutoff"] for w in windows]
    entities = [w["telemetry_by_entity"] for w in windows]
    values = [v for e in entities for t in e.values() for v in t["feature_values"].values()]
    lags = [cutoff-t["observed_at"] for cutoff, e in zip(c, entities) for t in e.values()]
    return [row["prediction_time"]-c[-1], c[1]-c[0], c[2]-c[1],
            *map(len, entities), len(values), np.mean(values) if values else 0,
            max(values, default=0), np.mean(lags) if lags else 0]


def metrics(y, p, cuts):
    pos = y == 1
    if not pos.any() or pos.all():
        return None
    return [average_precision_score(y, p), roc_auc_score(y, p),
            *[(p[pos] >= t).mean() for t in cuts],
            *[(p[~pos] >= t).mean() for t in cuts]]


def summarize(y, predictions, slices, groups, bundles):
    names = ("ap", "auc", "recall_far_1pct", "recall_far_2_5pct", "realized_far_1pct", "realized_far_2_5pct")
    output = {}
    for name, ids in slices.items():
        points = np.array([metrics(y[ids], p[ids], cuts) for p, cuts in predictions])
        item = {"rows": len(ids), "faults": int(y[ids].sum()),
                "metrics": dict(zip(names, points.mean(axis=0).tolist()))}
        for unit, labels in (("group", groups), ("bundle", bundles)):
            buckets = [ids[labels[ids] == key] for key in np.unique(labels[ids])]
            rng = np.random.default_rng(931)
            values = []
            for _ in range(250):
                ix = np.concatenate([buckets[k] for k in rng.integers(len(buckets), size=len(buckets))])
                draws = [metrics(y[ix], p[ix], cuts) for p, cuts in predictions]
                if draws[0] is not None:
                    values.append(np.mean(draws, axis=0))
            item[unit+"_ci"] = {"clusters": len(buckets), "valid_draws": len(values),
                               "metrics": dict(zip(names, np.quantile(values, [.025, .975], axis=0).T.tolist()))
                               if len(buckets) > 1 and values else None}
        output[name] = item
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="gnn1-signal-vs-artifact-v1")
    args = parser.parse_args()
    out = DATASET / "runs" / args.output
    if out.exists() or out.parent != DATASET / "runs":
        raise ValueError("Choose a new run directory name")
    torch.set_num_threads(1)
    source = json.loads((DATASET / "report.json").read_bytes())
    lineage = json.loads((CASCADE / "report.json").read_bytes())
    classes = sorted(set(source["classes"]) - {"Host"})
    score_path = ROOT / lineage["gnn0_source"]["run"] / "gnn0-dkg-class-scores.csv"
    if sha(score_path) != lineage["gnn0_source"]["score_file_sha256"]:
        raise ValueError("GNN0 score checksum differs")
    scores, _, _ = load_gnn0_class_scores(score_path, classes, source["history_sha256"])
    data, _, approvals, _, _ = build_gnn1_data(DATASET, classes, class_scores=scores)
    train, val = data["train"], data["validation"]
    rows = [row for split in ("train", "validation") for row, _ in approvals if row["split"] == split]
    y = np.array([label for _, label, _ in train+val], dtype=int)
    groups = np.array([row["group_id"] for row in rows])
    bundles = np.array([row["source_bundle"] for row in rows])
    n = len(train)
    tr, va = np.arange(n), np.arange(n, len(rows))
    folds = list(GroupKFold(3).split(tr, y[tr], groups[tr]))
    full = [history for history, _, _ in train+val]
    base = len(source["model_feature_columns"])
    pre = base + len(PRE_FEATURES)
    starts = pre + np.cumsum([0]+[len(v) for v in CONTEXT_GROUPS.values()])
    context = np.array([any(bool((f.node_features[f.target_rows[0], starts[:-1]] < .5).any())
                            for f in h) for h in full])
    probe = np.array([all(any(f.node_features[f.target_rows[0], base+j] >= .5
                              for j, c in enumerate(PRE_FEATURES) if c.endswith("_observed"))
                          for f in h) for h in full])
    assert (int(context[va].sum()), int(probe[va].sum())) == (186, 60)
    slices = {"all": va, "context": va[context[va]], "no_context": va[~context[va]], "probe": va[probe[va]]}
    modes = {"full": full[0][0].node_features.shape[1],
             "without_six_context_sources": full[0][0].node_features.shape[1],
             "telemetry_only": pre}
    result = {}
    thresholds = {}
    for mode, width in modes.items():
        columns = list(range(width))
        if mode == "without_six_context_sources":
            columns = list(range(pre)) + list(range(starts[-1], width))
        histories = [tuple(replace(f, node_features=f.node_features[:, columns]) for f in h) for h in full]
        predictions = []
        for seed in SEEDS:
            oof = np.zeros(n)
            for fit_ids, held in folds:
                oof[held] = predict(fit(histories, y, fit_ids, seed), histories, held)
            cuts = [threshold(y[tr], oof, rate) for rate in RATES]
            p = np.zeros(len(y))
            p[va] = predict(fit(histories, y, tr, seed), histories, va)
            predictions.append((p, cuts))
            print(mode, seed, flush=True)
        thresholds[mode] = [cuts for _, cuts in predictions]
        result[mode] = summarize(y, predictions, slices, groups, bundles)
    x = np.asarray([features(row) for row in rows])
    predictions = []
    for seed in SEEDS:
        oof = np.zeros(n)
        for fit_ids, held in folds:
            model = RandomForestClassifier(300, min_samples_leaf=3, random_state=seed)
            oof[held] = model.fit(x[fit_ids], y[fit_ids]).predict_proba(x[held])[:, 1]
        cuts = [threshold(y[tr], oof, rate) for rate in RATES]
        p = RandomForestClassifier(300, min_samples_leaf=3, random_state=seed).fit(x[tr], y[tr]).predict_proba(x)[:, 1]
        predictions.append((p, cuts))
    thresholds["nonsemantic_rf"] = [cuts for _, cuts in predictions]
    result["nonsemantic_rf"] = summarize(y, predictions, slices, groups, bundles)
    report = {"status": "development proxy, không phải Test", "seeds": SEEDS,
              "split": "Frozen Train/Validation; 3 GroupKFold on Train only; thresholds use Train OOF negatives.",
              "training": "Matched GATv2+GRU; AdamW; fixed four epochs and minibatches of 16 declared before scoring. Historical checkpoint used 14 epochs. Full and no-context use existing GNN0 OOF scores, not nested within GNN1 folds.",
              "telemetry_only": "Numeric telemetry and early periodic telemetry with observation masks, cutoff DKG edges retained; no context or GNN0 class channels.",
              "ci": "250 percentile resamples of entire clusters, averaging seed metrics within draw; single-class draws excluded.",
              "phase_baseline": "No exact phase ordinal at cutoff: observed ordinal depends on prior labeled evaluation rows; membership in the three-row series and its terminal size depend on the completed harness. Using that ledger would be retrospective leakage.",
              "thresholds": thresholds, "results": result}
    out.mkdir()
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
