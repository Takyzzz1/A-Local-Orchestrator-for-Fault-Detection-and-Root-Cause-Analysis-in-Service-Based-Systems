"""Forecast late proxy impact from early telemetry on locked RCAEval dev splits."""
import csv
import json
from collections import defaultdict
from time import perf_counter

import networkx as nx
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.data import Data

import prepare_rcaeval_temporal as temporal
import replay_rcaeval_blind_dev as blind
from prepare_rcaeval_phase1 import canonical, opaque
from run_rcaeval_phase_b import shuffle
from train_rcaeval_full_dev import GRID, PATIENCE, ResidualRanker, minibatches


OUT = blind.BASE / "gnnp-phaseA"
SEEDS = (1305, 1306, 1307)
MODES = ("oracle", "rf_top1")
CONDITIONS = ("real", "edge_free", "shuffled")


def prepare(seal, key):
    clock = defaultdict(list)
    for row in blind.rows(blind.phase.pilot.common.verified(blind.SOURCE, seal, "CUTOFF_AUDIT.csv")):
        clock[row["case"]].append(row)
    cases = {}
    for manifest in sorted(blind.BASE.glob("parquet-*/validation.json")):
        for row in blind.read(manifest)["cases"]:
            blind.phase.pilot.check_resources(blind.BASE)
            dataset, system, raw = (row[k] for k in ("dataset", "system", "case_id"))
            root_name = canonical(system, row["root_service"])
            case = opaque(key, raw)
            path = manifest.parent / f"dataset={dataset}" / f"system={system}" / f"case_id={raw}"
            observation = blind.Observation(system, path / ("data.parquet" if dataset == "RE1" else "metrics.parquet"),
                                            row["inject_time_unix_s"])
            ids, early = blind.build_inputs(case, observation, key, seal, clock[case])
            graph = nx.DiGraph()
            graph.add_nodes_from(range(len(ids)))
            graph.add_edges_from(early["edges"])
            root = ids.index(opaque(key, f"{case}:{root_name}"))
            scoped = nx.descendants(graph, root)
            _, _, metric, _, _, _ = temporal.temporal_metrics(observation.metrics, system, observation.injection)
            late = {opaque(key, f"{case}:{name}"): values for name, values in metric["late", 0].items()}
            target = np.full(len(ids), -1, dtype=np.int8)
            for index in scoped:
                values = late.get(ids[index], {})
                bins = [[v for (j, _), v in values.items() if i == j] for i in range(4)]
                if all(bins):
                    z = list(map(max, bins))
                    target[index] = any(a >= 3 and b >= 3 for a, b in zip(z, z[1:]))
            maximum = np.max(np.where(np.isfinite(early["uncapped"]), early["uncapped"], -1), axis=(1, 2))
            # Only early metric arrays and their missingness enter model features.
            features = np.column_stack((
                np.nan_to_num(early["anchor"], nan=0), np.isfinite(early["anchor"]),
                np.nan_to_num(early["frames"], nan=0).reshape(len(ids), -1),
                np.isfinite(early["frames"]).reshape(len(ids), -1),
            )).astype("float32")
            cases[case] = dict(ids=ids, features=features, maximum=maximum, target=target, oracle=root,
                               edges=early["edges"], group=(system, row["fault_type"], root_name))
        print(f"prepared {manifest.parent.name}: {len(cases)}", flush=True)
    return cases


def root_features(record, root):
    features = record["features"]
    indicator = np.arange(len(features)) == root
    return np.column_stack((features, np.broadcast_to(features[root], features.shape), indicator))


class ImpactGAT(ResidualRanker):
    def __init__(self, width, hidden, dropout):
        super().__init__("GNN-P", "flat", 2, 2, hidden, dropout)
        self.stem[0] = nn.Linear(width, hidden)

    def forward(self, batch):
        return self.head(self.encode(batch.x, batch.edge_index)).flatten()


def tensor(record, root, edges):
    index = torch.as_tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
    return Data(x=torch.as_tensor(root_features(record, root), dtype=torch.float32), edge_index=index,
                y=torch.as_tensor(record["target"], dtype=torch.float32))


def graph_fit(fit, stop, inputs, seed):
    rate, hidden, dropout, epochs = GRID[0]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ImpactGAT(fit[0].x.shape[1], hidden, dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.001)
    best, best_epoch, weights = float("inf"), -1, None
    for epoch in range(epochs):
        blind.phase.pilot.check_resources(blind.BASE)
        model.train()
        for batch in minibatches(fit, rng.permutation(len(fit))):
            optimizer.zero_grad(set_to_none=True)
            mask = batch.y >= 0
            loss = nn.functional.binary_cross_entropy_with_logits(model(batch)[mask], batch.y[mask])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            total = sum(float(nn.functional.binary_cross_entropy_with_logits(model(batch)[batch.y >= 0],
                        batch.y[batch.y >= 0], reduction="sum"))
                        for batch in minibatches(stop, range(len(stop))))
        current = total / sum(int((x.y >= 0).sum()) for x in stop)
        if current < best - 1e-5:
            best, best_epoch = current, epoch
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(weights)
    with torch.no_grad():
        return {mode: [p.numpy() for batch in minibatches(data, range(len(data)))
                       for p in model(batch).sigmoid().split(batch.ptr.diff().tolist())]
                for mode, data in inputs.items()}, epoch + 1


def summarize(selected, score, fresh):
    targets, vectors, macro, prior = [], [], [], []
    for r, p in zip(selected, score, strict=True):
        eligible = r["target"] >= 0
        if fresh:
            eligible &= r["maximum"] < 3
        y, p = r["target"][eligible], p[eligible]
        if len(y):
            prior.append(float(y.mean()))
            targets.extend(y)
            vectors.extend(p)
            if y.any():
                macro.append(float(average_precision_score(y, p)))
    return dict(cases=len(selected), measurable_cases=len(prior), positive_cases=len(macro), nodes=len(targets),
                positives=int(np.count_nonzero(targets)), ap_macro=float(np.mean(macro)) if macro else None,
                ap_pooled=float(average_precision_score(targets, vectors)) if any(targets) else None,
                prevalence_case_mean=float(np.mean(prior)) if prior else None)


def main():
    torch.set_num_threads(1)
    base = blind.PHASE / "SPLITS.json"
    assert blind.digest(base) == base.with_suffix(".sha256").read_text().strip()
    folds = blind.read(base)["folds"]
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    key = blind.phase.pilot.common.verified(blind.SOURCE, seal, "scorer-key").read_bytes()
    rf = blind.OUT / "REFIT_DEV_PREDICTIONS.jsonl"
    assert blind.digest(rf) == rf.with_suffix(".sha256").read_text().strip()
    with rf.open(encoding="utf-8") as stream:
        preds = {(r["axis"], r["outer"], r["case"]): r for r in map(json.loads, stream)}
    cases = prepare(seal, key)
    population = {system: summarize([r for r in cases.values() if system in ("all", r["group"][0])],
                                     [r["maximum"] for r in cases.values() if system in ("all", r["group"][0])], True)
                  for system in ("all", "OB", "SS", "TT")}
    eligible = sum(int((r["target"] == 1).sum()) for r in cases.values())
    (OUT / "NEW_IMPACT_COVERAGE.json").write_text(json.dumps(dict(all_positive_nodes=eligible,
        systems=population, fraction_among_positives=population["all"]["positives"]/eligible), indent=2), encoding="utf-8")
    output = OUT / "BASELINES.csv"
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for fold in folds:
            axis, outer = fold["axis"], fold["outer"]
            start = perf_counter()
            fit = [cases[c] for c in fold["fit"] if (cases[c]["target"] >= 0).any()]
            val = [cases[c] for c in fold["val"]]
            pred_roots = []
            for c, record in zip(fold["val"], val, strict=True):
                previous = preds[axis, outer, c]
                assert previous["ids"] == record["ids"]
                pred_roots.append(int(np.argmax(previous["RF_full"])))
            roots = dict(oracle=[r["oracle"] for r in val], rf_top1=pred_roots)
            systems = ("all", *sorted({r["group"][0] for r in val}))

            def emit(method, seed, mode, scores, epochs=None):
                nonlocal writer
                for system in systems:
                    chosen = [i for i,r in enumerate(val) if system in ("all",r["group"][0])]
                    for fresh in (False, True):
                        summary = summarize([val[i] for i in chosen], [scores[i] for i in chosen], fresh)
                        row = dict(axis=axis, outer=outer, system=system, root_mode=mode, model=method, seed=seed,
                                   subset="new" if fresh else "all", epochs=epochs, **summary)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)

            target = np.concatenate([r["target"][r["target"] >= 0] for r in fit])
            design = np.concatenate([root_features(r,r["oracle"])[r["target"] >= 0] for r in fit])
            for method, estimator in (
                ("RF_edge_free", RandomForestClassifier(n_estimators=48,max_depth=5,random_state=1305,n_jobs=1)),
                ("MLP_edge_free", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(12,),max_iter=200,random_state=1305))),
            ):
                estimator.fit(design, target)
                for mode, rr in roots.items():
                    emit(method, 1305, mode, [estimator.predict_proba(root_features(r,i))[:,1] for r,i in zip(val,rr)])
            for mode, rr in roots.items():
                emit("max_z_early", 1305, mode, [r["maximum"] for r in val])
                for reverse in (False, True):
                    emit("BFS_reverse" if reverse else "BFS_forward",1305,mode,[
                        -blind.phase.pilot.bfs([(b,a) for a,b in r["edges"]] if reverse else r["edges"],
                                              len(r["ids"]), root) for r,root in zip(val,rr)])
            groups = {g:i for i,g in enumerate(sorted({r["group"] for r in fit}))}
            for seed in SEEDS:
                train_idx, stop_idx = next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=seed)
                                           .split(fit,groups=[groups[r["group"]] for r in fit]))
                for condition in CONDITIONS:
                    def edges(r):
                        if condition == "edge_free":
                            return []
                        if condition == "shuffled":
                            return shuffle(r["edges"], seed + int(r["ids"][0][:8],16))[0]
                        return r["edges"]
                    dev = [tensor(r,r["oracle"],edges(r)) for r in fit]
                    inputs = {m:[tensor(r,i,edges(r)) for r,i in zip(val,rr)] for m,rr in roots.items()}
                    results, epochs = graph_fit([dev[i] for i in train_idx], [dev[i] for i in stop_idx], inputs, seed)
                    for mode, scores in results.items():
                        emit("GATv2_" + condition, seed, mode, scores, epochs)
                stream.flush()
            print(f"{axis}/{outer}: {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
