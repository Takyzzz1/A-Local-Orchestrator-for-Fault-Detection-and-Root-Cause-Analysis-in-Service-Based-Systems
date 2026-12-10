"""Audit the locked v4 development split without reading sealed bundles."""

from collections import Counter
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import train_v4_a3 as a


def main():
    torch.set_num_threads(1)
    a.policy()
    rows = a.records("dev")
    groups = sorted({r["family"] for r in rows})
    degree, signature, graph_only, witness, leads, edges, patterns = [], [], [], [], [], {}, {}
    impact, impact_exact = [], []
    for r in rows:
        cand, down = r["candidates"], r["downstream"]
        links = {(x["source"], x["target"]) for x in r["dependency_edges"]}
        template = tuple(sorted((cand.index(s), down.index(t)) for s, t in links))
        edges.setdefault(r["family"], set()).add(template)
        patterns.setdefault(r["family"], set()).add(tuple(sorted(Counter(s for s, _ in links).values())))
        observed = {n for n, v in r["symptoms"][0]["nodes"].items() if v["degraded"]}
        nbr = [{t for s, t in links if s == c} for c in cand]
        scores = [len(ns) for ns in nbr]
        root = cand.index(r["root_uid"])
        degree.append(root == int(np.argmax(scores)))
        graph_only.append(root == 0)
        signature.append([i for i, ns in enumerate(nbr) if ns == observed] == [root])
        actual = {n for n, label in r["impact_by_uid"].items() if label}
        impact.extend((int(n in actual), int(n in nbr[root])) for n in down)
        impact_exact.append(actual == nbr[root])
        witness.append([max(v["degraded"] for v in r["baseline"][-1]["nodes"].values()), int(bool(observed))])
        leads.append([r["injection_ack"]["acknowledged_at"] - r["edges_available_at"],
                      r["prediction_cutoff"] - r["edges_available_at"]])
    x, y, _ = a.build(rows)
    channels = {channel: roc_auc_score(y["fault"].flatten(), x[0].node_features.reshape(len(rows), 2, 7, 3)
                [:, :, :, index].amax(dim=2).flatten()) for index, channel in enumerate(("candidate_role", "downstream_role", "degraded"))}
    result = {"rows": len(rows), "families": dict(Counter(r["family"] for r in rows)),
              "root_rules": {"max_outdegree_first_tie": np.mean(degree), "first_candidate": np.mean(graph_only),
                             "unique_exact_degraded_neighbor_signature": np.mean(signature)},
              "impact_rule_exact_incident": np.mean(impact_exact),
              "impact_rule": a.metrics("impact", *map(np.array, zip(*impact))),
              "fault_any_degraded_accuracy": np.mean(np.array(witness) == [[0, 1]]),
              "single_channel_auc": channels, "edge_lead_seconds_min": np.min(leads, axis=0).tolist(),
              "edge_lead_seconds_max": np.max(leads, axis=0).tolist(),
              "templates_by_family": {g: sorted(edges[g]) for g in groups},
              "degree_patterns": {g: sorted(patterns[g]) for g in groups}, "directions": {}}
    for train in groups:
        for test in groups:
            if train == test:
                continue
            tr = [r for r in rows if r["family"] == train]
            te = [r for r in rows if r["family"] == test]
            direction = {}
            for task in a.TASKS:
                oracle = task == "impact"
                tx, ty, _ = a.build(tr, oracle=oracle)
                vx, vy, _ = a.build(te, oracle=oracle)
                direction[task] = {}
                for shuffled in (False, True):
                    outputs = []
                    for seed in (tuple(a.SEEDS) + tuple(range(2100, 2121)) if shuffled else a.SEEDS):
                        rng = np.random.default_rng(seed)
                        labels = dict(ty)
                        if shuffled:
                            # Shuffle individual phase labels. For impact, move complete
                            # downstream vectors and permute node positions within rows.
                            labels[task] = ty[task][rng.permutation(len(tr))]
                            if task == "fault":
                                labels[task] = ty[task].flatten()[rng.permutation(2*len(tr))].reshape(-1, 2)
                            if task == "impact":
                                labels[task] = torch.stack([row[rng.permutation(4)] for row in labels[task]])
                        model = a.fit_graph(tx, labels, (task,), seed, "graph")
                        with torch.no_grad():
                            outputs.append(a.base_output(model, vx, (task,), "graph")[task].numpy())
                    score = np.mean(outputs, axis=0)
                    truth = vy[task].numpy()
                    # Held-out label permutation supplies a null even if the tiny
                    # shuffled-training model retains a direction on binary telemetry.
                    null = []
                    rng = np.random.default_rng(812)
                    for _ in range(200):
                        if task == "root":
                            perm = rng.permutation(truth)
                        else:
                            perm = rng.permutation(truth.flatten()).reshape(truth.shape)
                        null.append(a.metrics(task, perm, score))
                    observed = a.metrics(task, truth, score)
                    direction[task]["shuffled_train" if shuffled else "true"] = {
                        "observed": observed, "test_label_null_mean": {
                            name: float(np.mean([m[name] for m in null]))
                            for name in ("Hit@1", "MRR", "AP", "ROC_AUC") if name in observed}}
                    if shuffled:
                        individual = [a.metrics(task, truth, output) for output in outputs]
                        direction[task]["shuffled_train"]["first_three_ensemble"] = a.metrics(
                            task, truth, np.mean(outputs[:3], axis=0))
                        direction[task]["shuffled_train"]["individual_fit_mean"] = {
                            name: float(np.mean([m[name] for m in individual]))
                            for name in ("Hit@1", "MRR", "AP", "ROC_AUC") if name in observed}
            result["directions"][f"{train} -> {test}"] = direction
    a.write_json(a.RUN / "leakage_audit.json", result)


if __name__ == "__main__":
    main()
