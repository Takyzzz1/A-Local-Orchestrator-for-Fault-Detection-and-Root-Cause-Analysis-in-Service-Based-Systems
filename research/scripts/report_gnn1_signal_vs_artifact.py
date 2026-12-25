"""Report pre-cutoff provenance and permutation of checkpoint input blocks."""
import argparse
import json
from dataclasses import replace

import numpy as np
import torch

from run_gnn1_signal_vs_artifact import (
    CASCADE, CONTEXT_GROUPS, DATASET, PRE_FEATURES, ROOT, DynamicEntityAnomalyModel,
    build_gnn1_data, load_gnn0_class_scores, metrics, predict, sha,
)


PROVENANCE = [
    ("Authorization", "collect_gnn12_access_outcomes_sandbox.py:145–166; gnn1_precutoff_telemetry.py:75–103",
     "Earlier snapshot before the first frame, then a separate confirmed snapshot. Both call the same authorization probe against the same injected state.",
     "Pre-cutoff; possible shared measurement mechanism with label"),
    ("Config consumer", "collect_gnn12_config_outcomes_sandbox.py:83–112; prepare_gnn1_config_context.py:28–36,64–73",
     "Consumer observation must be available before the frame cutoff; the confirmation is later. Both follow the same config fault sequence.",
     "Pre-cutoff; possible shared measurement mechanism with label"),
    ("Route / controller health", "collect_gnn12_route_outcomes_sandbox.py:77–108; collect_gnn12_controller_outcomes_sandbox.py:88–116; gnn1_precutoff_telemetry.py:126–148",
     "Earlier requests use the same route as its later witness; controller uses earlier ready count before a later availability confirmation. Extraction enforces observed ≤ available < cutoff.",
     "Pre-cutoff; possible shared measurement mechanism with label"),
    ("RBAC structure", "collect_gnn12_access_outcomes_sandbox.py:145–179; gnn1_precutoff_telemetry.py:164–197",
     "Uses cutoff-scoped binding subjects or a fresh earlier role probe from the access experiment. Presence/absence is affected by the injected access change.",
     "Pre-cutoff; possible shared injected state with label"),
    ("Dependency check", "gnn1_precutoff_telemetry.py:199–237; collect_gnn12_route_outcomes_sandbox.py:77–108",
     "Route backend evidence is from earlier route requests; HPA uses the target Deployment in a cutoff-scoped frame. A later HPA witness is a separate read, but independent provenance has not been established for every bundle.",
     "Pre-cutoff check enforced; possibly shared for route, independence unclear for HPA"),
    ("Joint probe", "collect_gnn12_joint_topology_sandbox.py:291–299; gnn1_precutoff_telemetry.py:240–274",
     "Collector asserts the earlier probe was available before the first cutoff and separately confirms the same UID after it with the same observer.",
     "Pre-cutoff; possible shared measurement mechanism with label"),
]


def permuted_targets(histories, donor_order, columns):
    result = []
    for i, history in enumerate(histories):
        donor = histories[donor_order[i]]
        frames = []
        for f, d in zip(history, donor, strict=True):
            x = f.node_features.clone()
            x[f.target_rows[0], columns] = d.node_features[d.target_rows[0], columns]
            frames.append(replace(f, node_features=x))
        result.append(tuple(frames))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="gnn1-signal-vs-artifact-v1")
    parser.add_argument("--permutation-ci-only", action="store_true")
    args = parser.parse_args()
    out = DATASET / "runs" / args.run
    targets = (out / "checkpoint-permutation-ci.json",) if args.permutation_ci_only else (
        out / "REPORT.md", out / "checkpoint-diagnostics.json", out / "checkpoint-permutation-ci.json")
    if out.parent != DATASET / "runs" or any(path.exists() for path in targets):
        raise FileExistsError(out)
    report = json.loads((out / "report.json").read_bytes())
    torch.set_num_threads(1)
    source = json.loads((DATASET / "report.json").read_bytes())
    metadata = json.loads((CASCADE / "report.json").read_bytes())
    classes = sorted(set(source["classes"]) - {"Host"})
    score_path = ROOT / metadata["gnn0_source"]["run"] / "gnn0-dkg-class-scores.csv"
    if sha(score_path) != metadata["gnn0_source"]["score_file_sha256"]:
        raise ValueError("GNN0 score checksum changed")
    scores, _, _ = load_gnn0_class_scores(score_path, classes, source["history_sha256"])
    data, _, approvals, _, _ = build_gnn1_data(DATASET, classes, class_scores=scores)
    histories, labels, groups = zip(*data["validation"])
    y = np.array(labels)
    groups = np.array(groups)
    checkpoint = CASCADE / "gnn1-gatv2-gru-train-only-validation.pt"
    if sha(checkpoint) != metadata["gnn1_source"]["validation_checkpoint_sha256"]:
        raise ValueError("GNN1 checkpoint checksum changed")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = DynamicEntityAnomalyModel(int(saved["feature_width"]))
    model.load_state_dict(saved["state"])
    ids = np.arange(len(y))
    base = source["model_feature_columns"]
    channels = base + list(PRE_FEATURES)
    blocks = {
        "timing": [i for i, c in enumerate(channels) if c.endswith("_seconds") or c.endswith("_age")],
        "counts": [i for i,c in enumerate(channels) if c.endswith("_count")],
        "values": [i for i,c in enumerate(channels) if c in ("log1p_cpu_ticks", "log1p_rss_bytes")],
        "context": list(range(len(channels), len(channels)+sum(map(len, CONTEXT_GROUPS.values())))),
    }
    base_scores = predict(model, histories, ids)
    clean = np.array(metrics(y, base_scores, [])[:2])
    bundle = np.array([item["source_bundle"] for item, _ in approvals if item["split"] == "validation"])
    resamples = {}
    for level, cluster in (("group", groups), ("bundle", bundle)):
        partitions = [np.flatnonzero(cluster == name) for name in np.unique(cluster)]
        rng = np.random.default_rng(931)
        drawn = [np.concatenate([partitions[k] for k in rng.integers(len(partitions), size=len(partitions))])
                 for _ in range(250)]
        resamples[level] = [ix for ix in drawn if len(np.unique(y[ix])) == 2]
    importances = {}
    confidence = {}
    for name, columns in blocks.items():
        rows = []
        permuted = []
        for seed in range(10):
            order = np.random.default_rng(seed).permutation(ids)
            offset = next(k for k in range(1,len(order)) if np.all(groups[order] != groups[np.roll(order,k)]))
            donors = np.empty_like(order)
            donors[order] = np.roll(order, offset)
            changed = permuted_targets(histories, donors, columns)
            score = predict(model, changed, ids)
            permuted.append(score)
            rows.append((clean - np.array(metrics(y, score, [])[:2])).tolist())
        importances[name] = {"mean_drop_ap_auc": np.mean(rows, axis=0).tolist(), "repeats": rows}
        confidence[name] = {}
        for level, samples in resamples.items():
            drops = [np.array(metrics(y[ix], base_scores[ix], [])[:2])
                     - np.mean([metrics(y[ix], scores[ix], [])[:2] for scores in permuted], axis=0)
                     for ix in samples]
            confidence[name][level] = {
                "valid_draws": len(drops), "metrics": dict(zip(("ap_drop", "auc_drop"),
                    np.quantile(drops, [.025, .975], axis=0).T.tolist())),
            }
    with (out / "checkpoint-permutation-ci.json").open("x", encoding="utf-8") as stream:
        json.dump({"status": report["status"], "checkpoint_seeds": 1, "permutation_seeds": list(range(10)),
                   "method": "Paired resampling by cluster of frozen clean and permuted predictions; mean across ten permutations.",
                   "confidence": confidence}, stream, indent=2, ensure_ascii=False)
    if args.permutation_ci_only:
        return
    notes = ("Ten target-block donor permutations with donors always from another group, same donor across windows. "
             "Counts are explicit failure-count channels; graph cardinality, neighbor values and masks are held fixed. "
             "The intervention can break value/mask combinations and is diagnostic rather than causal."
             " Paired confidence intervals are in checkpoint-permutation-ci.json.")
    (out / "checkpoint-diagnostics.json").write_text(json.dumps(
        {"status": report["status"], "validation_checkpoint_ap_auc": clean.tolist(),
         "permutation": importances, "method": notes,
         "context_provenance": PROVENANCE}, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    text = "# GNN1 – development proxy, không phải Test\n\n"+report["split"]+" "+report["training"]+"\n\n"
    text += "| Mô hình | Nhóm | n | AP [CI group] | AUC [CI group] | Recall @1% | Recall @2,5% | FAR thực 1% / 2,5% |\n|---|---|---:|---|---|---:|---:|---|\n"
    for mode, slices in report["results"].items():
        for name, item in slices.items():
            m, ci = item["metrics"], item["group_ci"]["metrics"]
            def interval(key):
                return f"{m[key]:.3f} [{ci[key][0]:.3f}, {ci[key][1]:.3f}]" if ci else f"{m[key]:.3f}"
            text += f"| {mode} | {name} | {item['rows']} | {interval('ap')} | {interval('auc')} | {interval('recall_far_1pct')} | {interval('recall_far_2_5pct')} | {m['realized_far_1pct']:.3f} / {m['realized_far_2_5pct']:.3f} |\n"
    text += "\n"+report["ci"]+" Bundle CI và ngưỡng theo seed có trong report.json.\n\n"+report["phase_baseline"]+"\n\n"
    text += "| Source | Mã | Thời điểm và liên hệ với witness | Kết luận |\n|---|---|---|---|\n"
    text += "".join("| "+" | ".join(row)+" |\n" for row in PROVENANCE)
    text += "\n| Khối bị tráo | Δ AP | Δ AUC |\n|---|---:|---:|\n"
    for name, item in importances.items():
        ap, auc = item["mean_drop_ap_auc"]
        text += f"| {name} | {ap:+.3f} | {auc:+.3f} |\n"
    text += "\n"+notes+"\n\n"
    full, bare, rf = (report["results"][k]["all"]["metrics"]["auc"]
                      for k in ("full", "telemetry_only", "nonsemantic_rf"))
    text += (f"AUC toàn Validation là {full:.3f} với đầu vào đầy đủ, {bare:.3f} với telemetry và {rf:.3f} với RF phi-ngữ-nghĩa. "
             "Phép tráo và lineage kiểm tra mức phụ thuộc vào tín hiệu sandbox. Khả năng phát hiện fault từ telemetry trên họ kịch bản mới vẫn chưa được xác nhận.\n")
    (out / "REPORT.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
