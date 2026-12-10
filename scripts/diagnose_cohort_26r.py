"""Fixed COHORT-26R diagnostics. Reads only the locked development partition."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from audit_gnn0_normalized_group_key_cv import norm_group
from build_cohort_26r_review import read_csv
from evaluate_cohort_26r import (
    EPOCHS, cutoff_row, fault_frames, fit_temporal, load_development, sha, splits, threshold,
)
from initialize_cohort_26r import ROOT, RUN, family, row_key
from logrca.training.gnn1_dynamic_entity import DynamicEntityAnomalyModel
from run_dec04_gnn0_resolver import locator_class
from train_gnn0_dkg_telemetry_adapter import Adapter, FEATURES, fit_predict, row_features

OUT = RUN / "phase2b"
SEED = 1305


def phase_of(pointer):
    parts = pointer.split("/")
    return parts[2] if parts[1] in {"phases", "samples"} else parts[1]


def overfit(flat, temporal, kind, fault, fit, classes):
    counts = torch.bincount(kind[fit], minlength=classes).float()
    weights = torch.where(counts > 0, counts.clamp_min(1).rsqrt(), 0)
    weights /= weights[weights > 0].mean()
    results = {}
    for task in ("kind", "fault"):
        torch.manual_seed(SEED)
        model = Adapter(flat.shape[1], classes) if task == "kind" else DynamicEntityAnomalyModel(
            temporal.shape[-1], use_graph=False)
        forward = (lambda batch: model(flat[batch])) if task == "kind" else (
            lambda batch: model(fault_frames(temporal, batch)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, **(
            {"weight_decay": 0.002} if task == "kind" else {}))
        loss_fn = nn.CrossEntropyLoss(weight=weights) if task == "kind" else nn.BCEWithLogitsLoss()
        labels = kind if task == "kind" else fault
        for epoch in range(1, 301):
            model.train()
            for batch in np.array_split(fit[torch.randperm(len(fit)).numpy()], (len(fit) + 255) // 256):
                optimizer.zero_grad(set_to_none=True)
                loss_fn(forward(batch), labels[batch]).backward()
                optimizer.step()
            if epoch in (30, 300):
                model.eval()
                with torch.no_grad():
                    scores = forward(fit)
                    predictions = scores.argmax(dim=1) if task == "kind" else scores > 0
                    results[f"{task}_{epoch}"] = {
                        "accuracy": float((predictions == labels[fit]).float().mean()),
                        "loss": float(loss_fn(scores, labels[fit])),
                        "auc": float(roc_auc_score(labels[fit], scores)) if task == "fault" else None,
                    }
    return results


def diagnostic_oof(flat, temporal, kind, fault, folds, classes):
    preds = {name: [np.empty(len(kind), dtype=int), np.empty(len(kind))] for name in (
        "logistic", "forest", "neural_true_one_seed", "neural_shuffled_one_seed")}
    for fold, (fit, test, _) in enumerate(folds):
        for name, make in (
            ("logistic", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
            ("forest", lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                                       random_state=SEED, n_jobs=2)),
        ):
            for task, labels in enumerate((kind, fault)):
                model = make().fit(flat[fit], labels[fit])
                preds[name][task][test] = (model.predict(flat[test]) if task == 0
                                           else model.predict_proba(flat[test])[:, 1])
        for shuffled in (False, True):
            rng = np.random.default_rng(SEED + fold)
            k, b = kind.copy(), fault.copy()
            if shuffled:
                permutation = rng.permutation(fit)
                k[fit], b[fit] = k[permutation], b[permutation]
            name = "neural_shuffled_one_seed" if shuffled else "neural_true_one_seed"
            cols = torch.from_numpy(fit)
            _, logits = fit_predict(torch.from_numpy(flat), torch.from_numpy(k), cols,
                                    torch.from_numpy(test), classes, SEED, epochs=EPOCHS)
            logits[:, sorted(set(range(classes)) - set(k[fit]))] = -torch.inf
            preds[name][0][test] = logits.argmax(dim=1).numpy()
            preds[name][1][test] = fit_temporal(temporal, torch.tensor(b, dtype=torch.float32), fit, test, SEED)
    return {name: {"kind_accuracy": accuracy_score(kind, k), "fault_auc": roc_auc_score(fault, b)}
            for name, (k, b) in preds.items()}


def alignment(rows, reviews, flat):
    kind_mismatch, provenance_mismatch, phase_mismatch, late, out_of_order = 0, 0, 0, 0, 0
    phases = Counter()
    locators = defaultdict(Counter)
    exact = defaultdict(Counter)
    for row, review in zip(rows, reviews):
        kind = row["target_entity_class"]
        kind_mismatch += kind != review["target_entity_class"]
        provenance_mismatch += any(row[k] != review[k] for k in ("source_file", "source_bundle", "source_sha256"))
        phase = phase_of(review["label_pointer"])
        last = window_phase(row["windows"][-1])
        phases[phase] += 1
        phase_mismatch += (review["proposed_label"] != ("fault" if phase == "fault" else "normal")
                           or last not in {phase, "runtime_metrics"} and {last, phase} != {"baseline", "normal"})
        cutoffs = [w["cutoff"] for w in row["windows"]]
        out_of_order += cutoffs != sorted(cutoffs) or any(t > row["prediction_time"] for t in cutoffs)
        parsed, values = set(), set()
        saw_locator = False
        for w in row["windows"]:
            for uid, entry in w["telemetry_by_entity"].items():
                valid = entry["observed_at"] <= entry["available_at"] <= w["cutoff"]
                late += not valid
                if uid != row["target_entity_id"] or not valid:
                    continue
                if entry.get("source_locator"):
                    saw_locator = True
                    parsed.add(locator_class(entry["source_locator"]))
                if entry.get("apiVersion") and entry.get("kind"):
                    values.add(entry["kind"])
        locators[kind]["total"] += 1
        exact[kind]["total"] += 1
        if saw_locator and len(parsed) == 1 and None not in parsed:
            locators[kind]["covered"] += 1
            locators[kind]["correct"] += kind in parsed
        if len(values) == 1:
            exact[kind]["covered"] += 1
            exact[kind]["correct"] += kind in values

    def collisions(field):
        buckets = defaultdict(Counter)
        source = rows if field == "target_entity_class" else reviews
        for vector, metadata in zip(flat, source):
            buckets[vector.tobytes()][metadata[field]] += 1
        return {"distinct_vectors": len(buckets),
                "conflicting_rows": sum(sum(v.values()) for v in buckets.values() if len(v) > 1),
                "empirical_lookup_ceiling": sum(max(v.values()) for v in buckets.values()) / len(flat)}

    return {"phase_counts": phases, "kind_mismatches": kind_mismatch, "provenance_mismatches": provenance_mismatch,
            "phase_mismatches": phase_mismatch, "cutoff_order_or_prediction_errors": out_of_order,
            "invalid_time_entries_before_feature_filter": late, "nonfinite_values": int((~np.isfinite(flat)).sum()),
            "zero_rows": int((flat == 0).all(axis=1).sum()),
            "zero_std_columns": np.flatnonzero(flat.std(axis=0) == 0).tolist(),
            "zero_columns": np.flatnonzero((flat == 0).all(axis=0)).tolist(),
            "kind_collisions": collisions("target_entity_class"), "fault_collisions": collisions("proposed_label"),
            "exact_spec_resolver": exact, "syntax_only_locator": locators}


def window_phase(window):
    return window["source_pointer"].split("/")[2]


def lineage(rows):
    ids = {r["target_entity_id"] for r in rows}
    uids = ids | {uid for r in rows for w in r["windows"] for uid in w["telemetry_by_entity"]}
    groups = {r["group_id"] for r in rows}
    names = {r["source_file"] for r in rows}
    roots = [ROOT / "data/processed" / f"unified-v{i}" for i in range(3, 9)]
    roots += [ROOT / "data/processed" / f"gnn0-dev-tensors-v{i}" for i in range(5, 9)]
    roots += [ROOT / "data/processed/gnn12-full-cohort-v1", ROOT / "data/processed/downstream-research-v1"]
    parquet = {}
    for root in roots:
        for file in sorted(root.glob("*.parquet")):
            table = pq.ParquetFile(file)
            matchers = {
                k: (groups if k in {"group_id", "collection_group_id", "source_case_id", "incident_id"}
                    else uids if k in {"source_entity_id", "target_entity_id", "entity_id"}
                    else names)
                for k in table.schema_arrow.names
                if k in {"group_id", "collection_group_id", "source_case_id", "incident_id",
                         "source_entity_id", "target_entity_id", "entity_id", "source_file"}
            }
            counts = dict.fromkeys(matchers, 0)
            if matchers:
                for batch in table.iter_batches(columns=list(matchers), batch_size=65536):
                    for index, (col, values) in enumerate(matchers.items()):
                        counts[col] += sum(v in values for v in batch.column(index).to_pylist())
            parquet[file.relative_to(ROOT).as_posix()] = {"rows": table.metadata.num_rows, "exact_key_hits": counts}
    scan = {}
    for root in (ROOT / "data/raw", ROOT / "archive/recovered-2026-12-05"):
        files = [f for f in root.rglob("*") if f.is_file() and f.suffix != ".jsonl"]
        # Do not read the full cohort or archive copies of development/sealed row ledgers.
        candidates = [f for f in files if f.suffix.lower() == ".json" and f.name != "shared-dataset-manifest.json"]
        needles = [x.encode() for x in ids | groups | names]
        matched = []
        for file in candidates:
            blob = file.read_bytes()
            if any(needle in blob for needle in needles):
                matched.append(file.relative_to(ROOT).as_posix())
        scan[root.relative_to(ROOT).as_posix()] = {"files": len(files), "json_scanned": len(candidates),
                                                 "exact_trace_names": sorted(f.name for f in files if f.name in names),
                                                 "json_text_key_hits": matched}
    return {"parquet": parquet, "raw_and_archive": scan}


def impact(rows, folds):
    """Pre/post distinct timestamp rule with inner-train null calibration only."""
    series = defaultdict(lambda: {"pre": {}, "post": {}})
    incident_family = {}
    for row in rows:
        incident = (row["source_bundle"], row["source_file"], row["group_id"])
        incident_family[incident] = family(row["source_bundle"])
        for w in row["windows"]:
            phase = window_phase(w)
            if phase not in {"normal", "baseline", "fault", "recovery"}:
                continue
            period = "pre" if phase in {"normal", "baseline"} else "post"
            for uid, entry in w["telemetry_by_entity"].items():
                for channel, value in entry["feature_values"].items():
                    if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                        series[incident, uid, channel][period][entry["observed_at"]] = math.log1p(value)

    def stable(values):
        median = np.median(values)
        distances = np.abs(values - median)
        return median, max(0.05, 1.4826 * np.median(distances)), distances.max()

    nulls = defaultdict(list)
    deterioration = defaultdict(list)
    for (incident, uid, channel), values in series.items():
        pre, post = values["pre"], values["post"]
        if len(pre) < 3:
            continue
        arr = np.array([pre[t] for t in sorted(pre)])
        for i, held in enumerate(arr):
            median, scale, natural = stable(np.delete(arr, i))
            gap = abs(held - median)
            nulls[incident_family[incident]].append(gap / scale if gap > natural else 0.0)
        after = np.array([post[t] for t in sorted(post) if t > max(pre)])
        if len(after) < 2:
            continue
        median, scale, natural = stable(arr)
        gap = np.abs(after - median)
        z = np.where(gap > natural, gap / scale, 0)
        deterioration[incident].append((uid, channel, float(np.minimum(z[:-1], z[1:]).max())))

    families = np.array([family(r["source_bundle"]) for r in rows])
    node_records = []
    summary = []
    for _, outer, inner in folds:
        limits = []
        for fit, _ in inner:
            pool = [score for f in sorted(set(families[fit])) for score in nulls[f]]
            if pool:
                scores = np.asarray(pool)
                limits.append(threshold(scores, np.zeros(len(scores)), 0.025))
        name = families[outer[0]]
        if not limits:
            continue
        # Maximum of the independently fitted inner limits preserves each inner false-positive bound.
        limit = max(limits)
        by_node = defaultdict(list)
        for incident, channels in deterioration.items():
            if incident_family[incident] == name:
                for uid, channel, z in channels:
                    by_node[incident, uid].append((channel, z))
        for (incident, uid), channels in sorted(by_node.items()):
            node_records.append(dict(zip(("source_bundle", "source_file", "group_id"), incident),
                                     entity_id=uid, family=name, cutoff_threshold=limit,
                                     valid_channels=len(channels),
                                     impact=int(any(score > limit for _, score in channels)),
                                     label_source="rule-derived", independent_review="pending"))
        summary.append({"held_family": name, "inner_thresholds": limits, "threshold": limit})
    covered = {(r["source_bundle"], r["source_file"], r["group_id"]) for r in node_records}
    positive = {(r["source_bundle"], r["source_file"], r["group_id"]) for r in node_records if r["impact"]}
    return {"covered_incidents": len(covered), "positive_incidents": len(positive),
            "node_labels": len(node_records), "positive_nodes": sum(r["impact"] for r in node_records),
            "null_windows": sum(map(len, nulls.values())), "fold_thresholds": summary}, node_records


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.set_num_threads(2)
    digest, _, original, reviews = load_development()
    rows = [cutoff_row(row) for row in original]
    features = np.asarray([row_features(row) for row in rows], dtype=np.float32)
    values, masks = np.split(features.reshape(len(rows), 2, 3, len(FEATURES)), 2, axis=1)
    temporal = torch.from_numpy(np.concatenate((values[:, 0], masks[:, 0]), axis=-1))
    playbook = read_csv(ROOT / "review/ACTION_PLAYBOOK.csv")
    actions = {k: item["action_id"] for item in playbook for k in item["applicable_kinds"].split("|")}
    classes = sorted(actions)
    kind = np.array([classes.index(row["target_entity_class"]) for row in rows])
    fault = np.array([r["proposed_label"] == "fault" for r in reviews], dtype=int)
    families = np.array([family(row["source_bundle"]) for row in rows])
    group = np.array([norm_group(row["group_id"]) for row in rows])
    folds = list(splits(families, group))
    train, test, _ = folds[0]
    old = RUN / "phase2-p0-v0/oof.csv"
    p0 = json.loads(old.with_name("metrics.json").read_text())
    if sha(old.read_bytes()) != p0["oof_sha256"]:
        raise ValueError("Phase 2 OOF artifact mismatch")
    oof = {row_key(row): row for row in read_csv(old)}
    scores = np.array([float(oof[row_key(row)]["p0_temporal"]) for row in rows])
    logits = np.log(scores / (1 - scores))
    impact_summary, impact_rows = impact(rows, folds)
    labels = read_csv(ROOT / "results/gnn012-common-dkg-26r-v1/partition/dev/task_labels.csv")
    eligible = [row for row in labels if row["action"] and row["action_label_source"] == "playbook"]
    hits = sum(actions[row["kind"]] == row["action"] for row in eligible)
    report = {
        "preregistered_sha256": digest,
        "diagnostic_code_sha256": sha(Path(__file__).read_bytes()),
        "development_rows": len(rows),
        "alignment": alignment(original, reviews, features),
        "phase2_fault_distribution": {"probability_min": scores.min(), "probability_max": scores.max(),
                                      "distinct_probabilities": len(np.unique(scores)), "std": scores.std(),
                                      "logit_std": logits.std(), "nonfinite_logits": int((~np.isfinite(logits)).sum()),
                                      "logit_note": "logit of Phase 2 seed-average sigmoid probability"},
        "overfit_fold": {"held_family": str(families[test[0]]), "train_rows": len(train),
                         "fault_rows": int(fault[train].sum()),
                         "scores": overfit(torch.from_numpy(features), temporal, torch.from_numpy(kind),
                                           torch.tensor(fault, dtype=torch.float32), train, len(classes))},
        "oof_controls": diagnostic_oof(features, temporal, kind, fault, folds, len(classes)),
        "lineage": lineage(rows),
        "impact": impact_summary,
        "action_baseline": {"evaluation": "kind-conditioned affected-kind proxy only", "hits": hits,
                            "eligible": len(eligible), "hit_at_1": hits / len(eligible),
                            "correct_root_eligible": 0},
    }
    OUT.mkdir(parents=True)
    if impact_rows:
        output = OUT / "impact_labels.csv"
        with output.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(impact_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(impact_rows)
        report["impact"]["sha256"] = sha(output.read_bytes())
    (OUT / "diagnostics.json").write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(json.dumps({k: report[k] for k in ("overfit_fold", "oof_controls", "impact", "action_baseline")}, indent=2))


if __name__ == "__main__":
    main()
