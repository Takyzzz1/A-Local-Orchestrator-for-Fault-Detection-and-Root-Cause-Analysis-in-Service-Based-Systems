"""Train and compare dynamic GNN1 models using independently reviewed histories."""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch

from build_gnn1_joint_telemetry_history import (
    MODEL_COLUMNS, EXTENDED_MODEL_COLUMNS, ROOT, encode_history, join_phase, join_runtime_phase, join_workload_phase,
    DynamicEntityAnomalyModel, DkgEvidenceGraph, verify_trace, SECONDARY_TARGETS,
)
from logrca.preprocessing.dkg_runtime_history import RUNTIME_SCENARIOS

SPLITS = ("train", "validation")
LABELS = {"normal": 0.0, "fault": 1.0}
KEY = ("split", "group_id", "target_entity_id", "target_entity_class",
       "prediction_time", "source_bundle", "source_file", "source_sha256")


def rows_key(row):
    return tuple(str(row[field]) for field in KEY)


def load_approved(dataset, review_path, target_classes, floors, *, sandbox_proxy=False):
    report = json.loads((dataset / "report.json").read_bytes())
    config = (ROOT / "results/gnn0-development-v8/config.json").read_bytes()
    cohort = set(json.loads(config)["class_selection"]["selected_classes"]) - {"Host"}
    if (
        report["test_materialized"] is not False or set(target_classes) - cohort
        or report["v8_class_config_sha256"] != hashlib.sha256(config).hexdigest()
        or tuple(report["model_feature_columns"]) not in (MODEL_COLUMNS, EXTENDED_MODEL_COLUMNS)
    ):
        raise ValueError("Unsupported V8 source, class selection, schema or split")
    raw = (dataset / "entity-histories.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["history_sha256"]:
        raise ValueError("Feature history checksum changed")
    features = [row for row in map(json.loads, raw.splitlines()) if row["target_entity_class"] in target_classes]
    histories = {rows_key(row): row for row in features}
    if len(histories) != len(features):
        raise ValueError("Duplicate history identity")
    with (dataset / "label-review.csv").open(newline="", encoding="utf-8-sig") as stream:
        proposals = {rows_key(row): row for row in csv.DictReader(stream)}
    approved, seen = [], set()
    coverage = defaultdict(set)
    group_splits, entity_splits = {}, {}
    with review_path.open(newline="", encoding="utf-8-sig") as stream:
        for approval in csv.DictReader(stream):
            expected_review = "pending" if sandbox_proxy else "approved"
            if approval["independent_review"] != expected_review or approval["target_entity_class"] not in target_classes:
                continue
            key = rows_key(approval)
            proposal = proposals.get(key)
            if (
                key in seen or key not in histories or not proposal
                or any(approval[field] != proposal[field] for field in ("proposed_label", "label_pointer"))
                or approval["proposed_label"] not in LABELS
            ):
                raise ValueError("Invalid or duplicate independent approval for exact source label")
            if sandbox_proxy:
                if proposal["automated_evidence_review"] not in (
                    "consistent_with_captured_witness", "consistent_with_captured_workload_or_probe",
                    "consistent_with_exact_runtime_outcome",
                ):
                    raise ValueError("Proxy target lacks a consistent sandbox witness")
            else:
                if (approval["decision"] != "approve" or not approval["reviewer_id"].strip()
                        or not approval["review_evidence"].strip()):
                    raise ValueError("Missing independent approval evidence")
                reviewed_at = datetime.fromisoformat(approval["reviewed_at"])
                if reviewed_at.tzinfo is None or reviewed_at.timestamp() < float(approval["prediction_time"]):
                    raise ValueError("Review timestamp must be timezone-aware and follow the decision")
            seen.add(key)
            item = histories[key]
            split, group, entity = item["split"], item["group_id"], item["target_entity_id"]
            if (split not in SPLITS or group_splits.setdefault(group, split) != split
                    or entity_splits.setdefault(entity, split) != split):
                raise ValueError("Group/entity leak or unsupported split")
            approved.append((item, approval))
            coverage[item["target_entity_class"], split, approval["proposed_label"]].add(group)
    insufficient = [
        (cls, split, label, len(coverage[cls, split, label]))
        for cls in sorted(target_classes) for split in SPLITS for label in LABELS
        if len(coverage[cls, split, label]) < floors[split]
    ]
    if insufficient:
        raise ValueError(
            f"Training blocked: {len(approved)} approved decisions, "
            f"{len(insufficient)}/{len(target_classes)*4} cells below reviewed group floors"
        )
    return approved, report


def materialize(approved, report, *, precutoff_telemetry=False, access_telemetry=None, consumer_telemetry=None,
                route_controller_telemetry=None, rbac_telemetry=None, dependency_telemetry=None,
                joint_probe_telemetry=None, require_joint_probe=False):
    from gnn1_precutoff_telemetry import augment, augment_authorization, augment_consumer, augment_route_controller
    from gnn1_precutoff_telemetry import augment_dependency_check, augment_joint_probe, augment_rbac_structure

    cache = {}
    data = {split: [] for split in SPLITS}
    for item, approval in approved:
        bundle_name, filename = item["source_bundle"], item["source_file"]
        if bundle_name not in cache:
            bundle = ROOT / "results" / bundle_name
            if bundle.resolve().parent != (ROOT / "results").resolve():
                raise ValueError("Source bundle escapes results directory")
            raw = (bundle / "manifest.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != report["source_manifests_sha256"][bundle_name]:
                raise ValueError("Source manifest changed")
            manifest = json.loads(raw)
            if manifest["test_materialized"] is not False:
                raise ValueError("Source manifest includes Test")
            cache[bundle_name] = (bundle, manifest, DkgEvidenceGraph(bundle))
        bundle, manifest, graph = cache[bundle_name]
        source = bundle / filename
        sha = item["source_sha256"]
        if source.resolve().parent != bundle.resolve() or manifest["files"][filename] != sha:
            raise ValueError("Source evidence path or hash differs from the frozen manifest")
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Source evidence changed")
        trace = json.loads(raw)
        if require_joint_probe:
            from gnn1_precutoff_telemetry import joint_probe_at
            missing = [window["source_pointer"] for window in item["windows"]
                       if joint_probe_at(trace, item, float(window["cutoff"])) is None]
            if missing:
                raise ValueError(
                    f"Training blocked: no exact, fresh pre-cutoff joint probe for "
                    f"{item['target_entity_class']} UID {item['target_entity_id']} at {missing}"
                )
        pointer = approval["label_pointer"].split("/")
        scenario = manifest.get("scenario_id")
        if scenario in RUNTIME_SCENARIOS and item.get("feature_columns"):
            candidates = join_runtime_phase(graph, trace, filename, sha, scenario, pointer[1])
        elif "entity_histories" in trace:
            phase = pointer[2]
            verify_trace(trace)
            candidates = join_workload_phase(graph, trace, filename, sha, phase)
        else:
            phase = pointer[2]
            root_class = trace["phases"][phase]["confirmed"]["class"]
            secondary = item["target_entity_class"] if SECONDARY_TARGETS.get(root_class) == item["target_entity_class"] else None
            candidates = (join_phase(graph, trace, filename, sha, phase, secondary),)
        matches = [
            (history, evidence, proposed) for history, evidence, proposed in candidates
            if evidence["target_entity_id"] == item["target_entity_id"]
            and evidence["prediction_time"] == item["prediction_time"]
        ]
        if len(matches) != 1:
            raise ValueError("Approved identity does not resolve to a unique cutoff history")
        history, evidence, proposed = matches[0]
        if (
            evidence["windows"] != item["windows"] or evidence["split"] != item["split"]
            or evidence["group_id"] != item["group_id"]
            or evidence["target_entity_class"] != item["target_entity_class"]
            or (evidence.get("feature_columns") or [evidence.get("feature_column", "api_read_seconds")])
                != (item.get("feature_columns") or [item.get("feature_column", "api_read_seconds")])
            or proposed["proposed_label"] != approval["proposed_label"]
            or proposed["label_pointer"] != approval["label_pointer"]
        ):
            raise ValueError("Reviewed labels or history disagree with source evidence")
        columns = item.get("feature_columns") or [item["feature_column"]]
        ready = encode_history(history, columns, tuple(report["model_feature_columns"]))
        if precutoff_telemetry:
            ready = augment(ready, item, trace)
        if access_telemetry:
            ready = augment_authorization(ready, item, trace, observed=access_telemetry == "observed")
        if consumer_telemetry:
            ready = augment_consumer(ready, item, trace, observed=consumer_telemetry == "observed")
        if route_controller_telemetry:
            ready = augment_route_controller(ready, item, trace, observed=route_controller_telemetry == "observed")
        if rbac_telemetry:
            ready = augment_rbac_structure(ready, item, trace, observed=rbac_telemetry == "observed")
        if dependency_telemetry:
            ready = augment_dependency_check(ready, item, trace, observed=dependency_telemetry == "observed")
        if joint_probe_telemetry:
            ready = augment_joint_probe(ready, item, trace, observed=joint_probe_telemetry == "observed")
        data[item["split"]].append((ready, LABELS[approval["proposed_label"]], item["group_id"]))
    return data


def evaluate(model, records):
    loss = torch.nn.BCEWithLogitsLoss()
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(history) for history, _, _ in records])
        truth = torch.tensor([y for _, y, _ in records])
        wrong = (logits >= 0) != truth.bool()
        normal, fault = truth == 0, truth == 1
        fp, fn = int((wrong & normal).sum()), int((wrong & fault).sum())
        tp, tn = int(fault.sum()) - fn, int(normal.sum()) - fp
        by_group = defaultdict(list)
        for (_, _, group), error in zip(records, wrong.tolist(), strict=True):
            by_group[group].append(not error)
        return {
            "loss": float(loss(logits, truth)), "confusion_matrix": [[tn, fp], [fn, tp]],
            "fault_f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "false_alarm_rate": fp / max(tn + fp, 1),
            "group_mean_accuracy": sum(sum(v) / len(v) for v in by_group.values()) / len(by_group),
        }


def group_folds(records, folds):
    groups = sorted({group for _, _, group in records})
    if not 2 <= folds <= len(groups):
        raise ValueError("Fold count must be between two and the Train group count")
    random.Random(1305).shuffle(groups)
    return tuple(frozenset(groups[index::folds]) for index in range(folds))


def fit_epoch(model, optimizer, records, rng, *, positive_weight=None, sampling_weights=None):
    model.train()
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    sampled = (rng.sample(records, k=len(records)) if sampling_weights is None else
               rng.choices(records, weights=sampling_weights, k=len(records)))
    for frame, target, _ in sampled:
        optimizer.zero_grad()
        objective = loss(model(frame), torch.tensor([target]))
        if not torch.isfinite(objective):
            raise ValueError("Nonfinite training objective")
        objective.backward()
        optimizer.step()


def walk_sampling_weights(records, classes, *, biased):
    """Convert Train graph visits into target sampling weights without changing labels."""
    rng = random.Random(1305)
    support = Counter(classes)
    weights = []
    for (history, _, _), cls in zip(records, classes, strict=True):
        hits = 0
        for frame in history:
            neighbors = [set() for _ in range(len(frame.node_features))]
            for source, target in frame.edge_index.T.tolist():
                neighbors[source].add(target)
                neighbors[target].add(source)
            target_rows = set(frame.target_rows.tolist())
            for _ in range(12):
                node = rng.randrange(len(neighbors))
                walk_bias = biased and rng.random() >= .25
                for _ in range(4):
                    hits += node in target_rows
                    options = sorted(neighbors[node])
                    if options:
                        if walk_bias:
                            node = rng.choices(options, weights=[1 / max(1, len(neighbors[x])) for x in options])[0]
                        else:
                            node = rng.choice(options)
        weight = 1 + hits / (48 * len(history))
        if biased:
            weight *= 1 / math.sqrt(support[cls])
        weights.append(weight)
    mean = sum(weights) / len(weights)
    return [.25 + .75 * weight / mean for weight in weights]


def checked_oof_folds(data, folds):
    if {row[2] for row in data["train"]} & {row[2] for row in data["validation"]}:
        raise ValueError("OOF export detected a Train/Validation group overlap")
    held_out = group_folds(data["train"], folds)
    if any(
        {target for _, target, group in data["train"] if group not in fold} != {0.0, 1.0}
        for fold in held_out
    ):
        raise ValueError("Every OOF fit must contain both approved labels")
    return held_out


def export_oof(data, approved, held_out, epochs, model_columns, use_graph):
    rows = []
    metadata = {
        split: [item for item, _ in approved if item["split"] == split]
        for split in SPLITS
    }
    train_groups = {group for _, _, group in data["train"]}
    validation_groups = {group for _, _, group in data["validation"]}
    partitions = [("train", fold) for fold in held_out] + [("validation", validation_groups)]
    for index, (split, score_groups) in enumerate(partitions):
        fit_groups = train_groups - score_groups
        fit = [row for row in data["train"] if row[2] in fit_groups]
        torch.manual_seed(1305)
        rng = random.Random(1305)
        model = DynamicEntityAnomalyModel(len(model_columns), use_graph=use_graph)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        for _ in range(epochs):
            fit_epoch(model, optimizer, fit, rng)
        model.eval()
        with torch.no_grad():
            for (history, _, group), meta in zip(data[split], metadata[split], strict=True):
                if group not in score_groups:
                    continue
                score = torch.sigmoid(model(history))
                if score.shape != (1,) or not torch.isfinite(score).all():
                    raise ValueError("Nonfinite anomaly score")
                rows.append({
                    **{key: meta[key] for key in KEY},
                    "anomaly_probability": float(score[0]),
                    "fit_partition": index,
                    "training_groups": sorted(fit_groups),
                    "training_policy": "group_oof" if split == "train" else "all_train_fixed_epochs",
                })
    if len(rows) != sum(len(items) for items in data.values()):
        raise ValueError("Missing or duplicate OOF score")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pilot-class", action="append")
    parser.add_argument("--target-class", action="append",
                        help="Restrict a full-floor reviewed run to selected classes")
    parser.add_argument("--sandbox-proxy", action="store_true")
    parser.add_argument("--balance-train-loss", action="store_true")
    parser.add_argument("--precutoff-telemetry", action="store_true")
    parser.add_argument("--access-telemetry", choices=("masked", "observed"))
    parser.add_argument("--consumer-telemetry", choices=("masked", "observed"))
    parser.add_argument("--route-controller-telemetry", choices=("masked", "observed"))
    parser.add_argument("--rbac-telemetry", choices=("masked", "observed"))
    parser.add_argument("--dependency-telemetry", choices=("masked", "observed"))
    parser.add_argument("--joint-probe-telemetry", choices=("masked", "observed"))
    parser.add_argument("--require-joint-probe", action="store_true",
                        help="Block if any selected history window lacks an exact fresh joint probe")
    parser.add_argument("--walk-ablation", action="store_true")
    parser.add_argument("--fixed-positive-weight", type=float)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--oof-folds", type=int)
    parser.add_argument("--oof-model", choices=("gatv2_gru", "gru_only"), default="gatv2_gru")
    args = parser.parse_args()
    if args.pilot_class and args.target_class:
        parser.error("Choose --pilot-class for pilot floors or --target-class for full-cohort floors")
    if (args.precutoff_telemetry or args.access_telemetry or args.consumer_telemetry
            or args.route_controller_telemetry or args.rbac_telemetry or args.dependency_telemetry
            or args.walk_ablation
            or args.fixed_positive_weight is not None) and not args.sandbox_proxy:
        parser.error("These feature and fixed-weight flags are available for sandbox proxy experiments")
    if (args.joint_probe_telemetry and not args.sandbox_proxy
            and args.joint_probe_telemetry != "observed"):
        parser.error("Reviewed runs may use only exact, observed, pre-cutoff joint probes")
    if args.require_joint_probe and args.joint_probe_telemetry != "observed":
        parser.error("--require-joint-probe requires --joint-probe-telemetry observed")
    if args.fixed_positive_weight is not None and (
        not math.isfinite(args.fixed_positive_weight) or args.fixed_positive_weight <= 0 or args.balance_train_loss
    ):
        parser.error("--fixed-positive-weight must be positive and used without --balance-train-loss")
    if args.sandbox_proxy and (
        not args.pilot_class or args.oof_folds
        or args.review.resolve() != (args.dataset / "label-review.csv").resolve()
    ):
        parser.error("--sandbox-proxy requires explicit pilot classes, the original proposal CSV and no OOF export")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.oof_folds is not None and args.oof_folds < 2:
        parser.error("--oof-folds must be at least two")
    protocol = json.loads((ROOT / "configs/gnn12-sandbox-data-protocol-v1.json").read_text(encoding="utf-8-sig"))
    config = json.loads((ROOT / protocol["class_config"]).read_bytes())
    selected_classes = args.pilot_class or args.target_class or config["class_selection"]["selected_classes"]
    classes = set(selected_classes) - {"Host"}
    if not classes:
        parser.error("Select at least one supported entity class")
    prefix = "pilot" if args.pilot_class else "full_cohort"
    floors = {split: protocol[f"minimum_{prefix}_reviewed_groups_per_{split}_cell"] for split in SPLITS}
    try:
        records, report = load_approved(args.dataset, args.review, classes, floors, sandbox_proxy=args.sandbox_proxy)
        data = materialize(records, report, precutoff_telemetry=args.precutoff_telemetry,
                           access_telemetry=args.access_telemetry, consumer_telemetry=args.consumer_telemetry,
                           route_controller_telemetry=args.route_controller_telemetry, rbac_telemetry=args.rbac_telemetry,
                           dependency_telemetry=args.dependency_telemetry,
                           joint_probe_telemetry=args.joint_probe_telemetry,
                           require_joint_probe=args.require_joint_probe)
        folds = checked_oof_folds(data, args.oof_folds) if args.oof_folds else None
    except ValueError as error:
        raise SystemExit(str(error)) from error

    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    model_columns = tuple(report["model_feature_columns"])
    if args.precutoff_telemetry:
        from gnn1_precutoff_telemetry import FEATURES
        model_columns += FEATURES
    if args.access_telemetry:
        from gnn1_precutoff_telemetry import ACCESS_FEATURES
        model_columns += ACCESS_FEATURES
    if args.consumer_telemetry:
        from gnn1_precutoff_telemetry import CONSUMER_FEATURES
        model_columns += CONSUMER_FEATURES
    if args.route_controller_telemetry:
        from gnn1_precutoff_telemetry import HEALTH_FEATURES
        model_columns += HEALTH_FEATURES
    if args.rbac_telemetry:
        from gnn1_precutoff_telemetry import RBAC_FEATURES
        model_columns += RBAC_FEATURES
    if args.dependency_telemetry:
        from gnn1_precutoff_telemetry import DEPENDENCY_FEATURES
        model_columns += DEPENDENCY_FEATURES
    if args.joint_probe_telemetry:
        from gnn1_precutoff_telemetry import JOINT_PROBE_FEATURES
        model_columns += JOINT_PROBE_FEATURES
    positive_weight = None
    if args.balance_train_loss:
        positives = sum(label for _, label, _ in data["train"])
        positive_weight = torch.tensor((len(data["train"]) - positives) / positives)
    elif args.fixed_positive_weight is not None:
        positive_weight = torch.tensor(args.fixed_positive_weight)
    runs = {}
    experiment_arms = (
        (("gatv2_gru_uniform_walk", True, False),
         ("gatv2_gru_biased_walk", True, True)) if args.walk_ablation else
        (("gru_only", False, None), ("gatv2_gru", True, None))
    )
    train_classes = [item["target_entity_class"] for item, _ in records if item["split"] == "train"]
    for tag, graph, biased_walk in experiment_arms:
        weights = (None if biased_walk is None else
                   walk_sampling_weights(data["train"], train_classes, biased=biased_walk))
        torch.manual_seed(1305)
        rng = random.Random(1305)
        model = DynamicEntityAnomalyModel(len(model_columns), use_graph=graph)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        best, history = None, []
        path = args.output / f"{tag}.pt"
        for epoch in range(1, args.epochs + 1):
            fit_epoch(model, optimizer, data["train"], rng, positive_weight=positive_weight, sampling_weights=weights)
            val = evaluate(model, data["validation"])
            history.append({"epoch": epoch, **val})
            rank = (val["fault_f1"], -val["false_alarm_rate"], -val["loss"])
            if best is None or rank > best:
                best = rank
                torch.save({"state": model.state_dict(), "epoch": epoch,
                            "feature_columns": model_columns, "use_graph": graph}, path)
        runs[tag] = {"history": history, "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    oof = None
    if folds:
        predictions = export_oof(data, records, folds, args.epochs, model_columns,
                                 args.oof_model == "gatv2_gru")
        blob = "".join(json.dumps(row) + "\n" for row in predictions).encode()
        (args.output / "gnn1-scores-for-gnn2.jsonl").write_bytes(blob)
        oof = {"rows": len(predictions), "sha256": hashlib.sha256(blob).hexdigest(),
               "folds": args.oof_folds, "fixed_epochs": args.epochs, "model": args.oof_model}
    (args.output / "report.json").write_text(json.dumps({
        "status": "trained_sandbox_proxy_pilot" if args.sandbox_proxy else "trained_supervised_development",
        "test_materialized": False, "seed": 1305,
        "classes": sorted(classes),
        ("candidate_group_floors" if args.sandbox_proxy else "independent_group_floors"): floors,
        "records_by_split": {split: len(rows) for split, rows in data.items()},
        "history_sha256": report["history_sha256"],
        "train_positive_weight": float(positive_weight) if positive_weight is not None else None,
        "precutoff_telemetry": args.precutoff_telemetry,
        "access_telemetry": args.access_telemetry,
        "consumer_telemetry": args.consumer_telemetry,
        "route_controller_telemetry": args.route_controller_telemetry,
        "rbac_telemetry": args.rbac_telemetry,
        "dependency_telemetry": args.dependency_telemetry,
        "joint_probe_telemetry": args.joint_probe_telemetry,
        "require_joint_probe": args.require_joint_probe,
        "walk_ablation": args.walk_ablation,
        "review_sha256": hashlib.sha256(args.review.read_bytes()).hexdigest(), "runs": runs,
        "scores_for_gnn2": oof,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
