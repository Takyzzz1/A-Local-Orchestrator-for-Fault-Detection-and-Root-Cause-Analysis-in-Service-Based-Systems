"""Run versioned development collection, replay, GNN1 training and GNN2 preflight."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BASE_NAME = "gnn1-v8-joint-telemetry-histories-v13"
BASE_RUN = "gnn1-v8-dependency-observed-v1"
COLLECTORS = {
    "rbac": ("collect_gnn12_access_outcomes_sandbox.py", ["--entity-history"], ("ServiceAccount", "Role", "RoleBinding")),
    "traffic": ("collect_gnn12_joint_topology_sandbox.py", ["--telemetry"], ("Gateway", "Ingress", "NetworkPolicy")),
    "hpa_namespace": ("collect_gnn12_joint_topology_sandbox.py",
                      ["--telemetry"] + [arg for cls in ("hpa", "namespace")
                                         for split, count in (("train", 3), ("validation", 2))
                                         for _ in range(count) for arg in ("--case", f"{cls}:{split}")],
                      ("HorizontalPodAutoscaler", "Namespace")),
    "configuration": ("collect_gnn12_config_outcomes_sandbox.py", ["--entity-history"], ("ConfigMap", "Secret")),
    "controller": ("collect_gnn12_controller_outcomes_sandbox.py", ["--entity-history"], ("DaemonSet", "StatefulSet")),
    "route": ("collect_gnn12_route_outcomes_sandbox.py", ["--runtime-metrics"], ("Route",)),
    "tls": ("collect_gnn12_tls_outcomes_sandbox.py", ["--runtime-metrics"], ("Certificate", "Application", "Task")),
}
FEATURE_FLAGS = ["--precutoff-telemetry"] + [arg for family in (
    "access", "consumer", "route-controller", "rbac", "dependency", "joint-probe"
) for arg in (f"--{family}-telemetry", "observed")]


def read_json(path):
    return json.loads(path.read_bytes())


def run(log, script, *args, allow_failure=False, timeout=2700):
    command = [sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, args)]
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} {subprocess.list2cmdline(command)}\n")
        stream.flush()
        try:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
        stream.write(f"Exit {code}\n")
    if code and not allow_failure:
        raise RuntimeError(f"{script} exited with {code}")
    return code


def prediction_key(row):
    return tuple(row[field] for field in ("split", "group_id", "target_entity_id", "prediction_time"))


def score_run(diagnostics, anchor, rare_classes):
    report = read_json(diagnostics / "report.json")
    with (diagnostics / "validation-predictions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    models = {}
    for model, entry in report["models"].items():
        point = entry["validation_false_alarm_budgets"]["0.1"]
        anchor_rows = [row for row in rows if row["model"] == model and prediction_key(row) in anchor]
        if len(anchor_rows) != len(anchor):
            raise ValueError("Fixed benchmark identities changed")
        alarms = [row for row in anchor_rows if float(row["score"]) >= point["threshold"]]
        faults = sum(row["reference_label"] == "1" for row in anchor_rows)
        tp = sum(row["reference_label"] == "1" for row in alarms)
        fp = len(alarms) - tp
        rare = [row for row in anchor_rows if row["target_entity_class"] in rare_classes]
        rare_faults = sum(row["reference_label"] == "1" for row in rare)
        rare_tp = sum(row["reference_label"] == "1" and float(row["score"]) >= point["threshold"] for row in rare)
        models[model] = {
            "validation": point, "pr_auc": entry["pr_auc_trapezoid"],
            "fixed_anchor": {"tp": tp, "fp": fp, "faults": faults, "normals": len(anchor_rows) - faults,
                             "recall": tp / faults, "false_alarm_rate": fp / (len(anchor_rows) - faults)},
            "rare_entity_classes": {"faults": rare_faults, "detected": rare_tp,
                                    "recall": rare_tp / rare_faults if rare_faults else None},
        }
    best = max((name for name in models if name.startswith("gatv2_gru")), key=lambda name: (
        models[name]["fixed_anchor"]["false_alarm_rate"] <= .10,
        models[name]["fixed_anchor"]["recall"], models[name]["pr_auc"],
    ))
    threshold = models[best]["validation"]["threshold"]
    misses = Counter(row["target_entity_class"] for row in rows if row["model"] == best
                     and row["reference_label"] == "1" and float(row["score"]) < threshold)
    return best, models, misses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--hours", type=float, default=7)
    args = parser.parse_args()
    if not args.job_id.isalnum() or not 0 < args.hours <= 24:
        parser.error("Use an alphanumeric job ID and a positive time budget up to 24 hours")
    workspace = RESULTS / f"gnn12-overnight-{args.job_id}"
    workspace.mkdir(exist_ok=False)
    log, status = workspace / "run.log", workspace / "status.json"
    deadline = time.monotonic() + args.hours * 3600
    base = RESULTS / BASE_NAME
    source = read_json(base / "report.json")
    classes = source["classes"]
    if len(classes) != 26 or source["test_materialized"] is not False:
        raise ValueError("Expected the frozen 26-class development cohort")
    exclusions = set()
    bundles = list(source["source_manifests_sha256"])
    baseline_diagnostics = RESULTS / BASE_RUN / "validation"
    with (baseline_diagnostics / "validation-predictions.csv").open(newline="", encoding="utf-8") as stream:
        anchor = {prediction_key(row) for row in csv.DictReader(stream) if row["model"] == "gatv2_gru"}
    with (base / "label-review.csv").open(newline="", encoding="utf-8") as stream:
        support = Counter(row["target_entity_class"] for row in csv.DictReader(stream) if row["split"] == "train")
    rare_classes = sorted(classes, key=lambda name: (support[name], name))[:7]
    baseline_model, baseline_metrics, misses = score_run(baseline_diagnostics, anchor, rare_classes)
    state = {"status": "running", "test_materialized": False, "scope": "GNN1 sandbox proxy, formal gates separate",
             "fixed_validation_anchor_rows": len(anchor), "rounds": [], "gnn1_official": "pending",
             "gnn2_official": "pending", "rare_classes_lowest_train_support": rare_classes,
             "best_proxy": {"model": baseline_model, "run": str(RESULTS / BASE_RUN),
                            **baseline_metrics[baseline_model]["fixed_anchor"]}}

    def save():
        temporary = status.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(status)

    save()
    try:
        while len(exclusions) < len(COLLECTORS) and time.monotonic() < deadline:
            family = max((name for name in COLLECTORS if name not in exclusions),
                         key=lambda name: sum(misses[cls] for cls in COLLECTORS[name][2]))
            exclusions.add(family)
            script, flags, _ = COLLECTORS[family]
            tag = f"overnight-{args.job_id}-{len(exclusions):02d}"
            capture = RESULTS / f"gnn12-{tag}-{family}"
            record = {"family": family, "stage": "collecting", "bundle": capture.name}
            state["rounds"].append(record)
            save()
            code = run(log, script, "--execute", *flags, "--output", capture, allow_failure=True, timeout=1200)
            manifest = capture / "manifest.json"
            if code or not manifest.is_file() or not read_json(manifest)["files"]:
                record["stage"] = "capture_failed"
                save()
                continue
            bundles.append(capture.name)
            dataset = workspace / f"{tag}-dataset"
            bundle_args = [arg for name in bundles for arg in ("--bundle", RESULTS / name)]
            record["stage"] = "validating_data"
            save()
            run(log, "build_gnn1_joint_telemetry_history.py", *bundle_args, "--runtime-features", "--output", dataset)
            review = dataset / "label-review.csv"
            audit = workspace / f"{tag}-ranking-readiness"
            run(log, "audit_gnn12_remaining_evidence.py", "--histories", dataset, "--output", audit)
            rank = read_json(audit / "report.json")
            state["gnn2_official"] = {"status": "blocked", "audit": str(audit),
                                      "approved_roots": rank["gnn2_independently_approved_roots"],
                                      "reviewed_causal_edges": rank["gnn2_independently_reviewed_causal_edges"],
                                      "candidate_scope": "Deployment/TLS review only"}
            state["gnn1_official"] = {"status": "blocked", "approved_labels": read_json(dataset / "report.json")["approved_labels"]}
            record["stage"] = "training_proxy_gnn1"
            save()
            trial = workspace / f"{tag}-gnn1"
            class_flags = [arg for label in classes for arg in ("--pilot-class", label)]
            run(log, "train_gnn1_dynamic_reviewed.py", "--dataset", dataset, "--review", review, *class_flags,
                "--sandbox-proxy", "--walk-ablation", *FEATURE_FLAGS, "--fixed-positive-weight", "1.7878787517547607",
                "--epochs", 5, "--output", trial)
            diagnostic = trial / "validation"
            run(log, "diagnose_gnn1_sandbox_proxy.py", "--dataset", dataset, "--run", trial, "--output", diagnostic)
            best, metrics, misses = score_run(diagnostic, anchor, rare_classes)
            record.update(stage="finished", best_model=best, metrics=metrics, run=str(trial))
            fixed = metrics[best]["fixed_anchor"]
            if fixed["false_alarm_rate"] <= .10 and fixed["recall"] > state["best_proxy"]["recall"]:
                state["best_proxy"] = {"model": best, "run": str(trial), **fixed}
            save()
        state["status"] = "finished"
        state["stop_reason"] = "time budget" if time.monotonic() >= deadline else "planned collector families exhausted"
    except Exception as error:
        state["status"] = "failed"
        state["stop_reason"] = str(error)
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
