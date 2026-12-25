"""Compare two frozen access-feature arms and verify capture provenance."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_gnn1_proxy_followup import KEY, MODELS, index, paired_intervals, read_rows
from diagnose_gnn1_sandbox_proxy import metrics


def captures(bundle, *, kind="access"):
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    if manifest["test_materialized"] is not False:
        raise ValueError("Capture manifest is outside development scope")
    groups, observations = {}, Counter()
    for filename, digest in manifest["files"].items():
        source = bundle / filename
        if source.resolve().parent != bundle.resolve():
            raise ValueError("Capture path escapes the bundle")
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Capture checksum mismatch")
        trace = json.loads(raw)
        group, split = trace["group_id"], trace["split"]
        if split not in ("train", "validation") or group in groups:
            raise ValueError("Unexpected or repeated capture group")
        groups[group] = split
        probe_key = "early_authorization_observations" if kind == "access" else "early_consumer_observations"
        for phase, probe in trace[probe_key].items():
            captured = trace["phases"][phase]
            witness = captured["confirmed"]
            same_entity = (
                probe["service_account_uid"] == witness["entities"]["ServiceAccount"]
                and type(probe["permission_allowed"]) is bool
                if kind == "access" else
                (probe["config_uid"], probe["pod_uid"]) == (witness["config_uid"], witness["pod_uid"])
                and type(probe["pod_ready"]) is bool
            )
            if (not same_entity or not probe["observed_at"] <= probe["available_at"] < captured["frames"][0]["cutoff"]
                    < witness["observed_at"] <= witness["available_at"] < witness["prediction_time"]):
                raise ValueError("Probe is not an earlier exact-UID observation")
            observations[split] += 1
    return groups, observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("masked", "observed", "bundle", "historical-misses", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    arms = (args.masked, args.observed)
    runs = [json.loads((arm / "report.json").read_bytes()) for arm in arms]
    for key in ("review_sha256", "history_sha256", "seed", "classes", "records_by_split",
                "train_positive_weight", "precutoff_telemetry"):
        if runs[0][key] != runs[1][key]:
            raise ValueError(f"Ablation arms differ in {key}")
    for name, run in zip(("masked", "observed"), runs, strict=True):
        if (run["access_telemetry"] != name or run["test_materialized"] is not False
                or any(len(model["history"]) != 5 for model in run["runs"].values())):
            raise ValueError("Expected the predeclared five-epoch development arms")
    groups, observations = captures(args.bundle)
    old_misses = read_rows(args.historical_misses)
    historical_overlap = sum(row["group_id"] in groups for row in old_misses)
    predictions = [read_rows(arm / "validation" / "validation-predictions.csv") for arm in arms]
    diagnostics = [json.loads((arm / "validation" / "report.json").read_bytes()) for arm in arms]
    comparison = {}
    for model in MODELS:
        left, right = [index([row for row in rows if row["model"] == model]) for rows in predictions]
        keys = list(left)
        if set(keys) != set(right) or any(key[0] != "validation" for key in keys):
            raise ValueError("Ablation predictions differ in Validation identities")
        labels = np.array([int(left[key]["reference_label"]) for key in keys])
        if not all(right[key]["reference_label"] == left[key]["reference_label"] for key in keys):
            raise ValueError("Ablation labels differ")
        scores = [np.array([float(arm[key]["score"]) for key in keys]) for arm in (left, right)]
        compare = paired_intervals(labels, scores, np.array([key[1] for key in keys]))
        compare["model_order"] = ["old_features", "old_plus_access"]
        compare["access_minus_old"] = [-value for value in compare.pop("gru_minus_gat")]
        lower, upper = compare.pop("gru_minus_gat_interval_95")
        compare["access_minus_old_interval_95"] = [[-value for value in upper], [-value for value in lower]]
        selected = [i for i, key in enumerate(keys)
                    if left[key]["target_entity_class"] == "ServiceAccount" and key[1] in groups]
        compare["new_serviceaccount_at_global_threshold"] = [
            metrics(labels[selected].tolist(), score[selected].tolist(),
                    diag["models"][model]["validation_false_alarm_budgets"]["0.1"]["threshold"])
            for score, diag in zip(scores, diagnostics, strict=True)
        ]
        comparison[model] = compare
    report = {
        "test_materialized": False, "label_status": "sandbox proxy pending independent review",
        "train_positive_weight": runs[0]["train_positive_weight"],
        "records_by_split": runs[0]["records_by_split"], "capture_groups": dict(Counter(groups.values())),
        "access_observations": dict(observations), "historical_miss_direct_group_matches": historical_overlap,
        "historical_misses_targeting_serviceaccount": sum(row["target_entity_class"] == "ServiceAccount" for row in old_misses),
        "comparison": comparison,
    }
    output = json.dumps(report, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(output)


if __name__ == "__main__":
    main()
