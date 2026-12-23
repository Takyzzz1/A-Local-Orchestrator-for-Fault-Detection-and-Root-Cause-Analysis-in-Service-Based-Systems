"""Materialize exact, pre-cutoff consumer observations alongside frozen GNN1 histories."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

def consumer_state(frame, observation, target, cutoff):
    observed, available = observation["observed_at"], observation["available_at"]
    if not observed <= available < cutoff or observation["config_uid"] != target:
        return "missing"
    objects = {item["uid"]: item for item in frame["objects"]}
    config = objects.get(target)
    pod = objects.get(observation["pod_uid"])
    if not config or not pod or config["kind"] not in ("ConfigMap", "Secret") or pod["kind"] != "Pod":
        return "missing"
    if (pod["namespace"] != config["namespace"]
            or not any(ref["kind"] == config["kind"] and ref["name"] == config["name"]
                       for ref in pod["fixture_references"])):
        return "missing"
    if observation["pod_ready"] is True:
        return "ready"
    if observation["pod_ready"] is False and observation["waiting_reason"] == "CreateContainerConfigError":
        return "config_startup_error"
    return "missing"


def select_consumer_state(frame, observations, target, cutoff):
    options = []
    for tag, obs in observations.items():
        if not cutoff - 60 <= obs["observed_at"] <= obs["available_at"] < cutoff:
            continue
        state = consumer_state(frame, obs, target, cutoff)
        if state != "missing":
            options.append((obs["available_at"], state, tag, obs))
    return max(options, key=lambda option: option[0]) if options else (None, "missing", "", {})


def main():
    from diagnose_gnn1_sandbox_proxy import write_csv
    from train_gnn1_dynamic_reviewed import ROOT, load_approved, materialize

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_report = json.loads((args.dataset / "report.json").read_bytes())
    reviews = args.dataset / "label-review.csv"
    records, report = load_approved(args.dataset, reviews, set(source_report["classes"]),
                                    {"train": 1, "validation": 1}, sandbox_proxy=True)
    materialize(records, report)
    rows = []
    counts = Counter()
    groups = set()
    for item, review in records:
        if item["target_entity_class"] not in {"ConfigMap", "Secret"}:
            continue
        raw = (ROOT / "results" / item["source_bundle"] / item["source_file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["source_sha256"]:
            raise ValueError("Context evidence checksum changed")
        trace = json.loads(raw)
        if not trace.get("early_consumer_observations"):
            continue
        phase = review["label_pointer"].split("/")[2]
        observations = trace["early_consumer_observations"]
        confirmed = trace["phases"][phase]["confirmed"]
        frames = trace["phases"][phase]["frames"]
        groups.add((item["split"], item["group_id"]))
        for i, frame in enumerate(frames):
            cutoff = item["windows"][i]["cutoff"]
            if cutoff != frame["cutoff"] or not cutoff < confirmed["observed_at"] <= confirmed["available_at"] < item["prediction_time"]:
                raise ValueError("Terminal label witness overlaps the feature window")
            _, state, tag, evidence = select_consumer_state(frame, observations, item["target_entity_id"], cutoff)
            counts[item["split"], item["target_entity_class"], state] += 1
            rows.append({
                "split": item["split"], "group_id": item["group_id"],
                "entity_class": item["target_entity_class"], "target_uid": item["target_entity_id"],
                "prediction_time": item["prediction_time"], "frame_cutoff": cutoff,
                "context_pod_uid": evidence.get("pod_uid", ""), "consumer_state": state,
                "observed_at": evidence.get("observed_at", ""), "available_at": evidence.get("available_at", ""),
                "source_bundle": item["source_bundle"], "source_file": item["source_file"],
                "source_sha256": item["source_sha256"],
                "feature_pointer": f"/early_consumer_observations/{tag}" if tag else "",
            })
    if not rows:
        raise ValueError("No captured configuration consumer observations")
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "consumer-context.csv", rows)
    (args.output / "report.json").write_text(json.dumps({
        "test_materialized": False, "formal_training_authorized": False,
        "label_status": "sandbox proxy pending independent review",
        "replayed_candidate_labels": len(records), "window_seconds": 60,
        "groups_by_split": dict(Counter(split for split, _ in groups)),
        "context_rows": len(rows), "history_sha256": report["history_sha256"],
        "independently_approved_labels": report["approved_labels"],
        "counts": [{"split": split, "class": cls, "state": state, "windows": n}
                   for (split, cls, state), n in sorted(counts.items())],
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
