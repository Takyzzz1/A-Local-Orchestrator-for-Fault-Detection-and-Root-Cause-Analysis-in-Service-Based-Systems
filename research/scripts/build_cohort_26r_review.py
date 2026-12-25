"""Build the development-only label inventory, playbook and review sample."""

import csv
import hashlib
import json
from collections import Counter, defaultdict, deque

from initialize_cohort_26r import COHORT, ROOT, RUN, family, row_key
from run_dec04_gnn0_resolver import locator_class

REVIEW = ROOT / "review"
KEY = ("split", "group_id", "target_entity_id", "prediction_time")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    dev = COHORT / "partition/dev"
    protocol = json.loads((RUN / "preregistered.json").read_text())
    for name in ("entity-histories.jsonl", "label-review.csv"):
        content = (dev / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != protocol["partition_sha256"][f"dev/{name}"]:
            raise ValueError(f"Development artifact hash mismatch: {name}")
    source = {row_key(row): row for row in read_csv(dev / "label-review.csv")}
    actions = {
        kind: row["action_id"]
        for row in read_csv(REVIEW / "ACTION_PLAYBOOK.csv")
        for kind in row["applicable_kinds"].split("|")
    }
    strata = defaultdict(list)
    incident_actions = defaultdict(set)
    labels = []
    context = Counter()
    with (dev / "entity-histories.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row_key(row)
            meta = source[key]
            kind = row["target_entity_class"]
            phase = meta["proposed_label"]
            bundle = row["source_bundle"]
            own = [(window, window["telemetry_by_entity"].get(row["target_entity_id"]))
                   for window in row["windows"]]
            valid = [entry for window, entry in own
                     if entry and entry["observed_at"] <= entry["available_at"] <= window["cutoff"]]
            locators = {entry.get("source_locator") for entry in valid} - {None, ""}
            parsed = {locator_class(locator) for locator in locators}
            context.update({
                "dev_rows": 1,
                "at_least_one_cutoff_valid_target_observation": bool(valid),
                "at_least_one_target_source_locator": bool(locators),
                "unambiguous_supported_api_locator_syntax": len(parsed) == 1 and None not in parsed,
                "at_least_one_nonempty_target_feature_values": any(entry["feature_values"] for entry in valid),
            })
            label = dict(zip(KEY, key))
            label.update(kind=kind, kind_label_source="generator-truth",
                         fault=phase, fault_label_source="rule-derived",
                         root="", root_label_source="", impact="", impact_label_source="",
                         action=actions[kind] if phase == "fault" else "",
                         action_label_source="playbook" if phase == "fault" else "",
                         review_status="pending",
                         source_bundle=bundle, source_file=row["source_file"],
                         source_sha256=row["source_sha256"], label_pointer=meta["label_pointer"])
            labels.append(label)
            if label["action"]:
                incident_actions[bundle, row["source_file"], row["group_id"]].add(label["action"])
            review = dict(review_id=hashlib.sha256(json.dumps(key).encode()).hexdigest(),
                          family=family(bundle), **label, reviewer_id="", reviewed_at="",
                          verdict="", review_evidence="")
            strata[(review["family"], kind, phase)].append(review)

    queues = [deque(sorted(rows, key=lambda row: row["review_id"])) for _, rows in sorted(strata.items())]
    sample = []
    while len(sample) < 156:
        for queue in queues:
            if queue and len(sample) < 156:
                sample.append(queue.popleft())
    write_csv(REVIEW / "review_sheet.csv", sample)
    write_csv(COHORT / "partition/dev/task_labels.csv", labels)
    incidents = [
        dict(source_bundle=bundle, source_file=file, group_id=group, action_ids="|".join(sorted(ids)),
             label_source="playbook", review_status="pending", condition="candidate kind has fault-phase witness")
        for (bundle, file, group), ids in sorted(incident_actions.items())
    ]
    write_csv(COHORT / "partition/dev/incident_actions.csv", incidents)
    summary = {
        "labels": {
            task: dict(Counter(row[f"{task}_label_source"] or "unavailable" for row in labels))
            for task in ("kind", "fault", "root", "impact", "action")
        },
        "playbook_incidents": len(incidents),
        "review_sample_rows": len(sample),
        "review_sample_strata": len({(row["family"], row["kind"], row["fault"]) for row in sample}),
        "human_signed": 0,
        "context_counts": context,
    }
    paths = (REVIEW / "ACTION_PLAYBOOK.csv", REVIEW / "review_sheet.csv",
             dev / "task_labels.csv", dev / "incident_actions.csv")
    summary["sha256"] = {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }
    (RUN / "PHASE1.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
