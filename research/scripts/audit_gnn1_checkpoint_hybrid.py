"""Compare frozen GRU checkpoints and measure a direct-check override on shared Validation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from analyze_gnn1_proxy_followup import KEY, index, read_rows
from diagnose_gnn1_sandbox_proxy import metrics, write_csv
from gnn1_precutoff_telemetry import dependency_check_at


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "histories", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "results"
    reports = [json.loads((path / "report.json").read_bytes()) for path in (args.old, args.new)]
    if any(report["test_materialized"] is not False for report in reports):
        raise ValueError("Only development Validation reports are allowed")
    thresholds = [report["models"]["gru_only"]["validation_false_alarm_budgets"]["0.1"]["threshold"]
                  for report in reports]
    old, new = [
        index([row for row in read_rows(path / "validation-predictions.csv") if row["model"] == "gru_only"])
        for path in (args.old, args.new)
    ]
    history_path = args.histories / "entity-histories.jsonl"
    manifest = json.loads((args.histories / "report.json").read_bytes())
    raw = history_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["history_sha256"] or manifest["test_materialized"] is not False:
        raise ValueError("Histories differ from their development manifest")
    histories = {}
    for line in raw.splitlines():
        item = json.loads(line)
        if item["split"] == "validation":
            key = tuple(str(item[field]) for field in KEY)
            if key in histories:
                raise ValueError("Duplicate history identity")
            histories[key] = item
    if not old.keys() <= new.keys() or not old.keys() <= histories.keys():
        raise ValueError("Missing shared Validation identity")
    rows = []
    for key, a in old.items():
        b, history = new[key], histories[key]
        for field in ("reference_label", "target_entity_class", "source_sha256", "label_pointer"):
            if a[field] != b[field]:
                raise ValueError("The shared target or source changed")
        if a["split"] != "validation" or a["source_sha256"] != history["source_sha256"]:
            raise ValueError("Unexpected split or history lineage")
        cls = a["target_entity_class"]
        decision = None
        if cls in ("Certificate", "HorizontalPodAutoscaler"):
            source = (root / history["source_bundle"] / history["source_file"]).resolve()
            if source.parent.parent != root.resolve():
                raise ValueError("Evidence path escapes the results directory")
            blob = source.read_bytes()
            if hashlib.sha256(blob).hexdigest() != history["source_sha256"]:
                raise ValueError("Raw evidence hash mismatch")
            trace = json.loads(blob)
            if (trace["split"], trace["group_id"]) != (history["split"], history["group_id"]):
                raise ValueError("Evidence split or group mismatch")
            window = history["windows"][-1]
            if window["cutoff"] > history["prediction_time"]:
                raise ValueError("Dependency observation crosses the prediction cutoff")
            decision = dependency_check_at(trace, history, window)
        score_a, score_b = float(a["score"]), float(b["score"])
        call_a, call_b = score_a >= thresholds[0], score_b >= thresholds[1]
        hybrid = call_a or decision is False
        rows.append({
            **dict(zip(KEY, key)), "entity_class": cls, "label": int(a["reference_label"]),
            "v12_score": score_a, "v13_score": score_b, "v12_alert": int(call_a), "v13_alert": int(call_b),
            "dependency_state": "missing" if decision is None else "ok" if decision else "failed",
            "hybrid_alert": int(hybrid), "source_bundle": a["source_bundle"],
            "source_file": a["source_file"], "source_sha256": a["source_sha256"],
        })
    labels = [row["label"] for row in rows]
    comparison = {name: metrics(labels, [row[f"{name}_alert"] for row in rows], 0.5)
                  for name in ("v12", "v13", "hybrid")}
    changes = Counter(
        (row["entity_class"], "fault" if row["label"] else "normal",
         "gained_alert" if row["v13_alert"] else "lost_alert")
        for row in rows if row["v12_alert"] != row["v13_alert"]
    )
    report = {
        "label_status": "sandbox proxy pending independent review", "test_materialized": False,
        "shared_validation_samples": len(rows), "validation_groups": len({row["group_id"] for row in rows}),
        "frozen_thresholds": dict(zip(("v12", "v13"), thresholds)),
        "hybrid_policy": "v12 alert OR failed exact-entity dependency check available before the last frame cutoff",
        "metrics": comparison,
        "changes_by_class": [
            {"entity_class": cls, "label": label, "change": change, "count": count}
            for (cls, label, change), count in sorted(changes.items())
        ],
        "dependency_coverage": dict(Counter(row["dependency_state"] for row in rows
                                            if row["entity_class"] in ("Certificate", "HorizontalPodAutoscaler"))),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "paired-predictions.csv", rows)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
