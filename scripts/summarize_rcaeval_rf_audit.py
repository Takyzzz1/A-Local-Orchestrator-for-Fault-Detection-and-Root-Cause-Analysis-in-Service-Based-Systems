"""Summarize the grouped RCAEval RF audit after every outer scope finishes."""
import csv
import json
from collections import defaultdict
from statistics import mean

import audit_rcaeval_rf as audit
import run_rcaeval_nested_dev as pilot


def main():
    out = audit.BASE / "rf-leakage-audit"
    path = out / "RESULTS.csv"
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    scope = {(r["axis"], r["outer"], r["task"], r["inner"]) for r in rows}
    if len(scope) != 140:
        raise ValueError(f"Only {len(scope)} of 140 audit split/task combinations are present")
    summary = {}
    for task in ("GNN1", "GNN2"):
        scores, importance = defaultdict(list), defaultdict(list)
        for r in rows:
            if r["task"] != task:
                continue
            scores[r["method"]].append(float(r["score"]))
            if r["method"] == "RF_without_none":
                for name, value in json.loads(r["importance"]).items():
                    importance[name].append(value)
        reference = mean(scores["RF_without_none"])
        for name, values in scores.items():
            expected = 70 if name.startswith("rule") else 210
            if len(values) != expected:
                raise ValueError(f"Incomplete {task}: {name}")
        summary[task] = {
            "mean_scores": {k: mean(v) for k, v in scores.items()},
            "ablation_drop": {k.removeprefix("RF_without_"): reference-mean(v)
                              for k, v in scores.items() if k.startswith("RF_without_") and k != "RF_without_none"},
            "impurity_importance": {k: mean(v) for k, v in importance.items()},
        }
    summary["results_sha256"] = pilot.common.digest(path)
    summary["scope_task_inner_count"] = len(scope)
    pilot.common.write_json(out / "AUDIT_COMPLETE.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
