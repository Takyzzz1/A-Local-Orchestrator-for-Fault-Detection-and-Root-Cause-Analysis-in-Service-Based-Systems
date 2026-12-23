"""Summarize the registered grid on inner development folds only."""
import ast
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import argparse


def main(folder):
    rows = defaultdict(lambda: defaultdict(list))
    with (folder / "RESULTS.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["system"] != "all" or r["method"] not in ("L0", "GATv2"):
                continue
            key = tuple(r[k] for k in ("axis","outer","width","variant","depth","condition","seed"))
            rows[key][int(r["grid"])].append(float(ast.literal_eval(r["metrics_value_ci95"])[0][0]))
    chosen = {}
    with (folder / "DEV_GRID_SELECTION.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["axis","outer","width","variant","depth","condition","seed","grid","mean_inner_score","inner_folds"])
        for key, scores in sorted(rows.items()):
            expected = 2 if key[0] == "system" else 10
            if len(scores) != 2 or any(len(s) != expected for s in scores.values()):
                raise RuntimeError(f"Missing registered grid evaluation: {key}")
            winner = max(scores, key=lambda g: (mean(scores[g]), -g))
            chosen[key] = winner
            writer.writerow([*key,winner,mean(scores[winner]),expected])
    summarize_pairs(folder, chosen)
    select_scores(folder, chosen)


def select_scores(folder, chosen):
    """Export baseline scores and values at the selected real-edge grid."""
    with (folder / "RESULTS.csv").open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        with (folder / "DEV_SCORES_SELECTED.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if folder.name.startswith("gnn2-") and row["method"] == "simple":
                    continue
                if row["grid"]:
                    key = tuple(row[field] for field in ("axis","outer","width","variant","depth"))
                    if chosen[(*key, "graph", row["seed"])] != int(row["grid"]):
                        continue
                writer.writerow(row)


def summarize_pairs(folder, chosen):
    """Retain within-stratum paired contrasts for the selected real-edge grid."""
    groups = defaultdict(list)
    path = folder / "PAIRED.csv"
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        selected = []
        for row in reader:
            key = tuple(row[field] for field in ("axis","outer","width","variant","depth"))
            lookup = (*key, "graph", row["seed"])
            if chosen[lookup] != int(row["grid"]):
                continue
            selected.append(row)
            stratum = tuple(row[field] for field in ("system","width","variant","depth","comparison"))
            groups[stratum].append(ast.literal_eval(row["delta_value_ci95"]))
    if not selected:
        raise RuntimeError(f"No paired results selected from {path}")
    with (folder / "DEV_PAIRED_SELECTED.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    metric_names = ("AUC","FAR") if folder.name.startswith("gnn1-") else ("Hit@1","Hit@3","MRR")
    with (folder / "DEV_PAIRED_SUMMARY.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["system","width","variant","depth","comparison","metric","mean_delta",
                         "split_seed_count","ci_positive_count","ci_negative_count","ci_includes_zero_count"])
        for key, contrasts in sorted(groups.items()):
            for index, metric in enumerate(metric_names):
                per_split = [values[index] for values in contrasts]
                positive = sum(lo > 0 for _,lo,_ in per_split)
                negative = sum(hi < 0 for _,_,hi in per_split)
                writer.writerow([*key,metric,mean(point for point,_,_ in per_split),len(per_split),
                                 positive,negative,len(per_split)-positive-negative])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
