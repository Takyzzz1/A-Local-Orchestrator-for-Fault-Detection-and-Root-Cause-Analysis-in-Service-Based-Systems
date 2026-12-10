"""Audit GNN application inputs without reading sealed RCAEval targets."""
import csv
import json
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import replay_rcaeval_blind_dev as blind
from prepare_rcaeval_phase1 import canonical, kind, opaque

OUT = blind.BASE / "gnn-app"
FLOOR = -300
WIDTH = 30
ONSET_WIDTH = 15
ONSET_THRESHOLD = 3


def write_csv(name, entries):
    with (OUT / name).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def scan_tables(seal, key, cases):
    """Inspect feature columns only; this pass does not look up labels."""
    present = defaultdict(Counter)
    output = OUT / "DIAGNOSIS_UNLABELED.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for manifest in sorted(blind.BASE.glob("parquet-*/validation.json")):
            subset = manifest.parent.name.removeprefix("parquet-")
            for row in blind.read(manifest)["cases"]:
                blind.phase.pilot.check_resources(blind.BASE)
                system, ds, identifier, injection = (
                    row[k] for k in ("system", "dataset", "case_id", "inject_time_unix_s")
                )
                case = opaque(key, identifier)
                if case not in cases:
                    continue
                folder = manifest.parent / f"dataset={ds}" / f"system={system}" / f"case_id={identifier}"
                entry = row["tables"]["data.csv" if ds == "RE1" else "metrics.csv"]
                metric_file = folder / ("data.parquet" if ds == "RE1" else "metrics.parquet")
                metric = pq.ParquetFile(metric_file)
                names = metric.schema_arrow.names
                present[subset]["cases"] += 1
                present[subset]["metric_node_cases"] += any("_node-" in name.lower() for name in names)
                for table_label, file in (("logs", "logs.parquet"), ("traces", "traces.parquet")):
                    path = folder / file
                    original = row["tables"].get(table_label + ".csv", {}).get("columns", [])
                    present[subset][f"source_{table_label}_pod_node_cases"] += {"pod_name", "node_name"} <= set(original)
                    if path.exists():
                        schema = pq.ParquetFile(path).schema_arrow.names
                        present[subset][f"{table_label}_files"] += 1
                        present[subset][f"retained_{table_label}_pod_node_cases"] += {"pod_name", "node_name"} <= set(schema)
                view = blind.read(blind.phase.pilot.common.verified(blind.SOURCE, seal, f"inputs/{case}.json"))
                lookup = {n["id"]: n for n in view["nodes"]}
                onset = {}
                for nid, node in lookup.items():
                    frames = node["frames"][str(ONSET_WIDTH)]
                    onset[nid] = next((i * ONSET_WIDTH for i, frame in enumerate(frames)
                                       if any(v is not None and v >= ONSET_THRESHOLD for v in frame)), None)
                # A numeric gauge with zero validated nulls guarantees window support without reading other feature values.
                complete = False
                for col in metric.schema_arrow:
                    if col.name.startswith("time__"):
                        break
                    raw, sep, metric_name = col.name.partition("_")
                    if (sep and entry.get("nulls", {}).get(col.name, 0) == 0
                        and kind(metric_name) in blind.phase.CHANNELS
                        and not metric_name.endswith(("-total", "_total"))
                        and (pa.types.is_floating(col.type) or pa.types.is_integer(col.type))
                        and opaque(key, f"{case}:{canonical(system, raw)}") in lookup):
                        complete = True
                        break
                times = metric.read(columns=["time"])["time"].to_numpy() - injection
                times = np.unique(times[np.isfinite(times) & (times >= FLOOR) & (times < 0)])
                starts = []
                if complete:
                    bins = np.histogram(times, bins=np.arange(FLOOR, 1, WIDTH))[0]
                    starts = [FLOOR + i * WIDTH for i, count in enumerate(bins) if count >= 3]
                print(json.dumps(dict(case=case, dataset=ds, system=system, graph_nodes=list(lookup),
                                      onset=onset, pretrain_starts=starts)), file=stream)
            print(subset, flush=True)
    return present


def score(folds, key, present):
    features = {r["case"]: r for r in jsonl(OUT / "DIAGNOSIS_UNLABELED.jsonl")}
    errors = list(blind.rows(blind.PHASE / "RF_ERRORS.csv"))
    counted = Counter()
    for row in errors:
        rel = row["relation"]
        bucket = "neighbor" if rel.startswith("direct_") else "two_steps" if rel == "two_hops_undirected" else "far_or_unconnected"
        counted[row["axis"], row["system"], row["fault_type"], bucket] += 1
    write_csv("ERRORS_BY_DISTANCE.csv", [dict(axis=a, system=s, family=f, distance=d, case_fold_rows=n)
                                         for (a,s,f,d),n in sorted(counted.items())])
    targets = {}
    for path in sorted(blind.BASE.glob("parquet-*/validation.json")):
        for row in blind.read(path)["cases"]:
            case = opaque(key, row["case_id"])
            root_name = canonical(row["system"], row["root_service"])
            targets[case] = opaque(key, f"{case}:{root_name}")
    assert set(targets) == set(features)
    validation = {c for f in folds for c in f["val"]}

    def onset(ids):
        result = Counter(cases=len(ids))
        for case in ids:
            frame = features[case]["onset"]
            root = targets[case]
            t = frame.get(root)
            observed = [v for v in frame.values() if v is not None]
            if root not in frame:
                result["root_absent"] += 1
            if t is None:
                continue
            result["root_crosses"] += 1
            if t == min(observed):
                result["earliest_including_ties"] += 1
                if observed.count(t) == 1:
                    result["earliest_unique"] += 1
        return dict(result)

    windows = []
    for fold in folds:
        for part in ("fit", "val"):
            ids = fold[part]
            windows.append(dict(axis=fold["axis"], fold=fold["outer"], partition=part, cases=len(ids),
                                windows=sum(len(features[c]["pretrain_starts"]) for c in ids)))
    for system in ("OB", "SS", "TT"):
        ids = [c for c in features if features[c]["system"] != system]
        windows.append(dict(axis="gnn0_P2", fold=system, partition="fit", cases=len(ids),
                            windows=sum(len(features[c]["pretrain_starts"]) for c in ids)))
    write_csv("PRETRAIN_WINDOWS.csv", windows)
    breakdown = {}
    for scope, ids in (("fit_or_val", set(features)), ("unique_val", validation)):
        breakdown[scope] = {s: onset([c for c in ids if s == "all" or features[c]["system"] == s])
                            for s in ("all", "OB", "SS", "TT")}
    report = dict(errors=dict(case_fold_rows=len(errors), unique_cases=len({r["case"] for r in errors}),
                              by_relation=dict(Counter(r["relation"] for r in errors))),
                  schemas={k: dict(v) for k,v in sorted(present.items())},
                  onset=breakdown,
                  pretrain=dict(total_windows=sum(len(r["pretrain_starts"]) for r in features.values()),
                                min_fit_windows=min(x["windows"] for x in windows if x["partition"]=="fit"),
                                bins=[FLOOR,0,WIDTH]))
    with (OUT / "DIAGNOSIS.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    path = blind.PHASE / "SPLITS.json"
    assert blind.digest(path) == path.with_suffix(".sha256").read_text().strip()
    folds = blind.read(path)["folds"]
    cases = {c for fold in folds for part in ("fit", "val") for c in fold[part]}
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    key = blind.phase.pilot.common.verified(blind.SOURCE, seal, "scorer-key").read_bytes()
    presence = scan_tables(seal, key, cases)
    score(folds, key, presence)
