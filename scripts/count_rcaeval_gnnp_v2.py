"""Count regenerated multi-horizon development targets without opening sealed labels."""
import csv
import json
import subprocess

import networkx as nx

import prepare_rcaeval_temporal as temporal
import replay_rcaeval_blind_dev as blind
from prepare_rcaeval_phase1 import canonical, opaque

OUT = blind.BASE / "gnnp-v2"
HORIZONS = ((61, 121), (121, 241), (241, 361))
BIN_RANGES = (range(0, 2), range(2, 6), range(6, 10))


def prepare(wanted, seal, key):
    temporal.LATE = tuple((start, start + 30) for a, b in HORIZONS for start in range(a, b, 30))
    for manifest in sorted(blind.BASE.glob("parquet-*/validation.json")):
        for item in blind.read(manifest)["cases"]:
            blind.phase.pilot.check_resources(blind.BASE)
            system, dataset, identifier = (item[k] for k in ("system", "dataset", "case_id"))
            case = opaque(key, identifier)
            if case not in wanted:
                continue
            root_name = canonical(system, item["root_service"])
            root = opaque(key, f"{case}:{root_name}")
            folder = manifest.parent / f"dataset={dataset}" / f"system={system}" / f"case_id={identifier}"
            file = folder / ("data.parquet" if dataset == "RE1" else "metrics.parquet")
            graph = blind.read(blind.phase.pilot.common.verified(blind.SOURCE, seal, f"graphs/{case}.json"))
            g = nx.DiGraph()
            g.add_nodes_from(graph["nodes"])
            g.add_edges_from((x, y) for x, y, *_ in graph["edges"])
            reach = nx.descendants(g, root) if root in g else set()
            _, _, metrics, clock, _, _ = temporal.temporal_metrics(file, system, item["inject_time_unix_s"])
            if any(time is not None and time >= cutoff for (_, time), cutoff in
                   zip(clock["fault", 30], (30, 60), strict=True)):
                raise ValueError("Early cutoff violation")
            early = metrics["fault", 30]
            targets = []
            for name, values in metrics["late", 0].items():
                node = opaque(key, f"{case}:{name}")
                if node not in reach:
                    continue
                z_early = max(early.get(name, {}).values(), default=None)
                labels = []
                for indices in BIN_RANGES:
                    bins = [[z for (j, _), z in values.items() if i == j] for i in indices]
                    z = list(map(max, bins)) if all(bins) else None
                    labels.append(None if z is None else int(any(a >= 3 and b >= 3 for a, b in zip(z, z[1:]))))
                if any(x is not None for x in labels):
                    targets.append(dict(node=node, early_normal=z_early is not None and z_early < 3, labels=labels))
            yield dict(case=case, system=system, family=item["fault_type"], oracle=root, targets=targets)
        print(manifest.parent.name, flush=True)


def summarize(subset, i):
    observed = [(record["case"], n) for record in subset for n in record["targets"] if n["labels"][i] is not None]
    fresh = [(c, n) for c, n in observed if n["early_normal"] and n["labels"][i] == 1]
    return dict(cases=len(subset), measurable_cases=len({c for c, _ in observed}), measurable_nodes=len(observed),
                early_normal_nodes=sum(n["early_normal"] for _, n in observed),
                positive_nodes=sum(n["labels"][i] for _, n in observed), fresh_positive_nodes=len(fresh),
                fresh_positive_cases=len({c for c, _ in fresh}))


def main():
    prereg = OUT / "PREREG.md"
    if subprocess.check_output(["git", "show", f"HEAD:{prereg.as_posix()}"]) != prereg.read_bytes():
        raise ValueError("Commit preregistration before counting")
    path = blind.PHASE / "SPLITS.json"
    if blind.digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Changed SPLITS")
    folds = blind.read(path)["folds"]
    wanted = {c for f in folds for partition in ("fit", "val") for c in f[partition]}
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    key = blind.phase.pilot.common.verified(blind.SOURCE, seal, "scorer-key").read_bytes()
    records = {}
    with (OUT / "A1_TARGETS.jsonl").open("x", encoding="utf-8") as stream:
        for record in prepare(wanted, seal, key):
            case = record["case"]
            if case in records:
                raise ValueError("Duplicate case")
            records[case] = record
            print(json.dumps(record), file=stream)
    if set(records) != wanted:
        raise ValueError("Incomplete reproduction")
    results = []
    partitions = [("union", "all", "fit_or_val", sorted(wanted))]
    partitions += [(f["axis"], f["outer"], p, f[p]) for f in folds for p in ("fit", "val")]
    for axis, outer, partition, cases in partitions:
        subset = [records[c] for c in cases]
        for system in ("all", "OB", "SS", "TT"):
            group = [r for r in subset if system in ("all", r["system"])]
            for i in range(3):
                results.append(dict(axis=axis, outer=outer, partition=partition, system=system,
                                    horizon=f"H{i+1}", **summarize(group, i)))
    with (OUT / "A1_COUNTS.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    totals = [r for r in results if r["axis"] == "union" and r["system"] == "all"]
    events = {(r["case"], n["node"]) for r in records.values() for n in r["targets"]
              if n["early_normal"] and 1 in n["labels"]}
    total = sum(r["fresh_positive_nodes"] for r in totals)
    report = dict(horizons=totals, unique_case_nodes=len(events), unique_cases=len({c for c, _ in events}),
                  node_horizons=total, gate_pass=total >= 100, prereg_sha256=blind.digest(prereg),
                  splits_sha256=blind.digest(path), targets_sha256=blind.digest(OUT / "A1_TARGETS.jsonl"))
    with (OUT / "A1_GATE.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
