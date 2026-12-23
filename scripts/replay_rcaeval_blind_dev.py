"""Replay frozen GNN2 inference on inner validation cases, then join saved dev labels."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import predict_frozen_rcaeval as frozen
import run_rcaeval_phase_a_followup as phase
from prepare_rcaeval_phase1 import canonical, kind, opaque
from prepare_rcaeval_temporal import column_medians


BASE = Path("runs/rcaeval-v2")
PHASE = BASE / "gnn12-phaseA"
SOURCE = BASE / "phase1-taxonomy"
OUT = BASE / "holdout-final"
METHODS = ("RF_full", "max_robust_z_uncapped", "MLP_edge_free", "GATv2_real", "GATv2_shuffled")


@dataclass(frozen=True)
class Observation:
    system: str
    metrics: Path
    injection: float


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprints(features):
    return {name: hashlib.sha256(np.asarray(value).tobytes()).hexdigest()
            for name, value in features.items()}


def observation_index(key, wanted):
    result = {}
    for validation in sorted(BASE.glob("parquet-*/validation.json")):
        for entry in read(validation)["cases"]:
            dataset, system, identifier, injection = (
                entry[field] for field in ("dataset", "system", "case_id", "inject_time_unix_s")
            )
            case = opaque(key, identifier)
            if case in wanted:
                folder = validation.parent / f"dataset={dataset}" / f"system={system}" / f"case_id={identifier}"
                result[case] = Observation(system, folder / ("data.parquet" if dataset == "RE1" else "metrics.parquet"), injection)
    if set(result) != wanted:
        raise ValueError("Incomplete label-free validation index")
    return result


def uncapped_channels(observation):
    source = pq.ParquetFile(observation.metrics)
    columns = {}
    for field in source.schema_arrow:
        if field.name.startswith("time__"):
            break
        service, separator, metric = field.name.partition("_")
        channel = kind(metric)
        if (separator and channel in phase.CHANNELS
                and not service.startswith(("gke-", "worker-", "k8s-"))
                and (pa.types.is_floating(field.type) or pa.types.is_integer(field.type))):
            columns[field.name] = (canonical(observation.system, service), phase.CHANNELS.index(channel),
                                   metric.endswith(("-total", "_total")))
    table = source.read(columns=["time", *columns])
    time = table["time"].to_numpy() - observation.injection
    values = np.column_stack([table[name].to_numpy().astype(float) for name in columns])
    counters = [i for i, (_, _, counter) in enumerate(columns.values()) if counter]
    if counters:
        delta = np.diff(values[:, counters], axis=0, prepend=np.nan)
        elapsed = np.diff(time, prepend=np.nan)[:, None]
        values[:, counters] = np.divide(delta, elapsed, out=np.full_like(delta, np.nan),
                                        where=(elapsed > 0) & (delta >= 0))
    anchor = values[(time >= -180) & (time < -60)]
    center = column_medians(anchor)
    scale = np.maximum(np.maximum(1.4826 * column_medians(np.abs(anchor - center)), .01 * np.abs(center)), 1e-9)
    result = defaultdict(lambda: np.full((2, 7), np.nan))
    for frame, start in enumerate((0, 30)):
        scores = np.abs(column_medians(values[(time >= start) & (time < start + 30)]) - center) / scale
        for score, (service, channel, _) in zip(scores, columns.values()):
            if np.isfinite(score):
                result[service][frame, channel] = np.fmax(result[service][frame, channel], score)
    return result


def build_inputs(case, observation, pseudonym_key, seal, cutoff):
    if set(vars(observation)) != {"system", "metrics", "injection"}:
        raise ValueError("Prediction metadata must use the label-free schema")
    phase.phasea.assert_cutoff(cutoff)
    view = read(phase.pilot.common.verified(SOURCE, seal, f"inputs/{case}.json"))
    graph = read(phase.pilot.common.verified(SOURCE, seal, f"graphs/{case}.json"))
    ids = [node["id"] for node in view["nodes"]]
    lookup = {node: i for i, node in enumerate(ids)}
    if not ids or len(ids) != len(lookup) or set(ids) != set(graph["nodes"]):
        raise ValueError(f"Inconsistent candidate graph: {case}")
    edges = sorted({(lookup[u], lookup[v]) for u, v, *_ in graph["edges"]})
    anchor = np.asarray([node["anchor"] for node in view["nodes"]], dtype=float)
    frames = np.asarray([node["frames"]["30"] for node in view["nodes"]], dtype=float)
    channels = uncapped_channels(observation)
    pseudonyms = {opaque(pseudonym_key, f"{case}:{name}"): values for name, values in channels.items()}
    uncapped = np.asarray([pseudonyms.get(node, np.full((2, 7), np.nan)) for node in ids])
    if not np.allclose(np.minimum(uncapped, 30), frames, atol=1e-6, rtol=1e-6, equal_nan=True):
        raise ValueError(f"Uncapped feature mismatch against the registered frames: {case}")
    base = phase.pilot.diagnostic_features((case, 0, edges, anchor, frames, None), "GNN2")[0]
    degrees = base[:, 21:23]
    entries = np.flatnonzero((degrees[:, 0] == 0) & (degrees[:, 1] > 0))
    distance = (np.min([phase.pilot.bfs(edges, len(ids), int(i)) for i in entries], axis=0)
                if len(entries) else np.full(len(ids), len(ids) + 1))
    protocol = np.zeros((len(ids), 2 * len(phase.PROTOCOLS)))
    for u, v, _, kind, *_ in graph["edges"]:
        channel = phase.PROTOCOLS.index(kind) if kind in phase.PROTOCOLS else len(phase.PROTOCOLS) - 1
        protocol[lookup[v], channel] = 1
        protocol[lookup[u], channel + len(phase.PROTOCOLS)] = 1
    return ids, dict(edges=edges, anchor=anchor, frames=frames, uncapped=uncapped,
                     static=np.column_stack((degrees, distance, protocol)))


def predict(path):
    phase.pilot.check_resources(BASE)
    manifest = PHASE / "FROZEN_PIPELINE.json"
    if digest(manifest) != manifest.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Frozen manifest hash mismatch")
    for relative, expected in read(manifest)["files"].items():
        if digest(Path(relative)) != expected:
            raise ValueError(f"Changed frozen file: {relative}")
    folds = read(PHASE / "SPLITS.json")["folds"]
    wanted = {case for fold in folds for case in fold["val"]}
    seal = phase.pilot.common.manifest(SOURCE)
    held = defaultdict(set)
    for row in rows(phase.pilot.common.verified(SOURCE, seal, "FOLDS.csv")):
        if row["partition"] == "holdout":
            held[row["axis"], row["family"]].add(row["case"])
    for fold in folds:
        excluded = held[fold["axis"], fold["outer"]]
        if not excluded or not fold["val"] or excluded.intersection(fold["val"]):
            raise ValueError("Replay must use only inner validation cases")
    # The existing seal uses these bytes for the HMAC node IDs. No decrypt operation is used.
    key = phase.pilot.common.verified(SOURCE, seal, "scorer-key").read_bytes()
    index = observation_index(key, wanted)
    cutoff = defaultdict(list)
    for row in rows(phase.pilot.common.verified(SOURCE, seal, "CUTOFF_AUDIT.csv")):
        cutoff[row["case"]].append(row)
    assert all(set(vars(item)) == {"system", "metrics", "injection"} for item in index.values())
    built = {}
    with path.open("x", encoding="utf-8") as stream:
        for fold in folds:
            axis, outer = fold["axis"], fold["outer"]
            models = PHASE / "frozen-pipeline" / "models" / f"{axis}-{outer}"
            for case in fold["val"]:
                if case not in built:
                    phase.pilot.check_resources(BASE)
                    built[case] = build_inputs(case, index[case], key, seal, cutoff[case])
                ids, features = built[case]
                scores = {method: frozen.rank(models, method, case=case, **features).tolist() for method in METHODS}
                stream.write(json.dumps(dict(axis=axis, outer=outer, case=case, ids=ids,
                                             features=fingerprints(features), scores=scores), allow_nan=False) + "\n")
            print(f"{axis}/{outer}: {len(fold['val'])} inner validation cases", flush=True)
    assert set(built) == wanted
    path.with_suffix(".sha256").write_text(digest(path) + "\n", encoding="ascii")


def score(path, output):
    if digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Predictions are incomplete or changed")
    saved = defaultdict(dict)
    for row in rows(PHASE / "RF_RANKINGS.csv"):
        saved[row["axis"], row["outer"], row["case"]][int(row["node_index"])] = row
    metrics = defaultdict(list)
    changes = defaultdict(int)
    differences = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            axis, outer, case = (row[field] for field in ("axis", "outer", "case"))
            old = saved.pop((axis, outer, case))
            if set(old) != set(range(len(row["ids"]))):
                raise ValueError(f"Candidate count/index mismatch: {case}")
            target, = (i for i, candidate in old.items() if candidate["is_root"] == "1")
            for method, values in row["scores"].items():
                values = np.asarray(values)
                metrics[axis, outer, method].append(phase.ranks(values, target))
                if method == "RF_full":
                    order = np.argsort(-values, kind="stable")
                    old_order = sorted(old, key=lambda i: int(old[i]["rank"]))
                    order_changed = order.tolist() != old_order
                    top_changed = int(order[0]) != old_order[0]
                    scores_changed = not np.array_equal(values, [float(old[i]["score"]) for i in range(len(old))])
                    changes["rf_order_changed"] += order_changed
                    changes["rf_top1_changed"] += top_changed
                    changes["rf_scores_changed"] += scores_changed
                    if order_changed or scores_changed:
                        differences.append(dict(axis=axis, outer=outer, case=case, old_order=old_order,
                                                new_order=order.tolist(), scores_changed=scores_changed))
            changes["case_fold_pairs"] += 1
    if saved:
        raise ValueError("Incomplete predictions for the saved dev validation cases")
    result = [dict(axis=a, outer=o, method=m, cases=len(v), metrics=np.mean(v, axis=0).tolist())
              for (a, o, m), v in sorted(metrics.items())]
    report = json.dumps(dict(changes=changes, folds=result, rf_differences=differences), indent=2)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(report + "\n")


def compare_legacy(path, output):
    """Check historical dev input arrays after the blind output has been written."""
    if digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Predictions are incomplete or changed")
    roots = {}
    for row in rows(PHASE / "RF_RANKINGS.csv"):
        if row["is_root"] == "1":
            roots[row["case"]] = (row["system"], row["fault_type"], row["candidate"])
    seal = phase.pilot.common.manifest(SOURCE)
    key = phase.pilot.common.verified(SOURCE, seal, "scorer-key").read_bytes()
    index = observation_index(key, set(roots))
    legacy = {case: (group, index[case].metrics, index[case].injection) for case, group in roots.items()}
    aliases = defaultdict(set)
    for file, column in (("ALIASES.csv", "canonical"), ("ROLES.csv", "service")):
        for row in rows(phase.pilot.common.verified(SOURCE, seal, file)):
            aliases[row["system"]].add(row[column])
    for row in rows(BASE / "documented-edges.csv"):
        aliases[row["system"]].update((row["src"], row["dst"]))
    cutoff = defaultdict(list)
    for row in rows(phase.pilot.common.verified(SOURCE, seal, "CUTOFF_AUDIT.csv")):
        cutoff[row["case"]].append(row)
    expected = {}
    mismatches = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            case = row["case"]
            if case not in expected:
                old = phase.gnn2_case(case, roots, seal, key, legacy, aliases, cutoff)
                _, _, edges, anchor, frames, _ = old["record"]
                view = read(phase.pilot.common.verified(SOURCE, seal, f"inputs/{case}.json"))
                expected[case] = ([n["id"] for n in view["nodes"]],
                                  fingerprints(dict(edges=edges, anchor=anchor, frames=frames, static=old["static"])),
                                  old["z"])
            ids, fields, max_z = expected[case]
            if ids != row["ids"]:
                mismatches["candidates"].append(case)
            for field, checksum in fields.items():
                if checksum != row["features"][field]:
                    mismatches[field].append(case)
            if not np.array_equal(max_z, row["scores"]["max_robust_z_uncapped"]):
                mismatches["max_robust_z_score"].append(case)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(dict(distinct_cases=len(expected), mismatches=mismatches), stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score", "compare"))
    parser.add_argument("--predictions", type=Path, default=OUT / "BLIND_DEV_PREDICTIONS.jsonl")
    args = parser.parse_args()
    if args.stage == "predict":
        predict(args.predictions)
    elif args.stage == "score":
        score(args.predictions, OUT / "BLIND_DEV_METRICS.json")
    else:
        compare_legacy(args.predictions, OUT / "BLIND_DEV_FEATURE_COMPARISON.json")


if __name__ == "__main__":
    main()
