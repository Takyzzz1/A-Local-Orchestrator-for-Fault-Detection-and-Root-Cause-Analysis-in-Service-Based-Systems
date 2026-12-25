"""Read-only B2/B3 follow-up over retained development predictions."""
import csv
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from sklearn.metrics import confusion_matrix
from report_gnn0_26_improvement import HARD, ci, files, predictions, report, weighted_f1
from run_gnn0_26_improvement import FIXED, ROOT, SEEDS, configs, load_data, macro, records

SPLIT_PATH = ROOT / "splits.json"
SPLITS = json.loads(SPLIT_PATH.read_bytes())["folds"]
EXPLORATORY = {
    "B2x_in": "B2", "B2x_out": "B2", "B2x_neighbors": "B2",
    "B2x_joint_no_edges": "B2_shuffle", "B2x_clean_no_edges": "B2", "B1x_no_edges": "B1",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def read_log(path):
    raw = path.read_bytes()
    return raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8-sig")


def output(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def degree_profiles(data):
    by_class = {name: Counter() for name in data["labels"].tolist()}
    for index, label in enumerate(data["y"]):
        edge = data["edge"][index]
        source, target = edge[:, edge[0] >= 0]
        signature = []
        for node in data["target"][index]:
            incoming, outgoing = source[target == node], target[source == node]
            neighbors = len(set(np.concatenate((incoming, outgoing))) - {node})
            signature.append((int(len(incoming)), int(len(outgoing)), neighbors))
        by_class[data["labels"][label]][tuple(signature)] += 1
    return {
        name: {"rows": counter.total(), "distinct_profiles": len(counter),
               "most_common": [[profile, n] for profile, n in counter.most_common(3)]}
        for name, counter in by_class.items()
    }


def joint_shuffle_coverage(data):
    def at_target(mode):
        return np.stack([row.x[row.target, -3:] for row in records(data, mode).rows])

    equal = at_target("B2") == at_target("B2_shuffle")
    return {
        "target_positions": int(equal.shape[0] * equal.shape[1]),
        "unchanged_by_column": equal.sum(axis=(0, 1)).tolist(),
        "unchanged_triple": int(equal.all(axis=2).sum()),
        "unchanged_all_three_windows": int(equal.all(axis=(1, 2)).sum()),
    }


def shuffle_graph_interaction(data, shuffled, b1, shuffled_no_edges, b1_no_edges):
    y = data["y"]
    predictions = (shuffled, b1, shuffled_no_edges, b1_no_edges)
    signs = np.array([1, -1, -1, 1])
    point = float(signs @ [macro(y, prediction) for prediction in predictions])
    result = {"delta":point}
    for name, groups in (("key", data["keys"]), ("family", data["families"])):
        ids = [np.flatnonzero(groups == group) for group in sorted(set(groups))]
        counts = np.random.default_rng(417).multinomial(len(ids), np.ones(len(ids))/len(ids), size=800)
        estimates = []
        for prediction in predictions:
            matrices = np.array([confusion_matrix(y[i], prediction[i], labels=FIXED) for i in ids])
            sampled = counts @ matrices.reshape(len(ids), -1)
            estimates.append(weighted_f1(sampled.reshape(-1, 26, 26)))
        result[name] = ci(point, signs @ estimates, (-2.0, 2.0))
    return result


def check_checkpoints():
    b1 = read(ROOT / "B1-report.json")
    origins = {
        "B1_shuffle": ("B1-B1_shuffle-resume.log", 2),
        "mlp": ("B1-mlp-delivery.log", 13),
    }
    rows = []
    for mode, (current_log, prior_lofo) in origins.items():
        latest = read_log(ROOT / "logs" / current_log)
        prior = read_log(ROOT / "logs/B1-mlp.log") if mode == "mlp" else ""
        for protocol, roster in SPLITS.items():
            for index, split in enumerate(roster):
                fp = ROOT / "B1" / mode / f"{protocol}-{index:02d}.npz"
                meta = read(fp.with_suffix(".json"))
                seed = 2026120400 + index
                assert meta["seeds"] == list(SEEDS)
                assert [trial["config"] for trial in meta["trials"]] == configs(mode, seed)
                assert [sum(any(r["budget"] == depth for r in t["rungs"]) for t in meta["trials"])
                        for depth in (1, 3, 8)] == [30, 8, 3]
                assert sorted({len(r["scores"]) for t in meta["trials"] for r in t["rungs"]}) == [1, 3]
                with np.load(fp, allow_pickle=False) as fold:
                    assert np.array_equal(fold["held"], split["hold"])
                    assert set(fold["cal_ids"]) <= set(split["fit"])
                    assert fold["logits"].shape == (5, len(split["hold"]), 26)
                    assert np.isfinite(fold["logits"]).all()
                sha = digest(fp)
                assert sha == b1[protocol][mode]["fold_sha256"][fp.name]
                resumed = protocol == "leave-family-out" and index >= prior_lofo
                log = latest if resumed else prior
                log_hash = re.search(rf"\b{protocol} {index+1} \d+ sha256 ([a-f0-9]{{64}})", log)
                if log_hash:
                    assert log_hash[1] == sha
                assert not resumed or log_hash
                rows.append([mode, protocol, index, "resume" if resumed else "old", seed, sha,
                             digest(fp.with_suffix(".json")), bool(log_hash)])
    with (ROOT / "B1-resume-audit.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "protocol", "zero_based_fold", "origin", "candidate_seed",
                         "npz_sha256", "diagnostic_sha256", "matched_contemporaneous_log"])
        writer.writerows(rows)
    return {"folds":len(rows),"old":sum(row[3]=="old" for row in rows),
            "resumed":sum(row[3]=="resume" for row in rows),"log_hashes_matched":sum(row[-1] for row in rows)}


def summarize(include_exploratory):
    data = load_data()
    out = {"input_sha256": {name:digest(ROOT/name) for name in ("development.npz","splits.json","preregistered.json")},
           "resume":check_checkpoints(), "protocols": {}, "development_target_degree_profiles":degree_profiles(data),
           "joint_shuffle_coverage":joint_shuffle_coverage(data),
           "scope": "Sandbox development only. B2 may exploit topology specific to the sandbox generator. Real JSON not validated."}
    fixed = {"base":"B1", "B1":"B1", "B2":"B2", "B2_shuffle":"B2", "B3":"B3", "B3_shuffle":"B3"}
    for protocol, roster in SPLITS.items():
        def scores(mode, block):
            paths = files(block,mode,protocol,len(roster))
            if not paths:
                return None
            for i,path in enumerate(paths):
                with np.load(path,allow_pickle=False) as fold:
                    assert np.array_equal(fold["held"],roster[i]["hold"]),path
                    assert fold["logits"].shape == (5, len(roster[i]["hold"]), 26), path
                    assert np.isfinite(fold["logits"]).all(), path
                    assert set(fold["cal_ids"]) <= set(roster[i]["fit"]), path
                if mode in EXPLORATORY:
                    meta = read(path.with_suffix(".json"))
                    assert meta["seeds"] == list(SEEDS), path
                    assert [trial["config"] for trial in meta["trials"]] == configs("B2", 2026120400 + i), path
            return predictions(paths,len(data["y"]))
        pred = {mode:scores(mode,block) for mode,block in fixed.items()}
        assert all(value is not None for value in pred.values())
        result = {mode:report(data, value, pred["base"]) for mode,value in pred.items()}
        for tested, reference in (
            ("B3","B2"), ("B3","B3_shuffle"), ("B3_shuffle","B2"),
            ("B2","B2_shuffle"), ("B2_shuffle","B1"),
        ):
            compare = report(data, pred[tested], pred[reference])
            intervals = {kind: entry["paired_macro_f1"] for kind,entry in compare["bootstrap"].items()}
            diff = result[tested]["macro_f1"] - result[reference]["macro_f1"]
            assert all(v["interval"][0] <= diff <= v["interval"][1] for v in intervals.values())
            result[f"{tested}_vs_{reference}"] = {"delta":diff, **intervals}
        if include_exploratory and protocol == "leave-family-out":
            for mode, reference_mode in EXPLORATORY.items():
                value = scores(mode,"B2")
                if value is None:
                    result[mode] = {"status":"incomplete"}
                else:
                    reference = pred[reference_mode]
                    group = report(data,value,reference)
                    group["reference"] = reference_mode
                    group["delta"] = group["macro_f1"] - result[reference_mode]["macro_f1"]
                    group["fold_sha256"] = {
                        path.name:digest(path) for path in files("B2",mode,protocol,len(roster))
                    }
                    result[mode] = group
            raw = scores("B1x_no_edges","B2")
            shuffled = scores("B2x_joint_no_edges","B2")
            if raw is not None and shuffled is not None:
                comparison = report(data,shuffled,raw)
                result["B2x_joint_no_edges_vs_B1x_no_edges"] = {
                    "delta":result["B2x_joint_no_edges"]["macro_f1"] - result["B1x_no_edges"]["macro_f1"],
                    **{kind: entry["paired_macro_f1"] for kind, entry in comparison["bootstrap"].items()},
                }
                result["shuffle_graph_interaction"] = shuffle_graph_interaction(
                    data, pred["B2_shuffle"], pred["B1"], shuffled, raw
                )
        out["protocols"][protocol] = result
    output(ROOT / "B2-B3-followup.json",out)
    lofo = out["protocols"]["leave-family-out"]
    with (ROOT / "B2-B3-class-f1.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group","class","support","GNN0-I","B2","B3"])
        for name in [*HARD,*[name for name in data["labels"] if name not in HARD]]:
            index = data["labels"].tolist().index(name)
            writer.writerow(["resolver-only/abstain" if name in HARD else "other",name,
                             int((data["y"]==index).sum()),*[lofo[mode]["per_class_f1"][name] for mode in ("base","B2","B3")]])
    if include_exploratory:
        for mode in EXPLORATORY:
            row = lofo[mode]
            if "macro_f1" in row:
                ci = row["bootstrap"]["key"]["paired_macro_f1"]["interval"]
                print(f"{mode}: {row['macro_f1']:.4f}; delta to {row['reference']} {row['delta']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]")
            else:
                print(f"{mode}: {row['status']}")
    print(json.dumps({"resume":out["resume"],"B3_vs_B2":{protocol:group["B3_vs_B2"] for protocol,group in out["protocols"].items()}},indent=2))


if __name__ == "__main__":
    import sys
    follow = "--wait" in sys.argv
    if follow:
        zone = timezone(timedelta(hours=7))
        cutoff = datetime(2026,12,4,20,tzinfo=zone)
        while datetime.now(zone) < cutoff and not all(
            files("B2",mode,"leave-family-out",len(SPLITS["leave-family-out"])) for mode in EXPLORATORY
        ):
            time.sleep(30)
    summarize(follow or "--exploratory" in sys.argv)
    if follow:
        result = read(ROOT / "B2-B3-followup.json")["protocols"]["leave-family-out"]
        with (ROOT / "STATUS.md").open("a", encoding="utf-8") as status:
            status.write("\n- Kết quả đối chứng khám phá LOFO (delta theo đối chứng tương ứng):\n")
            for mode in EXPLORATORY:
                row = result[mode]
                if "macro_f1" not in row:
                    status.write(f"  - {mode} NOT RUN đủ fold trước 20:00.\n")
                    continue
                low, high = row["bootstrap"]["key"]["paired_macro_f1"]["interval"]
                status.write(f"  - {mode} {row['macro_f1']:.4f}, Δ {row['delta']:+.4f} "
                             f"[{low:+.4f}, {high:+.4f}] so với {row['reference']}.\n")
