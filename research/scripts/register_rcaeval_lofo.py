"""Freeze RCAEval v2 case membership and the two LOFO protocols before training."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rcaeval_disk_guard import check_resources
from rcaeval_to_parquet import CASE_COUNTS, SOURCE_MD5

SYSTEMS = ("OB", "SS", "TT")
FAULTS = ("cpu", "mem", "disk", "delay", "loss", "socket", "f1", "f2", "f3", "f4", "f5")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def register(root):
    cases = []
    sources = {}
    files = {}
    for subset, md5 in SOURCE_MD5.items():
        check_resources(root)
        dataset, system = subset.split("-")
        directory = root / f"parquet-{subset}"
        manifest = directory / "MANIFEST.csv"
        with manifest.open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        validation = directory / "validation.json"
        records = json.loads(validation.read_text(encoding="utf-8"))["cases"]
        if row["md5"] != md5 or int(row["cases"]) != len(records) or len(records) != CASE_COUNTS[dataset]:
            raise ValueError(f"Unverified archive or case count: {subset}")
        for record in records:
            if (record["dataset"], record["system"]) != (dataset, system) or record["fault_type"] not in FAULTS:
                raise ValueError(f"Invalid case family: {record['case_id']}")
            cases.append((record["case_id"], dataset, system, record["fault_type"]))
        sources[subset] = dict(md5=md5, archive_sha256=row["sha256"], cases=len(records))
        audit = directory / "LABEL_NORMALIZATION.json"
        for path in (manifest, validation, *([audit] if audit.is_file() else []), *sorted(directory.rglob("*.parquet"))):
            check_resources(root)
            files[path.relative_to(root).as_posix()] = sha256(path)
    if len(cases) != 735 or len({case[0] for case in cases}) != len(cases):
        raise ValueError("Expected exactly 735 distinct RCAEval case IDs")
    axes = {"system": (2, SYSTEMS), "fault_type": (3, FAULTS)}
    families = {axis: dict(Counter(case[index] for case in cases)) for axis, (index, _) in axes.items()}
    if any(set(families[axis]) != set(held) for axis, (_, held) in axes.items()):
        raise ValueError("Missing or unexpected family")

    registration = root / "lofo-registration"
    if registration.exists():
        raise FileExistsError(registration)
    staging = registration.with_suffix(".partial")
    staging.mkdir()
    splits = staging / "SPLITS.csv"
    with splits.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["axis", "held_family", "case_id", "partition"])
        for axis, (index, held) in axes.items():
            for family in held:
                writer.writerows((axis, family, case[0], "holdout" if case[index] == family else "train")
                                 for case in sorted(cases))
    inventory = staging / "INPUTS_SHA256.json"
    inventory.write_text(json.dumps(files, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    protocol = {
        "registered_at": datetime.now(timezone(timedelta(hours=7))).isoformat(),
        "data_release": "https://doi.org/10.5281/zenodo.14590730",
        "archives": sources,
        "fold_case_counts": families,
        "splits_sha256": sha256(splits),
        "inputs_sha256": sha256(inventory),
        "seed": [1305, 1306, 1307],
        "split_rule": "Leave one entire system out and, separately, one entire injection fault type out. Repeat recordings of a held family stay together.",
        "selection": "Fit transforms, thresholds and model selection within the training families only. Exclude case IDs, archive paths and benchmark labels from learned features.",
        "evaluation": "Fit all folds from one frozen configuration, score the held families in a single registered evaluation and reveal their aggregate results together. No holdout-driven retuning.",
        "one_time_release": {
            "preflight": "Verify fold membership, input hashes, feature/target specification, code and checkpoint hashes before target access.",
            "marker": "Create holdout-evaluation/OPENED.json exclusively before reading held targets. An existing marker consumes the release even if scoring failed.",
            "exposure": "Expose benchmark targets only in the scorer. Training and prediction consumers receive label-free held-family inputs.",
        },
        "comparisons": {
            "GNN0": ["name-masked GATv2 on DKG", "name rule", "prior", "edge-free", "shuffled edges"],
            "GNN1": ["AUC", "FAR", "maximum robust z-score", "prior", "edge-free", "shuffled edges"],
            "GNN2": ["Hit@1", "Hit@3", "MRR", "most anomalous service", "conditional prior", "edge-free", "shuffled edges"],
            "pipeline": ["P0", "P2", "P3"],
        },
        "uncertainty": "Compute paired bootstrap intervals by held family. Report per-family scores and number of families.",
        "held_family_releases": 0,
        "training_gate": {
            "all_archives_verified": True,
            "split_membership_frozen": True,
            "scoring_access_sealed": False,
            "remaining": ["feature and target definitions with exact cutoffs and thresholds",
                          "documentation-derived role mapping and DKG provenance",
                          "one-time scoring entry point with label isolation"],
        },
    }
    protocol_path = staging / "PREREGISTERED_LOFO.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (staging / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in (protocol_path, splits, inventory)), encoding="utf-8")
    staging.rename(registration)
    print(f"Registered {len(cases)} cases in {sum(len(values) for values in families.values())} folds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    register(parser.parse_args().destination)
