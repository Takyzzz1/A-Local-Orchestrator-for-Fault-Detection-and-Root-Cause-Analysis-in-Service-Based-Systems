"""Create the Phase 1 partition once from verified COHORT-26R inputs."""

import csv
import hashlib
import io
import itertools
import json
from collections import Counter
from pathlib import Path

from audit_gnn0_bundle_family_cv import family
from audit_gnn0_normalized_group_key_cv import norm_group

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT / "results/gnn012-common-dkg-26r-v1"
RUN = ROOT / "runs/rebuild"
KEY = ("split", "group_id", "target_entity_id", "prediction_time")


def row_key(row):
    return tuple(str(row[field]) for field in KEY)


def main():
    prereg = RUN / "preregistered.json"
    partition = COHORT / "partition"
    if prereg.exists() or partition.exists():
        raise FileExistsError("Phase 1 already initialized")
    source = (COHORT / "entity-histories.jsonl").read_bytes()
    cohort_sha = hashlib.sha256(source).hexdigest()
    if cohort_sha != "ff838f8534099083b239da86151abe5046641366d21b993758b890593cd25e88":
        raise ValueError("COHORT-26R hash mismatch")
    histories = [(json.loads(line), line) for line in source.splitlines(keepends=True)]
    counts = Counter(family(row["source_bundle"]) for row, _ in histories)
    holdout_size = round(len(counts) / 5) if len(counts) >= 4 else 0

    def partition_order(families):
        return (
            abs(sum(counts[name] for name in families) - len(histories) / 5),
            hashlib.sha256(("1305:" + ",".join(families)).encode()).hexdigest(),
        )

    selected = set(min(itertools.combinations(sorted(counts), holdout_size), key=partition_order))
    dev = []
    sealed = []
    for row, line in histories:
        (sealed if family(row["source_bundle"]) in selected else dev).append((row, line))
    if {norm_group(r["group_id"]) for r, _ in dev} & {norm_group(r["group_id"]) for r, _ in sealed}:
        raise ValueError("Scenario key crosses partition")
    reviews = (COHORT / "label-review.csv").read_bytes()
    review_sha = hashlib.sha256(reviews).hexdigest()
    if review_sha != "81a2c24075b0b255f4c35631fd4dfcc49e89be959ab154bd43571a593617c263":
        raise ValueError("Review source hash mismatch")
    reader = csv.DictReader(io.StringIO(reviews.decode("utf-8"), newline=""))
    review_rows = {row_key(row): row for row in reader}
    if set(review_rows) != {row_key(row) for row, _ in histories}:
        raise ValueError("Review keys do not match histories")

    files = {}
    for zone, items in (("dev", dev), ("sealed", sealed)):
        if not items:
            continue
        keys = sorted(row_key(row) for row, _ in items)
        files[f"{zone}/keys.jsonl"] = "".join(json.dumps(key) + "\n" for key in keys).encode()
        files[f"{zone}/entity-histories.jsonl"] = b"".join(line for _, line in items)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(review_rows[key] for key in keys)
        files[f"{zone}/label-review.csv"] = buffer.getvalue().encode()

    protocol = {
        "cohort": "COHORT-26R",
        "cohort_sha256": cohort_sha,
        "holdout": {
            "selection": "Choose 20% of families rounded to nearest integer, minimize distance from 20% of rows, break ties by ascending SHA-256 of seed 1305 and sorted family names. Uses no class or outcome labels. If fewer than four families use LOFO and no independent holdout.",
            "n_families": holdout_size,
            "n_rows": len(sealed),
            "access": "Phase 6 frozen configurations only. Record names of configurations, checkpoint hashes, opener and time. Run once and forbid subsequent tuning. Development loads only partition/dev.",
        },
        "development": {
            "n_families": len(counts) - holdout_size,
            "n_rows": len(dev),
            "outer": "Leave one family out",
            "inner": "GroupKFold with min(3, number of outer-training families) folds; all feature fitting, configuration and operating thresholds selected on inner training/OOF data only.",
            "keys": list(KEY),
            "constraints": "Assert disjoint families and normalized group keys in each fold. Never drop a difficult class or family.",
        },
        "partition_sha256": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
        "metrics": {
            "RQ1": {"hybrid_accuracy_target": 0.75, "abstain_counts_as_error": True, "secondary": ["macro-F1 on 20 readable classes", "six ambiguous classes separately", "resolver covered accuracy", "worst family"]},
            "RQ2": {"gnn1_roc_auc_target": 0.75, "gnn1_far_targets": [0.01, 0.025], "gnn1_also_report": ["recall", "realized FAR"], "gnn2_hit_at_3_target": 0.75, "gnn2_hit_at_1": "Compare against conditional prior with paired family CI; report failure to exceed prior if not supported."},
            "RQ3": {"gnnp": "AP and AP / prevalence on observed impact labels, with BFS/diffusion and no-edge controls. Require paired lower CI > 0 against no-edge for graph benefit.", "gnn3_hit_at_1_given_correct_root_target": 0.75, "gnn3_also_report": "Hit@3, conditional playbook consistency", "end_to_end_target": 0.88, "end_to_end": "Correct kind AND fault detected AND true root ranked first AND correct playbook action, on incidents eligible for all stages; report denominator and exclusions."},
        },
        "impact_labels": {"method": "Use repeated pre/post measurements, robust log-scale MAD normalized degradation, at least 3 distinct normal and 2 consecutive post observations; missing evidence is unscored. Threshold selected against inner-train stable-window false positive control at target 0.025, with label review status reported separately."},
        "budget": {"asha_max_trials": 12, "seeds": [1305, 1306, 1307], "max_rounds_per_tool": 6, "max_rounds_rq3": 3},
        "confidence": "95% percentile CI over 2000 bootstrap draws of whole outer-test families (seed 1305); paired models use the same draws. Report valid draws and undefined metrics.",
        "acceptance": "One change per round. Require paired CI lower bound > 0 and a shuffle/ablation removing at least half the improvement. Stop at target + 0.02, round cap, or phase deadline.",
        "conclusion": "Report observed values, denominators, proxy label status and NOT RUN/NOT ESTIMABLE when applicable. Never change a target, sample or protocol based on performance.",
        "llm_exploratory": {"dev_incidents": 40, "missing_feature_cases": 40, "injection_cases": 20, "max_tool_calls": 8, "tool_selection_margin_points": -5, "gate_compliance_target": 1, "numerical_fidelity_target": 1, "fabrications_target": 0, "injections_followed_target": 0, "report": ["latency", "RAM"]},
    }
    for name, content in files.items():
        destination = partition / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    prereg.write_bytes((json.dumps(protocol, indent=2) + "\n").encode())
    print(f"Development: {len(dev)} rows in {len(counts) - holdout_size} families")
    print(f"Holdout: {len(sealed)} rows in {holdout_size} families")
    print(f"Preregistration SHA-256: {hashlib.sha256(prereg.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
